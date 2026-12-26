"""DKoleo (Differential KoLeo) loss for distribution uniformisation.

Encourages rotated block vectors to spread uniformly on the unit sphere
within each block, penalising small nearest‑neighbour distances.

Uses sub‑sampling to keep the pairwise distance matrix O(sample_size²)
instead of O(N²).

--------------------------------------------------------------------
What is the KoLeo regulariser?

The Kozachenko–Leonenko (KL) estimator approximates the differential
entropy of a distribution from samples:

    Ĥ(X) ≈ (d / n) Σᵢ log ρᵢ  +  const

where ρᵢ = min_{j≠i} ||xᵢ − xⱼ|| is the distance to the i‑th sample's
nearest neighbour.  Maximising entropy pushes points apart and prevents
them from collapsing into clusters.

The *differential* KoLeo loss commonly used in deep learning is:

    L_DKoleo = − (1/n) Σᵢ log(min_{j≠i} ||uᵢ − uⱼ||)

where uᵢ are vectors on the unit sphere.  Minimising L_DKoleo is
equivalent to maximising the nearest‑neighbour distance, which spreads
points uniformly over the sphere.

--------------------------------------------------------------------
Why DKoleo for rotation quantization?

After rotation, we want the coordinates within each block to be:

  1. Gaussian‑distributed (for optimal uniform quantization).
  2. Well‑spread — no two vectors should be too similar, otherwise the
     quantiser wastes representable levels on redundant patterns.

DKoleo addresses (2) by penalising small nearest‑neighbour distances
in the rotated space.  This complements the reconstruction loss (MSE),
which only cares about fidelity after the full round‑trip.

--------------------------------------------------------------------
Why per‑block?

We compute DKoleo independently per block because each block has its
own quantization scale.  Within a block, vectors should be uniformly
spread; across blocks, different energy levels are fine because each
block gets its own scale.

--------------------------------------------------------------------
Why sub‑sampling?

The pairwise distance matrix is O(N²) in the number of calibration
samples N.  For N = 2048 this is already 4M entries; for larger
calibration sets it becomes prohibitive.  We randomly sub‑sample to
``sample_size`` (default 128), reducing the cost to ~16K entries per
block — negligible overhead.

"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _topk_projector(z: torch.Tensor, proj_rank: int, eps: float) -> torch.Tensor:
    """Project away the leading per-block principal directions."""
    if proj_rank <= 0:
        return z
    n, _m, g = z.shape
    rank = min(proj_rank, max(g - 1, 0), max(n - 1, 0))
    if rank <= 0:
        return z
    centered = z - z.mean(dim=0, keepdim=True)
    blocks = centered.permute(1, 0, 2).contiguous()  # [M, N, g]
    cov = torch.matmul(blocks.transpose(1, 2), blocks) / max(n - 1, 1)
    eye = torch.eye(g, device=z.device, dtype=z.dtype).unsqueeze(0)
    cov = cov + eps * eye
    _, eigvecs = torch.linalg.eigh(cov)
    basis = eigvecs[..., -rank:]  # [M, g, rank]
    coords = torch.matmul(blocks, basis)  # [M, N, rank]
    residual = blocks - torch.matmul(coords, basis.transpose(1, 2))
    return residual.permute(1, 0, 2).contiguous()


def _qgr_soft_codes(v: torch.Tensor, levels: torch.Tensor, temp: float):
    logits = -((v.unsqueeze(-1) - levels) ** 2) / temp
    logits = logits - logits.amax(dim=-1, keepdim=True)
    probs = torch.softmax(logits, dim=-1)
    codes = (probs * levels).sum(dim=-1)
    var = (probs * (levels ** 2)).sum(dim=-1) - codes.square()
    return probs, codes, var


class DKoleoLoss(nn.Module):
    """DKoleo regulariser – spreads out nearest neighbours on the sphere.

    Mathematically::

        L(z) = max( 0, − (1 / (M·N)) Σ_{m=1}^{M} Σ_{i=1}^{N}
                          log( min_{j≠i} ||u_{m,i} − u_{m,j}|| + ε ) )

    where u_{m,i} = z_i[m] / ||z_i[m]|| is the i‑th vector's m‑th block
    normalised to the unit sphere.

    Compared to the unclipped ("raw") formulation from the literature
    the upper half‑line clamp guarantees that DKoleo is always a
    non‑negative regulariser: it only penalises point sets whose
    nearest‑neighbour distances are smaller than ``exp(0) = 1`` (i.e.
    directions closer than 60°).  Point sets that are already
    uniform enough incur zero penalty and zero gradient from this
    term.

    Args:
        eps: Small constant added inside the log for numerical stability
            (prevents ``log(0)`` when two vectors are identical).
        sample_size: Maximum number of vectors used for the distance
            matrix.  If ``N > sample_size`` a random subset is drawn.
    """

    def __init__(
        self,
        eps: float = 1e-6,
        sample_size: int = 128,
        proj_rank: int = 0,
        loss_type: str = "legacy",
        temp: float = 0.35,
        qmin: int = -8,
        qmax: int = 7,
        **kwargs,
    ):
        super().__init__()
        self.extra_kwargs = dict(kwargs)
        self.eps = eps
        self.sample_size = sample_size
        self.proj_rank = proj_rank
        self.loss_type = loss_type
        self.temp = temp
        self.qmin = qmin
        self.qmax = qmax

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute the non‑negative DKoleo loss on rotated block vectors.

        Args:
            z: Rotated block tensor ``[N, M, g]``.
                N = number of calibration vectors.
                M = number of blocks.
                g = block size (vector dimension within a block).

        Returns:
            Scalar DKoleo loss, always ``≥ 0``.  Zero means the point
            set is already spread enough that every block's mean of
            ``-log(nn_dist + ε)`` is ≤ 0.
        """
        if isinstance(z, dict):
            z = z.get("dk_input", z.get("z", z.get("z_hat")))
        n, _m, _g = z.shape

        # ---- Optional sub‑sampling for O(sample_size²) complexity ----
        if n > self.sample_size:
            idx = torch.randperm(n, device=z.device)[: self.sample_size]
            z = z[idx]  # [sample_size, M, g]
            n = self.sample_size

        if self.loss_type == "projected_qgr":
            z_rep = _topk_projector(z, self.proj_rank, self.eps)
            scale = z.abs().amax(dim=-1, keepdim=True).clamp_min(self.eps) / max(self.qmax, 1)
            levels = torch.arange(
                self.qmin,
                self.qmax + 1,
                device=z.device,
                dtype=z.dtype,
            ).view(*([1] * z.dim()), -1)
            _probs, soft_codes, _var = _qgr_soft_codes(z_rep / scale, levels, self.temp)
            u = soft_codes.permute(1, 0, 2).contiguous()
            dist2 = torch.cdist(u, u, p=2).square()
            diag_mask = torch.eye(n, device=dist2.device, dtype=torch.bool)
            dist2 = dist2.masked_fill(diag_mask.unsqueeze(0), float("inf"))
            nn2 = dist2.min(dim=-1).values
            tau2 = torch.median(
                dist2.masked_select(torch.isfinite(dist2))
            ).clamp_min(self.eps)
            return (-torch.log(nn2 / tau2 + self.eps)).mean()

        if self.proj_rank > 0:
            z = _topk_projector(z, self.proj_rank, self.eps)

        u = F.normalize(z, dim=-1, eps=self.eps)  # [N, M, g]
        u = u.permute(1, 0, 2).contiguous()  # [M, N, g]
        dist = torch.cdist(u, u, p=2)  # [M, N, N]
        diag_mask = torch.eye(n, device=dist.device, dtype=torch.bool)
        dist = dist.masked_fill(diag_mask.unsqueeze(0), float("inf"))
        nn_dist = dist.min(dim=-1).values  # [M, N]
        raw = -torch.log(nn_dist + self.eps).mean()
        return raw.clamp_min(torch.zeros_like(raw))


# ---------------------------------------------------------------------------
# Coordinate-level D-KoLeo (crest) and calibration builders
# ---------------------------------------------------------------------------
# Finding from docs/repulsion_uniformity_frontier.md and
# docs/koleo_variants_deep_dive.md: the sample-axis spherical nearest-neighbour
# repulsion in DKoleoLoss is strictly O(g)-invariant (float64 gradient on the
# rotation angles ~1e-17), so it cannot improve a rotation.  The ONLY
# uniformisation objective on the rotation freedom that reduces INT4 error is
# coordinate-energy equalisation (crest), which lowers ||z||_inf / rms(z) and
# hence the per-vector-block AbsMax scale.  CoordinateCrestLoss is that
# mechanism, expressed as a smooth log-sum-exp repulsion of peak coordinates.


class CoordinateCrestLoss(nn.Module):
    """Coordinate-level D-KoLeo: repel peak coordinates within each block.

    For each block m, with v = z[:, m, :].reshape(-1) and rms(v) = sqrt(mean(v^2))::

        L_crest(z) = mean_m beta^{-1} log( mean_i exp(beta |v_i| / rms(v)) )

    Minimising this upper bound on max|v_i| / rms(v) flattens the coordinate
    energy spectrum, lowering the AbsMax scale s = clip * ||z||_inf / qmax.
    Unlike sample-axis DKoleo, it has a non-zero gradient w.r.t. Givens angles.

    Args:
        beta: Soft-max inverse temperature (default 4.0).
        eps: Numerical floor for rms.
    """

    def __init__(self, beta: float = 4.0, eps: float = 1e-8):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if isinstance(z, dict):
            z = z.get("dk_input", z.get("z", z.get("z_hat")))
        if z.dim() != 3:
            raise ValueError(f"z must be [N, M, g], got {tuple(z.shape)}")
        blocks = z.permute(1, 0, 2).contiguous()          # [M, N, g]
        v = blocks.reshape(blocks.shape[0], -1)           # [M, N*g]
        rms = v.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(self.eps)
        u = self.beta * v.abs() / rms
        return (torch.logsumexp(u, dim=-1) - math.log(u.shape[-1])).mean() / self.beta


class GridCrestLoss(nn.Module):
    """Relative grid distortion plus smooth peaks within each actual scale group.

    Hold integer codes fixed locally, retaining the AbsMax scale derivative.
    Both sides of the grid are required regardless of dk_on_z_hat.
    """

    def __init__(self, beta=4.0, crest_weight=0.005):
        super().__init__()
        if not math.isfinite(beta) or beta <= 0 or not math.isfinite(crest_weight) or crest_weight < 0:
            raise ValueError("Expected positive beta and nonnegative crest_weight")
        self.beta = beta
        self.crest_weight = crest_weight

    def forward(self, context):
        z, target, scale = (context[k] for k in ("z", "z_hat", "scale"))
        if z.dtype in (torch.float16, torch.bfloat16):
            z, target, scale = z.float(), target.float(), scale.float()
        if scale.shape == z.shape[1:2]:
            groups = z.transpose(0, 1).flatten(1)
            scale = scale[None, :, None]
        elif scale.shape == z.shape[:2]:
            groups = z
            scale = scale[..., None]
        else:
            raise ValueError("Expected scale [M] or [N,M]")
        codes = (target.detach() / scale.detach().clamp_min(1e-20)).round()
        error = (z - codes * scale).square().mean()
        distortion = error / z.detach().square().mean().clamp_min(1e-20)
        rms = groups.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
        peaks = torch.logsumexp(self.beta * groups.abs() / rms, -1)
        crest = (peaks.mean() - math.log(groups.size(-1))) / self.beta
        return distortion + self.crest_weight * crest


def build_dk_context(out: dict, cfg) -> dict:
    """Build the regulariser payload, preserving all quantiser metadata.

    Returns a shallow copy of ``out`` (so ``z``, ``z_hat``, ``scale`` keep their
    original data pointers) plus ``"dk_input"``, the tensor selected by the
    shipped ``dk_on_z_hat`` compatibility flag, and ``"dk_on_z_hat"``.
    Restores the missing symbol required by ``train/calibrate_rotations.py``
    and ``qwen25vl_quant/calibration.py``.
    """
    on_z_hat = bool(getattr(cfg, "dk_on_z_hat", True))
    key = "z_hat" if on_z_hat else "z"
    payload = dict(out)
    payload["dk_input"] = out[key]
    payload["dk_on_z_hat"] = on_z_hat
    return payload


def build_dk_loss(cfg):
    """Instantiate the configured DKoleo / coordinate-crest regulariser.

    ``dk_loss_type``:
      * ``"legacy"`` / ``"projected_qgr"`` -> original spherical DKoleoLoss;
      * ``"crest"`` -> CoordinateCrestLoss (recommended: rotation-differentiable,
        pooled across rows).
      * "grid_crest" -> GridCrestLoss using both z and the deployed grid.
    """
    loss_type = getattr(cfg, "dk_loss_type", "legacy")
    if loss_type in ("grid_crest", "grid_crest_ls"):
        return GridCrestLoss(getattr(cfg, "dk_crest_beta", 4.0),
                             getattr(cfg, "dk_grid_crest_weight", 0.005))
    if loss_type == "crest":
        return CoordinateCrestLoss(beta=float(getattr(cfg, "dk_crest_beta", 4.0)))
    return DKoleoLoss(
        eps=1e-6,
        sample_size=int(getattr(cfg, "dk_sample_size", 128)),
        proj_rank=int(getattr(cfg, "dk_qgr_proj_rank", 0)),
        loss_type=loss_type,
        temp=float(getattr(cfg, "dk_qgr_temp", 0.35)),
    )
