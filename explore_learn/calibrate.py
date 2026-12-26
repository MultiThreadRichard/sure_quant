"""Calibrate the Qwen2.5-VL-7B B_all or P_all variant: all 358 W4A4 linears in one run, saved as a single rot.pt.

Variants
  B (B_all): objective V0 = aggregated relative output error, sum_t ||yhat_t - y_t||^2 / sum_t ||y_t||^2.
             All rows weigh equally; no modality split; no distribution term.
  P (P_all): objective V2-FKL-mu0.1 = per-token relative error + mu * FKL(phi(y) || phi(yhat)), mu = 0.1.
             LM linears: modality weights lam = [0.5, 0.5] (visual rows, text rows), each averaged over its rows.
             Vision/merger linears: weight [1, 0] (visual rows only).
  phi(y)_j = y_j^2 / ||y||^2, smoothed as (p + eps) / (1 + d eps), eps = 1e-6.

Linears (358) and their data
  LM decoder, 196 linears (28 layers x q,k,v,o,gate,up,down), in layer order:
    calibration rows = O1 visual tokens (4 x 8 grid on the 16 x 16 merged grid, 32 per image) + all text-content
    tokens (prompt + caption), from flickr30k test-00000 rows 0-127 (CALIB_SPLIT).
    held-out rows (logging only) = all visual + text tokens of rows 128-227 (VAL_SPLIT).
  Vision encoder blocks 0-31 (5 linears each) and merger (2 linears), 162 linears:
    the 4 x 8 grid of merged units per image; block linears get 4 patch rows per unit, merger 1 row per unit.
    down_proj inputs (3420) are zero-padded to 3456 for calibration, and the rot entry records "pad": 3456.

Optimisation (both variants): theta init 0, Adam lr 1e-2, 100 steps; signs seed 42 per linear (rot.py).
Per-linear optimisation is independent, so the calibrated result does not depend on the order of linears.
Row chunks of 4096 with exact gradient accumulation keep memory bounded.

Output: runs/<name>/rot.pt (format "explore_learn_qwen_all_v1", 358 entries, config) and runs/<name>/calib_log.json.

Usage (from this directory):
  python calibrate.py --variant B --name B_all --device cuda:1          # full B_all calibration
  python calibrate.py --variant P --name P_all --device cuda:1          # full P_all calibration
  python calibrate.py --variant P --name smoke_P --cal-images 4 --val-images 2 --device cuda:1   # smoke
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
    from . import rot
    from .common import CALIB_SPLIT, VAL_SPLIT, build_inputs, load_images, load_model_fp16
else:
    import rot
    from common import CALIB_SPLIT, VAL_SPLIT, build_inputs, load_images, load_model_fp16

HERE = Path(__file__).resolve().parent

# ---- constants ----
CHUNK_ROWS = 4096
STEPS = 100
LR = 1e-2
LAM = 0.5          # P: LM modality weights [LAM, LAM]
MU = 0.1           # P: weight of the distribution term
EPS = 1e-6
NUM_LAYERS = 28
IM_START, IM_END, VISION_END, IMAGE_PAD = 151644, 151645, 151653, 151655
LM_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
VIS = "model.visual"
BLOCK_LINEARS = ("attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
MERGER_LINEARS = ("merger.mlp.0", "merger.mlp.2")
UNIT_SEL = [r * 16 + c for r in (2, 6, 10, 14) for c in range(1, 16, 2)]   # 32 merged units (4 x 8 grid)
PAD_IN = 3456
FORMAT = "explore_learn_qwen_all_v1"

# objective per variant: B = V0, P = V2 with fixed mu
VARIANTS = {
    "B": {"objective": "V0", "mu": 0.0},
    "P": {"objective": "V2", "mu": MU},
}
VARIANT_NAME = {"B": "B_all: V0 aggregated relative MSE", "P": "P_all: V2-FKL-mu0.1"}


# ================= data: LM decoder =================

def layer_names(layer: int) -> list[str]:
    return [f"model.language_model.layers.{layer}.{s}" for s in LM_SUFFIXES]


def token_roles(ids: list[int]) -> tuple[list[int], list[int]]:
    """Positions of visual tokens and of text-content tokens (prompt + caption) in one chat sequence."""
    vision = [i for i, t in enumerate(ids) if t == IMAGE_PAD]
    ve = ids.index(VISION_END)
    first_end = ids.index(IM_END, ve)                       # end of the user turn
    prompt = list(range(ve + 1, first_end))
    last_start = max(i for i, t in enumerate(ids) if t == IM_START)
    last_end = max(i for i, t in enumerate(ids) if t == IM_END)
    caption = list(range(last_start + 3, last_end))         # skip <|im_start|>, 'assistant', newline
    return vision, prompt + caption


def o1_positions(vision: list[int]) -> list[int]:
    """4 x 8 regular grid on the 16 x 16 merged visual grid: rows {2, 6, 10, 14}, odd columns 1..15."""
    if len(vision) != 256:
        raise ValueError(f"expected 256 visual tokens, got {len(vision)}")
    return [vision[16 * r + c] for r in (2, 6, 10, 14) for c in range(1, 16, 2)]


class _Stop(Exception):
    pass


@torch.no_grad()
def capture_layer(model, processor, split, layer: int, device: str, names: list[str], mode: str):
    """Inputs of one decoder layer's linears. mode 'cal': O1 visual + text rows; 'hold': all visual + text rows.

    Returns ({linear name: [N, d] fp16 CPU}, labels [N]) with label 0 = visual row, 1 = text row.
    The forward is stopped after the layer's down_proj, so later layers are not computed.
    """
    mods = dict(model.named_modules())
    store = {n: [] for n in names}
    labels = []
    cur: dict[str, torch.Tensor] = {}
    handles = []

    def make_pre(name):
        def pre(_m, inp):
            cur[name] = inp[0].reshape(-1, inp[0].shape[-1]).to("cpu", torch.float16)
        return pre

    for n in names:
        handles.append(mods[n].register_forward_pre_hook(make_pre(n)))
    down = layer_names(layer)[-1]

    def stop(_m, _i, _o):
        raise _Stop()

    handles.append(mods[down].register_forward_hook(stop))
    try:
        for _, img, caps in load_images(split):
            inputs, _ = build_inputs(processor, img, caps[0], device)
            ids = inputs.input_ids[0].tolist()
            vision, text = token_roles(ids)
            sel_v = o1_positions(vision) if mode == "cal" else vision
            pos = torch.tensor(sel_v + text)
            labels.append(torch.tensor([0] * len(sel_v) + [1] * len(text)))
            cur.clear()
            try:
                model(**inputs)
            except _Stop:
                pass
            for n in names:
                store[n].append(cur[n][pos])
    finally:
        for h in handles:
            h.remove()
    return {n: torch.cat(v) for n, v in store.items()}, torch.cat(labels)


# ================= data: vision encoder and merger =================

def vision_names(num_blocks: int = 32) -> list[str]:
    names = [f"{VIS}.blocks.{i}.{s}" for i in range(num_blocks) for s in BLOCK_LINEARS]
    names += [f"{VIS}.{s}" for s in MERGER_LINEARS]
    return names


@torch.no_grad()
def capture_vision(model, processor, split, device: str):
    """Rows of every vision/merger linear input for the selected merged units (CPU fp16).

    Inside the vision encoder tokens are reordered by window_index; the selection is made on window_index
    (block linears: 4 patch rows per unit; merger: 1 row per unit).
    """
    names = vision_names()
    mods = dict(model.named_modules())
    vis = mods[VIS]
    store = {n: [] for n in names}
    cur: dict[str, torch.Tensor] = {}
    handles = []

    def make_pre(n):
        def pre(_m, inp):
            cur[n] = inp[0].reshape(-1, inp[0].shape[-1])
        return pre

    for n in names:
        handles.append(mods[n].register_forward_pre_hook(make_pre(n)))
    sel = torch.tensor(UNIT_SEL)
    try:
        for _, img, _caps in load_images(split):
            inputs = build_inputs(processor, img, None, device)
            thw = inputs.image_grid_thw
            wi, _ = vis.get_window_index(thw.to(device))
            wi = wi.cpu()
            keep_unit = torch.isin(wi, sel)
            keep_patch = keep_unit.repeat_interleave(4)
            cur.clear()
            vis(inputs.pixel_values.to(device, torch.float16), grid_thw=thw.to(device))
            for n in names:
                x = cur[n].to("cpu", torch.float16)
                keep = keep_patch if x.shape[0] == keep_patch.shape[0] else keep_unit
                store[n].append(x[keep])
    finally:
        for h in handles:
            h.remove()
    return {n: torch.cat(v) for n, v in store.items()}


# ================= objective =================

def phi(y: torch.Tensor) -> torch.Tensor:
    e = y.pow(2)
    return e / e.sum(1, keepdim=True).clamp_min(1e-30)


def smooth(p: torch.Tensor) -> torch.Tensor:
    d = p.shape[1]
    return (p + EPS) / (1 + d * EPS)


def fkl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Per-row forward KL(p || q) between smoothed distributions (p: FP output, q: quantised output)."""
    return (p * (p.log() - q.log())).sum(1)


def chunk_loss(objective: str, mu: float, y, yh, lab, den: float, n_vis: int, n_txt: int, w: list[float]):
    """Loss of one row chunk. V0: sum of squared errors / den. V2: sum_m w_m * mean_{rows in m} (rel. err + mu*FKL)."""
    err = (yh - y).pow(2).sum(1)
    if objective == "V0":
        return err.sum() / den
    yn = y.pow(2).sum(1).clamp_min(1e-30)
    term = err / yn + mu * fkl(smooth(phi(y)), smooth(phi(yh)))
    p0 = (term * (lab == 0)).sum() / n_vis
    p1 = (term * (lab == 1)).sum() / n_txt
    return w[0] * p0 + w[1] * p1


def reg_lse_crest(z: torch.Tensor, beta: float = 4.0, eps: float = 1e-8) -> torch.Tensor:
    """Smooth per-group crest factor: ``(1/beta) * log(mean_j exp(beta * |z_j| / rms(z)))``.

    @param z Rotated block tensor of shape ``[N, G, GROUP]``.
    @param beta LogSumExp sharpness parameter controlling peak focus.
    @param eps Numerical stability floor for RMS normalisation.
    @returns Scalar mean smooth crest factor across rows and groups.
    """
    g = z.shape[-1]
    rms = z.pow(2).mean(dim=-1, keepdim=True).clamp_min(eps).sqrt()
    u = z.abs() / rms
    return ((torch.logsumexp(beta * u, dim=-1) - math.log(g)) / beta).mean()


def reg_renyi2_incoh(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-group Rényi-2 collision entropy gap (log non-central kurtosis).

    @param z Rotated block tensor of shape ``[N, G, GROUP]``.
    @param eps Numerical stability floor.
    @returns Scalar mean ``log(g * sum_j (z_j^2 / ||z||^2)^2)`` across rows and groups.
    """
    g = z.shape[-1]
    e = z.pow(2)
    p = e / e.sum(dim=-1, keepdim=True).clamp_min(eps)
    coll = (p * p).sum(dim=-1).clamp_min(eps)
    return torch.log(g * coll).mean()


def compute_uniformity_reg(z: torch.Tensor, reg_type: str, beta: float = 4.0) -> torch.Tensor:
    """Dispatch optional per-group uniformity regulariser by name.

    @param z Rotated block tensor ``[N, G, GROUP]``.
    @param reg_type One of ``"lse_crest"`` or ``"renyi2_incoh"``.
    @param beta Sharpness parameter (used by ``"lse_crest"``).
    @returns Scalar regularisation loss.
    """
    if reg_type == "grid_crest":
        # Use P's actual unclipped grid. Detach codes only, retaining ds/dtheta.
        scale = (z.abs().amax(-1, keepdim=True) / rot.QMAX).clamp_min(1e-8)
        codes = (z.detach() / scale.detach()).round().clamp(rot.QMIN, rot.QMAX)
        # Mean row-relative error makes the regulariser additive over chunks.
        power = z.detach().square().mean((1, 2)).clamp_min(1e-20)
        grid = ((z - codes * scale).square().mean((1, 2)) / power).mean()
        return grid + 0.005 * reg_lse_crest(z, beta=beta)
    if reg_type == "lse_crest":
        return reg_lse_crest(z, beta=beta)
    if reg_type == "renyi2_incoh":
        return reg_renyi2_incoh(z)
    raise ValueError(f"Unsupported reg_type: {reg_type!r}")


def loss_and_grad(W, X, lab, theta, signs, cfg, den, device) -> float:
    """Exact gradient of the objective (plus optional uniformity regulariser) w.r.t. theta."""
    M = rot.rotation_matrices(theta, signs)
    Ml = M.detach().requires_grad_(True)           # leaves: no graph is shared between chunks
    reg_type = cfg.get("reg_type", "none")
    reg_lambda = float(cfg.get("reg_lambda", 0.0))
    reg_beta = float(cfg.get("reg_beta", 4.0))
    use_reg = reg_type != "none" and reg_lambda > 0.0

    Wq = rot.quant_weight(W, Ml)
    Wql = Wq.detach().requires_grad_(True)
    total = 0.0
    n_total = float(X.shape[0])
    for s in range(0, X.shape[0], CHUNK_ROWS):
        xc = X[s:s + CHUNK_ROWS].to(device, torch.float32)
        labc = lab[s:s + CHUNK_ROWS].to(device)
        with torch.no_grad():
            y = xc @ W.T
        xr = rot.rotate_blocks(xc, Ml)
        qx = rot.fake_quant_int4(xr).reshape(xc.shape[0], -1)
        yh = qx @ Wql.T
        loss = chunk_loss(cfg["objective"], cfg["mu"], y, yh, labc, den, cfg["n_vis"], cfg["n_txt"], cfg["w"])
        if use_reg:
            # Exact row-weighted average across chunks so activation regulariser is chunk-size invariant.
            loss = loss + (reg_lambda * (xc.shape[0] / n_total)) * compute_uniformity_reg(xr, reg_type, reg_beta)
        loss.backward()
        total += loss.item()
    if use_reg:
        wr = rot.rotate_blocks(W, Ml)
        w_reg = reg_lambda * compute_uniformity_reg(wr, reg_type, reg_beta)
        w_reg.backward()
        total += w_reg.item()
    Wq.backward(Wql.grad)
    M.backward(Ml.grad)
    return total


@torch.no_grad()
def target_energy(W, X, device) -> float:
    e = 0.0
    for s in range(0, X.shape[0], CHUNK_ROWS):
        xc = X[s:s + CHUNK_ROWS].to(device, torch.float32)
        e += float((xc @ W.T).pow(2).sum())
    return max(e, 1e-12)


@torch.no_grad()
def evaluate(W, X, lab, theta, signs, cfg, device) -> dict:
    """Logging only: aggregated relative error, per-modality mean relative error (rec_*) and FKL (dist_*)."""
    M = rot.rotation_matrices(theta, signs)
    Wq = rot.quant_weight(W, M)
    rec = {0: [], 1: []}
    dist = {0: [], 1: []}
    num = den = 0.0
    for s in range(0, X.shape[0], CHUNK_ROWS):
        xc = X[s:s + CHUNK_ROWS].to(device, torch.float32)
        labc = lab[s:s + CHUNK_ROWS].to(device)
        y = xc @ W.T
        yh = rot.fake_quant_int4(rot.rotate_blocks(xc, M)).reshape(xc.shape[0], -1) @ Wq.T
        err = (yh - y).pow(2).sum(1)
        yn = y.pow(2).sum(1).clamp_min(1e-30)
        num += float(err.sum())
        den += float(yn.sum())
        r = err / yn
        if cfg["objective"] == "V2":
            d = fkl(smooth(phi(y)), smooth(phi(yh)))
        for m in (0, 1):
            mask = labc == m
            if mask.any():
                rec[m].append(r[mask])
                if cfg["objective"] == "V2":
                    dist[m].append(d[mask])
    out = {"agg": num / max(den, 1e-30)}
    for m, tag in ((0, "vis"), (1, "txt")):
        out[f"rec_{tag}"] = float(torch.cat(rec[m]).mean()) if rec[m] else float("nan")
        if cfg["objective"] == "V2":
            out[f"dist_{tag}"] = float(torch.cat(dist[m]).mean()) if dist[m] else float("nan")
    return out


# ================= per-linear optimisation =================

def optimize_linear(W, X_cal, lab_cal, X_hold, lab_hold, cfg, device, steps: int = STEPS, lr: float = LR):
    """theta init 0, Adam for ``steps`` steps on the calibration rows; held-out metrics before and after.

    @param steps Number of Adam steps (default: module constant ``STEPS``).
    @param lr Adam learning rate (default: module constant ``LR``); exposed for hyper-parameter search.
    """
    groups = W.shape[1] // rot.GROUP
    signs = rot.make_signs(groups, rot.SIGN_SEED).to(device)
    theta = torch.zeros(groups, rot.STAGES, rot.PAIRS, device=device, requires_grad=True)
    den = target_energy(W, X_cal, device)
    before_cal = evaluate(W, X_cal, lab_cal, theta, signs, cfg, device)
    before_hold = evaluate(W, X_hold, lab_hold, theta, signs, cfg, device) if X_hold is not None else None
    opt = torch.optim.Adam([theta], lr=lr)
    first = last = None
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        val = loss_and_grad(W, X_cal, lab_cal, theta, signs, cfg, den, device)
        opt.step()
        first = val if s == 0 else first
        last = val
    after_cal = evaluate(W, X_cal, lab_cal, theta.detach(), signs, cfg, device)
    after_hold = evaluate(W, X_hold, lab_hold, theta.detach(), signs, cfg, device) if X_hold is not None else None
    state = {"signs": signs.detach().cpu(), "theta": theta.detach().cpu(), "groups": groups}
    info = {"loss_first": first, "loss_last": last, "cal_before": before_cal, "cal_after": after_cal,
            "hold_before": before_hold, "hold_after": after_hold}
    return state, info


def calibrate_vision_linear(name, W, Xc, Xv, alg, device, lr: float = LR):
    """Vision / merger linear: rows are visual only (w = [1, 0]); down_proj inputs are zero-padded 3420 -> 3456.

    @param lr Adam learning rate forwarded to ``optimize_linear`` (default: module constant ``LR``).
    """
    pad_to = None
    if name.endswith("mlp.down_proj"):
        pad_to = PAD_IN
        W = F.pad(W, (0, PAD_IN - W.shape[1]))
        Xc = F.pad(Xc, (0, PAD_IN - Xc.shape[1]))
        Xv = F.pad(Xv, (0, PAD_IN - Xv.shape[1]))
    W = W.to(device, torch.float32)
    lab_c = torch.zeros(Xc.shape[0], dtype=torch.long)
    lab_v = torch.zeros(Xv.shape[0], dtype=torch.long)
    cfg = dict(alg, n_vis=Xc.shape[0], n_txt=1, w=[1.0, 0.0])
    state, info = optimize_linear(W, Xc, lab_c, Xv, lab_v, cfg, device, lr=lr)
    if pad_to:
        state["pad"] = pad_to
    return state, info


# ================= main =================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=("B", "P"), required=True, help="B = B_all (V0), P = P_all (V2-FKL-mu0.1)")
    ap.add_argument("--name", default=None, help="output directory name under runs/ (default: <variant>_all)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--cal-images", type=int, default=None, help="default: 128 (CALIB_SPLIT)")
    ap.add_argument("--val-images", type=int, default=None, help="default: 100 (VAL_SPLIT)")
    ap.add_argument("--reg-type", choices=("none", "lse_crest", "renyi2_incoh", "grid_crest"), default="none",
                    help="optional per-group uniformity regulariser (default: none)")
    ap.add_argument("--reg-lambda", type=float, default=0.0,
                    help="weight for --reg-type regulariser (default: 0.0, disabled)")
    ap.add_argument("--reg-beta", type=float, default=4.0,
                    help="LogSumExp sharpness beta for lse_crest (default: 4.0)")
    ap.add_argument("--lr", type=float, default=LR,
                    help=f"Adam learning rate for theta (default: {LR})")
    args = ap.parse_args()

    name = args.name or f"{args.variant}_all"
    cal_split = CALIB_SPLIT if args.cal_images is None else (CALIB_SPLIT[0], 0, args.cal_images)
    val_split = VAL_SPLIT if args.val_images is None else (VAL_SPLIT[0], VAL_SPLIT[1], VAL_SPLIT[1] + args.val_images)
    alg = dict(VARIANTS[args.variant], reg_type=args.reg_type, reg_lambda=args.reg_lambda, reg_beta=args.reg_beta)
    out_dir = HERE / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, processor = load_model_fp16(args.device)
    mods = dict(model.named_modules())
    state, log = {}, []

    # 1. vision encoder + merger (162 linears)
    Xc_all = capture_vision(model, processor, cal_split, args.device)
    Xv_all = capture_vision(model, processor, val_split, args.device)
    print(f"[vision] captured {len(Xc_all)} linears ({time.time() - t0:.0f}s)", flush=True)
    for n in vision_names():
        t1 = time.time()
        W = mods[n].weight.detach()
        st, info = calibrate_vision_linear(n, W, Xc_all[n].float(), Xv_all[n].float(), alg, args.device, lr=args.lr)
        state[n] = st
        log.append({"name": n, "scope": "vision", **alg, **info, "seconds": round(time.time() - t1, 1)})
        print(f"[vision] {n}: loss {info['loss_first']:.5f}->{info['loss_last']:.5f}  "
              f"hold agg {info['hold_before']['agg']:.5f}->{info['hold_after']['agg']:.5f}  "
              f"({time.time() - t1:.0f}s)", flush=True)
    del Xc_all, Xv_all

    # 2. LM decoder (196 linears), layer by layer
    lam_w = [LAM, 1.0 - LAM]
    for layer in range(NUM_LAYERS):
        names = layer_names(layer)
        t1 = time.time()
        Xc, lc = capture_layer(model, processor, cal_split, layer, args.device, names, "cal")
        Xv, lv = capture_layer(model, processor, val_split, layer, args.device, names, "hold")
        cfg = dict(alg, n_vis=int((lc == 0).sum()), n_txt=int((lc == 1).sum()), w=lam_w)
        print(f"[lm] layer {layer}: calibration rows {lc.shape[0]} (vis {cfg['n_vis']}, txt {cfg['n_txt']}), "
              f"held-out rows {lv.shape[0]} ({time.time() - t1:.0f}s)", flush=True)
        for n in names:
            t2 = time.time()
            W = mods[n].weight.detach().to(args.device, torch.float32)
            st, info = optimize_linear(W, Xc[n], lc, Xv[n], lv, cfg, args.device, lr=args.lr)
            state[n] = st
            log.append({"name": n, "scope": "lm", **alg, **info, "seconds": round(time.time() - t2, 1)})
            print(f"[lm] {n}: loss {info['loss_first']:.5f}->{info['loss_last']:.5f}  "
                  f"hold agg {info['hold_before']['agg']:.5f}->{info['hold_after']['agg']:.5f}  "
                  f"({time.time() - t2:.0f}s)", flush=True)

    # 3. save
    config = {"name": name, "model": "qwen2.5-vl-7b-instruct", "variant": args.variant,
              "algorithm": VARIANT_NAME[args.variant],               "objective": alg["objective"], "mu": alg["mu"],
              "reg_type": alg["reg_type"], "reg_lambda": alg["reg_lambda"], "reg_beta": alg["reg_beta"],
              "lam": lam_w if args.variant == "P" else None, "steps": STEPS, "lr": args.lr,
              "sign_seed": rot.SIGN_SEED, "theta_init": 0, "group": rot.GROUP,
              "cal_split": list(cal_split), "val_split": list(val_split), "n_linears": len(state),
              "lm_data": "O1 visual (32/img) + all text content tokens; held-out: all visual + text",
              "vision_data": "selected visual units (4x8 grid); vision rows only; w=[1,0]",
              "merged_from_existing_rot": False}
    torch.save({"format": FORMAT, "layers": state, "config": config}, out_dir / "rot.pt")
    (out_dir / "calib_log.json").write_text(json.dumps({"config": config, "layers": log}, indent=1, default=str),
                                            encoding="utf-8")
    print(f"saved {len(state)} linears to {out_dir / 'rot.pt'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
