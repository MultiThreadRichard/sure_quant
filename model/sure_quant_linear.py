"""Inference‑time wrapper that applies rotation quantization before a nn.Linear.

Wraps a linear layer so its input is first quantised through the rotation
pipeline, then passed to the original linear layer.
"""

import torch
import torch.nn as nn

from model.sure_quantizer import SureQuantizer


class SureQuantLinear(nn.Module):
    """Linear layer with sure quantization for both input activation and weight.

    Args:
        linear: Original ``nn.Linear`` layer.
        activation_quantizer: Optional ``SureQuantizer`` for activations.
            When ``None``, activations pass through unchanged (weight-only mode).
        weight_quantizer: Optional ``SureQuantizer`` instance for weights.
    """

    def __init__(self, linear: nn.Linear, activation_quantizer: SureQuantizer | None, weight_quantizer: SureQuantizer = None):
        super().__init__()
        if activation_quantizer is not None and linear.in_features != activation_quantizer.dim:
            raise ValueError(
                f"Linear in_features={linear.in_features} must match "
                f"activation SureQuantizer dim={activation_quantizer.dim}"
            )
        if weight_quantizer is not None and linear.out_features != weight_quantizer.dim:
            raise ValueError(
                f"Linear out_features={linear.out_features} must match "
                f"weight SureQuantizer dim={weight_quantizer.dim}"
            )
        
        self.linear = linear
        self.activation_quantizer = activation_quantizer
        self.weight_quantizer = weight_quantizer

    def quantize_weight(self):
        """Quantize the weight on its current device and update it in place."""
        if self.weight_quantizer is None:
            return

        weight = self.linear.weight
        device = weight.device
        dtype = weight.dtype

        # Keep calibration/inference on the same accelerator as the linear
        # weight. ``to(device=...)`` preserves the quantizer's compute dtype.
        self.weight_quantizer.to(device=device)
        self.weight_quantizer.eval()

        with torch.no_grad():
            weight_t = weight.detach().T.contiguous()
            quantized_weight = self.weight_quantizer(weight_t)["x_hat"].T
            weight.copy_(quantized_weight.to(device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply rotation quantization to input, then the linear layer.

        When ``activation_quantizer`` is ``None`` (weight-only mode), the
        input is passed to the linear layer unchanged.

        Args:
            x: Input tensor of shape ``[..., D]``.

        Returns:
            Output tensor of shape ``[..., out_features]``.
        """
        if self.activation_quantizer is None:
            return self.linear(x)
        input_dtype = x.dtype
        original_shape = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        
        out_dict = self.activation_quantizer(x2d.float() if input_dtype in (torch.float16, torch.bfloat16) else x2d)
        x_hat = out_dict["x_hat"]

        x_hat = x_hat.to(input_dtype)

        y = self.linear(x_hat)
        new_shape = list(original_shape[:-1]) + [y.shape[-1]]
        return y.view(*new_shape)

    def get_weight_rotation_params(self):
        """Get weight rotation parameters for optimization."""
        if self.weight_quantizer is not None:
            return list(self.weight_quantizer.rotation.parameters())
        return []
