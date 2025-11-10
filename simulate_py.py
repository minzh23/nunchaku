from typing import Optional

import torch
from torch import nn

from unpack import unpack_lowrank_weight, unpack_weight, unpack_scale, unpack_micro_scale

import torch.nn.functional as F
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F

class NunchakuLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 32,
        bias: bool = True,
        precision: str = "int4",
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ):
        super(nn.Linear, self).__init__()
        self.register_buffer("dequantized_weight", None)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        self.precision = precision
        self.torch_dtype = torch_dtype
        self.group_size = None

        if precision == "nvfp4":
            self.group_size = 16
        elif precision == "int4":
            self.group_size = 64
        else:
            raise ValueError(f"Invalid precision: {precision}")

        self.qweight = nn.Parameter(
            torch.empty(out_features, in_features // 2, dtype=torch.int8, device=device), requires_grad=False
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=torch_dtype, device=device), requires_grad=False)
            if bias
            else None
        )

        self.wscales = nn.Parameter(
            torch.empty(
                in_features // self.group_size,
                out_features,
                dtype=torch_dtype if precision == "int4" else torch.float8_e4m3fn,
                device=device,
            ),
            requires_grad=False,
        )
        self.smooth_factor = nn.Parameter(
            torch.empty(in_features, dtype=torch_dtype, device=device), requires_grad=False
        )
        self.smooth_factor_orig = nn.Parameter(
            torch.empty(in_features, dtype=torch_dtype, device=device), requires_grad=False
        )

        self.proj_down = nn.Parameter(torch.empty(in_features, rank, dtype=torch_dtype, device=device))
        self.proj_up = nn.Parameter(torch.empty(out_features, rank, dtype=torch_dtype, device=device))

        self.wtscale = None
        self.wcscales = None
        if precision == "nvfp4":
            self.wtscale = nn.Parameter(torch.ones(1, dtype=torch_dtype, device=device), requires_grad=False)
            self.group_size = 16
            self.wcscales = nn.Parameter(
                torch.ones(out_features, dtype=torch_dtype, device=device), requires_grad=False
            )
        else:
            self.group_size = 64

        self.act_unsigned = False
        self.packed = True
        self.hidden_dim = 3072

        self.split = False
    def dequantize_weight(self) -> torch.Tensor:
        if self.precision == "nvfp4":            
            codebook = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                dtype=self.torch_dtype,
                device=self.qweight.device,
            )
            looked_up_weights = codebook[self.qweight]
            
            looked_up_weights = looked_up_weights.view(self.out_features, self.in_features // self.group_size, self.group_size)            
            wscales = self.wscales.view(self.out_features, self.in_features // self.group_size, 1)
            wcscales = self.wcscales.view(self.out_features, 1, 1)
            wtscale = self.wtscale
            dequantized_weight = looked_up_weights * wscales * wcscales * wtscale
        else:
            qweight = self.qweight.view(self.out_features, self.in_features//self.group_size, self.group_size).to(self.torch_dtype)
            scales = self.wscales.view(self.out_features, self.in_features//self.group_size, 1)
            dequantized_weight = qweight * scales

        return dequantized_weight.view(self.out_features, self.in_features)

    @classmethod
    def from_linear(cls, linear: nn.Linear, **kwargs):
        in_features = kwargs.pop("in_features", linear.in_features)
        return cls(
            in_features=in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            torch_dtype=linear.weight.dtype,
            device=linear.weight.device,
            **kwargs,
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1 : Unpacking and dequantization at the beginning. (Verified)
        if self.packed: 
            self.proj_down.data = unpack_lowrank_weight(self.proj_down.data, down=True)
            self.proj_up.data = unpack_lowrank_weight(self.proj_up.data, down=False)
            self.qweight.data = unpack_weight(self.qweight.data, n=self.out_features, k=self.in_features, bits=4)
            self.smooth_factor.data = unpack_scale(self.smooth_factor.data, n=self.in_features, group_size=self.group_size).view(-1)
            if self.bias is not None:
                self.bias.data = unpack_scale(self.bias.data, n=self.out_features, group_size=self.group_size).view(-1)

            if self.precision == "nvfp4":
                self.wscales.data = unpack_micro_scale(self.wscales.data, n=self.out_features, group_size=self.group_size)
                self.wcscales.data = unpack_scale(self.wcscales.data, n=self.out_features, group_size=self.group_size)
            else:
                self.wscales.data = unpack_scale(self.wscales.data, n=self.out_features, group_size=self.group_size)
            self.dequantized_weight = self.dequantize_weight()
            del self.qweight
            del self.wscales
            del self.smooth_factor_orig
            self.packed = False
        # Step 2 : LoRA branch
        if self.proj_down.sum() != 0:
            lora_output = (x @ self.proj_down.t()) @ self.proj_up.t()
        else:
            lora_output = 0
            
        # Step 3 : Smooth
        smooth_factor_qkv = self.smooth_factor
        # Step 4 : GeLU shift (ONLY INT4)
        if self.split:
            x_smoothed = (x + 0.171875) / smooth_factor_qkv
        else:
            x_smoothed = x / smooth_factor_qkv
        
        batch_size, seq_len, channels = x_smoothed.shape
        # Step 5 : Activation quantization and dequantization.
        x_smoothed = x_smoothed.view(batch_size * seq_len, channels)
        
        x_smoothed = ActivationQuantSTE.apply(x_smoothed, self.precision, channels, self.torch_dtype, self.split)

        x_smoothed = x_smoothed.view(batch_size, seq_len, channels)
        # Step 6 : Main branch
        main_output = F.linear(x_smoothed, self.dequantized_weight)
        # Step 6.1 : Forward: identity mapping ; Backward: gradient quantization and dequantization
        main_output = QuantizeGradientSTE.apply(
            main_output, 
            self.precision, 
            self.out_features, 
            self.torch_dtype,
        )
        # Step 7 : Merge outputs
        output = main_output + lora_output

        if self.bias is not None:
            output += self.bias

        return output
class QuantizeGradientSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, precision, channels, dtype):
        ctx.precision = precision
        ctx.channels = channels
        ctx.dtype = dtype
        
        return input

    @staticmethod
    def backward(ctx, grad_output):
        precision = ctx.precision
        channels = ctx.channels
        dtype = ctx.dtype
        unsigned = False 
        stochastic = False
        original_shape = grad_output.shape

        grad_reshaped = grad_output.view(-1, channels)

        quantized_grad, dq_tuple = ActivationQuantSTE.quantize(
            grad_reshaped, 
            precision, 
            unsigned,
            stochastic
        )

        dequantized_grad = ActivationQuantSTE.unquantize(
            quantized_grad, 
            dq_tuple, 
            channels, 
            precision, 
            dtype,
            unsigned
        )
        dequantized_grad_orig_shape = dequantized_grad.view(original_shape)

        # error = grad_output - dequantized_grad_orig_shape
        
        # mae = torch.mean(torch.abs(error))
        
        # mse = torch.mean(torch.square(error))
        
        # print(f"--- [Backward Quant Error] ---")
        # print(f"    Original Grad Mean (abs): {torch.mean(torch.abs(grad_output)).item():.6e}")
        # print(f"    Dequantized Grad Mean (abs): {torch.mean(torch.abs(dequantized_grad_orig_shape)).item():.6e}")
        # print(f"    MAE: {mae.item():.6e}")
        # print(f"    MSE: {mse.item():.6e}")
        # print(f"------------------------------")

        return dequantized_grad_orig_shape, None, None, None
class StraightThroughEstimator(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        return torch.round(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output
class ActivationQuantSTE(torch.autograd.Function):
    @staticmethod
    def quantize(input: torch.Tensor, precision: str, unsigned: bool = False, stochastic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, channels = input.shape
        is_nvfp4 = precision == "nvfp4" 

        if is_nvfp4:
            G = 16
            oscales_dtype = input.dtype
            q_max_val = 6.0
            
            x_grouped = input.view(batch_size, channels // G, G)
            
            max_abs_val = torch.max(torch.abs(x_grouped), dim=2, keepdim=True)[0]
            F8_MAX = 448.0
            min_val = torch.finfo(input.dtype).tiny
            max_abs_val.clamp_(min=min_val)

            dequant_scales = max_abs_val / q_max_val

            dequant_scales.clamp_(max=F8_MAX)
            
            scaled_x = x_grouped / dequant_scales
            if stochastic:
                codebook_pos = torch.tensor(
                    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], 
                    device=input.device, 
                    dtype=input.dtype
                )
                codebook_pos_boundaries = torch.tensor(
                    [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], 
                    device=input.device, 
                    dtype=input.dtype
                )

                scaled_x_abs = scaled_x.abs()

                floor_index = torch.searchsorted(codebook_pos_boundaries, scaled_x_abs)
                ceil_index = (floor_index + 1).clamp(max=7) 

                val_f = codebook_pos[floor_index]
                val_c = codebook_pos[ceil_index]
                
                denominator = val_c - val_f
                numerator = scaled_x_abs - val_f
                
                prob_ceil = torch.where(denominator > 1e-9, numerator / denominator, 0.0) 
                
                rand_val = torch.rand_like(scaled_x_abs)
                indices_pos = torch.where(rand_val < prob_ceil, ceil_index, floor_index)
            else:
                boundaries = torch.tensor(
                    [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], 
                    device=input.device, 
                    dtype=input.dtype
                )
                
                indices_pos = torch.searchsorted(boundaries, scaled_x.abs())
            
            is_negative = scaled_x < 0
            indices = torch.where(is_negative, indices_pos + 8, indices_pos)
            
            q_vals_uint4 = indices.to(torch.uint8)

        else: 
            G = 64
            oscales_dtype = input.dtype
            
            num_groups = channels // G
            x_grouped = input.view(batch_size, num_groups, G)

            if unsigned:
                q_min, q_max = 0, 15
                max_val = torch.max(x_grouped, dim=2, keepdim=True)[0]
                max_val.clamp_(min=1e-6)
                dequant_scales = max_val / q_max
                
                quantized_values = x_grouped / dequant_scales
                rounded_values = torch.round(quantized_values)
                q_vals = rounded_values.clamp(q_min, q_max)
                q_vals_uint4 = q_vals.to(torch.uint8)
            else:
                q_min, q_max_signed = -8, 7
                max_abs_val = torch.max(torch.abs(x_grouped), dim=2, keepdim=True)[0]
                max_abs_val.clamp_(min=1e-6)
                dequant_scales = max_abs_val / q_max_signed
                
                quantized_values = x_grouped / dequant_scales
                rounded_values = torch.round(quantized_values)
                q_vals = rounded_values.clamp(q_min, q_max_signed)
                
                q_vals_int8 = q_vals.to(torch.int8)
                q_vals_uint4 = (q_vals_int8 + 8).clamp(0, 15).to(torch.uint8)

        oscales = dequant_scales.squeeze(-1).T.contiguous().to(oscales_dtype)
        if is_nvfp4:
            # Directly convert to float8 without double quantization
            quantized_oscales_fp8 = oscales.to(torch.float8_e4m3fn)
            # Set meta_scale to 1.0 to skip scaling in unquantize
            meta_scale_fp32 = torch.tensor(1.0, dtype=torch.float32, device=oscales.device)
            dq_tuple = (quantized_oscales_fp8, meta_scale_fp32)
            
            # Original double quantization code (commented out):
            # meta_scale_max = torch.max(torch.abs(oscales))
            # meta_scale_fp32 = (meta_scale_max / F8_MAX).to(torch.float32)
            # meta_scale_fp32.clamp_(min=torch.finfo(torch.float32).tiny)
            # scaled_oscales = oscales / meta_scale_fp32
            # quantized_oscales_fp8 = scaled_oscales.to(torch.float8_e4m3fn)
            # dq_tuple = (quantized_oscales_fp8, meta_scale_fp32)
        else:
            dq_tuple = (oscales, None)
        q_vals_uint4 = q_vals_uint4.view(batch_size, channels)
        val_low = q_vals_uint4[:, 0::2]
        val_high = q_vals_uint4[:, 1::2]
        output = (val_high << 4) | val_low
        
        return output, dq_tuple

    @staticmethod
    def unquantize(quantized_input: torch.Tensor, dq_tuple: tuple,
                   output_channels: int, precision: str, output_dtype: torch.dtype,
                   unsigned: bool = False) -> torch.Tensor:
        oscales_data, meta_scale = dq_tuple

        if meta_scale is not None:
            oscales = oscales_data.to(output_dtype) * meta_scale.to(output_dtype)
        else:
            oscales = oscales_data.to(output_dtype)

        batch_size = quantized_input.shape[0]

        val_low = (quantized_input & 0x0F).to(torch.uint8)
        val_high = ((quantized_input >> 4) & 0x0F).to(torch.uint8)
        
        q_vals_uint4 = torch.empty(batch_size, output_channels, dtype=torch.uint8, device=quantized_input.device)
        q_vals_uint4[:, 0::2] = val_low
        q_vals_uint4[:, 1::2] = val_high

        is_nvfp4 = precision == "nvfp4"

        if is_nvfp4:
            G = 16
            codebook = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                dtype=output_dtype, 
                device=quantized_input.device
            )
            
            dequant_vals = codebook[q_vals_uint4.long()]
        else: 
            G = 64
            if unsigned:
                dequant_vals = q_vals_uint4
            else: 
                dequant_vals = q_vals_uint4.to(torch.int8) - 8
        
        num_groups = output_channels // G
        q_vals_grouped = dequant_vals.view(batch_size, num_groups, G)
        
        oscales_broadcastable = oscales.permute(1, 0).unsqueeze(-1)
        dequantized_grouped = q_vals_grouped * oscales_broadcastable.to(output_dtype)
        
        dequantized_output = dequantized_grouped.view(batch_size, output_channels)
        
        return dequantized_output.to(output_dtype)

    @staticmethod
    def forward(ctx, x, precision, output_channels, output_dtype, unsigned=False):
        quantized_x, dq_tuple = ActivationQuantSTE.quantize(x, precision, unsigned)
        dequantized_x = ActivationQuantSTE.unquantize(quantized_x, dq_tuple, output_channels, precision, output_dtype, unsigned)

        return dequantized_x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None, None

def check_nan(tensor: torch.Tensor, name: str = ""):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"!!!!!! ERROR: NaN or Inf detected in tensor: {name} !!!!!!")
        raise ValueError(f"NaN/Inf detected in tensor '{name}'")

from typing import List, Union, Tuple
import numpy as np

def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
    sequence_dim: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor. This function applies rotary embeddings
    to the given query or key 'x' tensors using the provided frequency tensor 'freqs_cis'. The input tensors are
    reshaped as complex numbers, and the frequency tensor is reshaped for broadcasting compatibility. The resulting
    tensors contain rotary embeddings and are returned as real tensors.

    Args:
        x (`torch.Tensor`):
            Query or key tensor to apply rotary embeddings. [B, H, S, D] xk (torch.Tensor): Key tensor to apply
        freqs_cis (`Tuple[torch.Tensor]`): Precomputed frequency tensor for complex exponentials. ([S, D], [S, D],)

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tuple of modified query tensor and key tensor with rotary embeddings.
    """
    if use_real:
        cos, sin = freqs_cis  # [S, D]
        if sequence_dim == 2:
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        elif sequence_dim == 1:
            cos = cos[None, :, None, :]
            sin = sin[None, :, None, :]
        else:
            raise ValueError(f"`sequence_dim={sequence_dim}` but should be 1 or 2.")

        cos, sin = cos.to(x.device), sin.to(x.device)

        if use_real_unbind_dim == -1:
            # Used for flux, cogvideox, hunyuan-dit
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)  # [B, H, S, D//2]
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            # Used for Stable Audio, OmniGen, CogView4 and Cosmos
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)  # [B, H, S, D//2]
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.")

        out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)

        return out
    else:
        # used for lumina
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)

        return x_out.type_as(x)


def get_1d_rotary_pos_embed(
    dim: int,
    pos: Union[np.ndarray, int],
    theta: float = 10000.0,
    use_real=False,
    linear_factor=1.0,
    ntk_factor=1.0,
    repeat_interleave_real=True,
    freqs_dtype=torch.float32,  #  torch.float32, torch.float64 (flux)
):
    """
    Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim' and the end
    index 'end'. The 'theta' parameter scales the frequencies. The returned tensor contains complex values in complex64
    data type.

    Args:
        dim (`int`): Dimension of the frequency tensor.
        pos (`np.ndarray` or `int`): Position indices for the frequency tensor. [S] or scalar
        theta (`float`, *optional*, defaults to 10000.0):
            Scaling factor for frequency computation. Defaults to 10000.0.
        use_real (`bool`, *optional*):
            If True, return real part and imaginary part separately. Otherwise, return complex numbers.
        linear_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor for the context extrapolation. Defaults to 1.0.
        ntk_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor for the NTK-Aware RoPE. Defaults to 1.0.
        repeat_interleave_real (`bool`, *optional*, defaults to `True`):
            If `True` and `use_real`, real part and imaginary part are each interleaved with themselves to reach `dim`.
            Otherwise, they are concateanted with themselves.
        freqs_dtype (`torch.float32` or `torch.float64`, *optional*, defaults to `torch.float32`):
            the dtype of the frequency tensor.
    Returns:
        `torch.Tensor`: Precomputed frequency tensor with complex exponentials. [S, D/2]
    """
    assert dim % 2 == 0

    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)  # type: ignore  # [S]

    theta = theta * ntk_factor
    freqs = (
        1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=pos.device) / dim)) / linear_factor
    )  # [D/2]
    freqs = torch.outer(pos, freqs)  # type: ignore   # [S, D/2]
    is_npu = freqs.device.type == "npu"
    if is_npu:
        freqs = freqs.float()
    if use_real and repeat_interleave_real:
        # flux, hunyuan-dit, cogvideox
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()  # [S, D]
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()  # [S, D]
        return freqs_cos, freqs_sin
    elif use_real:
        # stable audio, allegro
        freqs_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).float()  # [S, D]
        freqs_sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).float()  # [S, D]
        return freqs_cos, freqs_sin
    else:
        # lumina
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64     # [S, D/2]
        return freqs_cis

def process_qkv_with_rope(
    to_qkv,
    hidden_states: torch.Tensor,
    norm_q,
    norm_k,
    heads: int,
    head_dim: int,
    position_ids: Optional[torch.Tensor] = None,
    axes_dim: Optional[List[int]] = None,
    theta: float = 10000.0,
    use_rope: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Complete function to process hidden_states through to_qkv, apply normalization and rotary embedding.
    
    This function extracts the first part of qkv processing logic from NunchakuFluxFA2Processor,
    including generating rotary embeddings if needed. It's a fully decoupled function that only
    requires the nunchaku linear layer and hidden_states as inputs.
    
    Args:
        to_qkv: nunchaku linear layer for qkv projection
        hidden_states: Input tensor of shape [B, S, C] where C = heads * head_dim
        norm_q: Normalization layer for query
        norm_k: Normalization layer for key
        heads: Number of attention heads
        head_dim: Dimension of each attention head
        position_ids: Optional position indices tensor. 
                     - For 1D: shape [B, S] or [S], will generate sequential positions if None
                     - For multi-axis (e.g., 2D image): shape [S, n_axes] or [B, S, n_axes]
        axes_dim: Optional list of dimensions for each axis (for multi-axis position encoding).
                  If None and position_ids is multi-axis, will split head_dim equally across axes.
                  For 1D case, defaults to [head_dim].
        theta: Rotary base frequency, default 10000.0
        use_rope: Whether to apply rotary positional embedding, default True
        
    Returns:
        Tuple of (query, key, value) tensors, each of shape [B, heads, S, head_dim]
        If use_rope=True, query and key will have rope applied.
    """
    batch_size, seq_len, channels = hidden_states.shape
    assert channels == heads * head_dim, f"Expected channels={heads * head_dim}, got {channels}"
    
    # Generate qkv from hidden_states
    qkv = to_qkv(hidden_states)
    query, key, value = qkv.chunk(3, dim=-1)
    
    # Reshape to [B, S, heads, head_dim]
    query = query.unflatten(-1, (heads, -1))
    key = key.unflatten(-1, (heads, -1))
    value = value.unflatten(-1, (heads, -1))
    
    # Apply normalization
    query = norm_q(query)
    key = norm_k(key)
    
    # Generate and apply rotary embedding if needed
    if use_rope:
        # Generate rotary embedding using FluxPosEmbed logic
        if position_ids is None:
            # Generate sequential 1D positions [0, 1, ..., seq_len-1]
            ids = torch.arange(seq_len, device=hidden_states.device, dtype=torch.float32).unsqueeze(-1)  # [S, 1]
            axes_dim = [head_dim]  # Single axis with full head_dim
        else:
            # Use provided position_ids
            if position_ids.dim() == 1:
                # [S] -> convert to [S, 1] for single axis
                ids = position_ids.float().unsqueeze(-1)  # [S, 1]
                if axes_dim is None:
                    axes_dim = [head_dim]
            elif position_ids.dim() == 2:
                # Could be [B, S] (1D) or [S, n_axes] (multi-axis)
                if position_ids.shape[1] == seq_len and position_ids.shape[0] != seq_len:
                    # [B, S] - 1D position encoding
                    ids = position_ids[0].float().unsqueeze(-1)  # [S, 1]
                    if axes_dim is None:
                        axes_dim = [head_dim]
                else:
                    # [S, n_axes] - multi-axis position encoding
                    ids = position_ids.float()
                    if axes_dim is None:
                        n_axes = ids.shape[-1]
                        axes_dim = [head_dim // n_axes] * n_axes
            elif position_ids.dim() == 3:
                # [B, S, n_axes] - multi-axis position encoding
                ids = position_ids[0].float()  # [S, n_axes]
                if axes_dim is None:
                    n_axes = ids.shape[-1]
                    axes_dim = [head_dim // n_axes] * n_axes
            else:
                raise ValueError(f"position_ids must have 1, 2, or 3 dimensions, got {position_ids.dim()}")
        
        # Determine dtype based on device (following FluxPosEmbed logic)
        is_mps = hidden_states.device.type == "mps"
        is_npu = hidden_states.device.type == "npu"
        freqs_dtype = torch.float32 if (is_mps or is_npu) else torch.float64
        
        # Generate rotary embedding for each axis and concatenate (following FluxPosEmbed.forward)
        n_axes = ids.shape[-1]
        cos_out = []
        sin_out = []
        pos = ids.float()
        for i in range(n_axes):
            cos, sin = get_1d_rotary_pos_embed(
                dim=axes_dim[i],
                pos=pos[:, i],
                theta=theta,
                repeat_interleave_real=True,
                use_real=True,
                freqs_dtype=freqs_dtype,
            )
            cos_out.append(cos)
            sin_out.append(sin)
        freqs_cos = torch.cat(cos_out, dim=-1).to(hidden_states.device)  # [S, head_dim]
        freqs_sin = torch.cat(sin_out, dim=-1).to(hidden_states.device)  # [S, head_dim]
        
        # Apply rotary embedding (expects [B, S, heads, head_dim] with sequence_dim=1)
        image_rotary_emb = (freqs_cos, freqs_sin)
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

    query = query.view(batch_size, seq_len, -1)
    key = key.view(batch_size, seq_len, -1)
    value = value.view(batch_size, seq_len, -1)
    
    qkv = torch.cat([query, key, value], dim=-1)
    return qkv