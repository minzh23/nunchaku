"""
High-performance fused operators for quantized neural network inference.
"""

import torch
from torch.nn import RMSNorm

from nunchaku.models.linear import SVDQW4A4Linear

from ..utils import ceil_divide
from .gemm import svdq_gemm_w4a4_cuda
from .quantize import svdq_quantize_w4a4_act_fuse_lora_cuda
from nunchaku.models.embeddings import unpack_rotemb

HEAD_DIM = 128  # must match EpilogueRMSNormRope::HEAD_DIM


class _FusedQKVNormRotaryFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,                  # (B, S, C_in)
        proj: SVDQW4A4Linear,
        norm_q: RMSNorm | None,
        norm_k: RMSNorm | None,
        rotary_emb: torch.Tensor | None,
        attn_tokens: int,
        packed: bool,
        out_q: torch.Tensor | None,
        out_k: torch.Tensor | None,
        out_v: torch.Tensor | None,
    ):
        B, S, C_in = x.shape
        xs = x.reshape(B * S, C_in)
        qx, ascales, lora_act = svdq_quantize_w4a4_act_fuse_lora_cuda(
            xs, lora_down=proj.proj_down, smooth=proj.smooth_factor, fp4=proj.precision == "nvfp4", pad_size=256
        )

        if not packed:
            out = torch.empty(B * S, proj.out_features, dtype=xs.dtype, device=xs.device)
            svdq_gemm_w4a4_cuda(
                act=qx,
                wgt=proj.qweight,
                out=out,
                ascales=ascales,
                wscales=proj.wscales,
                lora_act_in=lora_act,
                lora_up=proj.proj_up,
                bias=proj.bias,
                fp4=proj.precision == "nvfp4",
                alpha=proj.wtscale,
                wcscales=proj.wcscales,
                norm_q=(norm_q.weight if norm_q is not None else None),
                norm_k=(norm_k.weight if norm_k is not None else None),
                rotary_emb=rotary_emb,
            )
            outputs = out.reshape(B, S, -1)
        else:
            assert out_q is not None and out_k is not None and out_v is not None
            svdq_gemm_w4a4_cuda(
                act=qx,
                wgt=proj.qweight,
                ascales=ascales,
                wscales=proj.wscales,
                lora_act_in=lora_act,
                lora_up=proj.proj_up,
                bias=proj.bias,
                fp4=proj.precision == "nvfp4",
                alpha=proj.wtscale,
                wcscales=proj.wcscales,
                norm_q=(norm_q.weight if norm_q is not None else None),
                norm_k=(norm_k.weight if norm_k is not None else None),
                rotary_emb=rotary_emb,
                out_q=out_q,
                out_k=out_k,
                out_v=out_v,
                attn_tokens=attn_tokens,
            )
            outputs = (out_q, out_k, out_v)

        # Save for backward (minimal)
        ctx.save_for_backward(xs)
        ctx.proj = proj
        ctx.norm_q = norm_q
        ctx.norm_k = norm_k
        ctx.rotary_emb = rotary_emb
        ctx.attn_tokens = attn_tokens
        ctx.eps = 1e-6
        ctx.packed = packed

        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        xs, = ctx.saved_tensors
        proj: SVDQW4A4Linear = ctx.proj
        norm_q: RMSNorm | None = ctx.norm_q
        norm_k: RMSNorm | None = ctx.norm_k
        rotary_emb = ctx.rotary_emb
        eps = ctx.eps
        grad_output = grad_outputs[0]

        if not ctx.packed:
            B, S, _ = grad_output.shape
            N = B * S
            go = grad_output.reshape(N, -1)
        else:
            raise NotImplementedError("packed=True backward for fused_qkv_norm_rottary is not implemented yet; use non-packed output path")

        # Recompute pre-epilogue GEMM outputs (raw_y) without norm/rope
        qx, ascales, lora_act = svdq_quantize_w4a4_act_fuse_lora_cuda(
            xs, lora_down=proj.proj_down, smooth=proj.smooth_factor, fp4=proj.precision == "nvfp4", pad_size=256
        )
        raw_y = torch.empty(N, proj.out_features, dtype=xs.dtype, device=xs.device)
        svdq_gemm_w4a4_cuda(
            act=qx,
            wgt=proj.qweight,
            out=raw_y,
            ascales=ascales,
            wscales=proj.wscales,
            lora_act_in=lora_act,
            lora_up=proj.proj_up,
            bias=proj.bias,
            fp4=proj.precision == "nvfp4",
            alpha=proj.wtscale,
            wcscales=proj.wcscales,
        )

        # Split heads as [N, H, 3, D]
        assert raw_y.shape[1] % (3 * HEAD_DIM) == 0, "out_features must be multiple of 3*HEAD_DIM"
        num_heads = raw_y.shape[1] // (3 * HEAD_DIM)
        raw_y = raw_y.view(N, 3, num_heads, HEAD_DIM)
        go = go.view(N, 3, num_heads, HEAD_DIM)

        # Inverse RoPE for Q and K if rotary_emb provided
        def inv_rope(grad, cos, sin):
            g_even = grad[..., 0::2]  # (..., D//2)
            g_odd  = grad[..., 1::2]  # (..., D//2)
            # 逆旋转 = [[cos, sin], [-sin, cos]] @ [g_even, g_odd]
            rx = g_even * cos + g_odd * sin
            ry = -g_even * sin + g_odd * cos
            out = torch.empty_like(grad)
            out[..., 0::2] = rx
            out[..., 1::2] = ry
            return out

        rotemb_unpacked = unpack_rotemb(rotary_emb)
        cos = rotemb_unpacked[..., 1]
        sin = rotemb_unpacked[..., 0]
        cos = cos.view(N, HEAD_DIM // 2).unsqueeze(1)
        sin = sin.view(N, HEAD_DIM // 2).unsqueeze(1)

        go[:, 0, :, :] = inv_rope(go[:, 0, :, :], cos, sin)
        go[:, 1, :, :] = inv_rope(go[:, 1, :, :], cos, sin)

        # RMSNorm backward for Q & K: y = inv_rms * (gamma ⊙ x)
        def rmsnorm_bwd(gy, x, gamma):
            # gy, x: [N, H, D]; gamma: [D]
            if gamma is None:
                return gy
            g = gy * gamma.view(1, 1, -1)
            inv_rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps) .rsqrt()
            x_mu = x * inv_rms  # not used, but keep for clarity
            coeff = (g * x).mean(dim=-1, keepdim=True) * (inv_rms.pow(2))
            dx = inv_rms * (g - coeff * x)
            return dx

        qx_pre = raw_y[:, 0, :, :]
        kx_pre = raw_y[:, 1, :, :]
        v_pre = raw_y[:, 2, :, :]

        go_q = go[:, 0, :, :]
        go_k = go[:, 1, :, :]
        go_v = go[:, 2, :, :]

        dx_q = rmsnorm_bwd(go_q, qx_pre, (norm_q.weight if norm_q is not None else None))
        dx_k = rmsnorm_bwd(go_k, kx_pre, (norm_k.weight if norm_k is not None else None))
        # dx_q = go_q
        # dx_k = go_k
        dx_v = go_v

        dY = torch.stack([dx_q, dx_k, dx_v], dim=1).reshape(N, num_heads * 3 * HEAD_DIM)

        # Compute dx via backward quant+gemm (LoRA fused path), using backward-packed buffers on proj
        required = [
            getattr(proj, "qweight_bw", None),
            getattr(proj, "wscales_bw", None),
            getattr(proj, "lora_down_bw", None),
            getattr(proj, "lora_up_bw", None),
        ]
        if any(t is None for t in required):
            raise RuntimeError("proj missing backward-packed buffers: qweight_bw/wscales_bw/lora_down_bw/lora_up_bw")

        qgrad, ascales_bw, lora_act_bw = svdq_quantize_w4a4_act_fuse_lora_cuda(
            dY, lora_down=proj.lora_up_bw, smooth=torch.ones(dY.shape[1], dtype=dY.dtype, device=dY.device), fp4=proj.precision == "nvfp4", pad_size=256
        )

        wcscales_bw = torch.full((proj.qweight_bw.shape[0],), proj.wcscales.mean().item(), dtype=proj.wcscales.dtype, device=proj.wcscales.device)
        dx = torch.empty(N, proj.in_features, dtype=xs.dtype, device=xs.device)
        svdq_gemm_w4a4_cuda(
            act=qgrad,
            wgt=proj.qweight_bw,
            out=dx,
            ascales=ascales_bw,
            wscales=proj.wscales_bw,
            lora_act_in=lora_act_bw,
            lora_up=proj.lora_down_bw,
            bias=None,
            fp4=proj.precision == "nvfp4",
            alpha=proj.wtscale if proj.wtscale is not None else 1.0,
            wcscales=wcscales_bw / proj.smooth_factor,
            act_unsigned=False,
        )

        dx = dx.view(B, S, -1)

        if not ctx.packed:
            return dx, None, None, None, None, None, None, None, None, None
        else:
            return dx, None, None, None, None, None, None, None, None, None


def fused_gelu_mlp(x: torch.Tensor, fc1: SVDQW4A4Linear, fc2: SVDQW4A4Linear, pad_size: int = 256) -> torch.Tensor:
    """
    Fused quantized MLP with GELU activation.

    Combines the first quantized linear layer, GELU activation, and the second quantized linear layer into a single CUDA kernel. Supports INT4 and NVFP4 quantization.

    Parameters
    ----------
    x : torch.Tensor, shape (B, S, C_in), dtype float16 or bfloat16
        Input tensor.
    fc1 : SVDQW4A4Linear
        First quantized linear layer (input → hidden).
    fc2 : SVDQW4A4Linear
        Second quantized linear layer (hidden → output).
    pad_size : int, optional
        Batch padding size for CUDA kernel efficiency. Default is 256.

    Returns
    -------
    torch.Tensor, shape (B, S, C_out), dtype as input
        Output tensor.

    Notes
    -----
    - Notations:

      - B: batch size
      - S: sequence length
      - C_in: input features
      - C_out: output features
    - For INT4 quantization, GELU activations are shifted by 0.171875 to ensure non-negativity, enabling unsigned quantization for improved quality. See: https://github.com/nunchaku-tech/nunchaku/blob/433f0b228a61a53fb700ac676fd2e290368ac94d/src/kernels/zgemm/gemm_w4a4_launch_impl.cuh#L286
    """
    batch_size, seq_len, channels = x.shape
    x = x.view(batch_size * seq_len, channels)
    quantized_x, ascales, lora_act = fc1.quantize(x)

    batch_size_pad = ceil_divide(batch_size * seq_len, pad_size) * pad_size

    qout_act = torch.empty(batch_size_pad, fc1.out_features // 2, dtype=torch.uint8, device=x.device)
    if fc2.precision == "nvfp4":
        qout_ascales = torch.empty(fc1.out_features // 16, batch_size_pad, dtype=torch.float8_e4m3fn, device=x.device)
    else:
        qout_ascales = torch.empty(fc1.out_features // 64, batch_size_pad, dtype=x.dtype, device=x.device)
    qout_lora_act = torch.empty(batch_size_pad, fc2.proj_down.shape[1], dtype=torch.float32, device=x.device)

    svdq_gemm_w4a4_cuda(
        act=quantized_x,
        wgt=fc1.qweight,
        qout=qout_act,
        ascales=ascales,
        wscales=fc1.wscales,
        oscales=qout_ascales,
        lora_act_in=lora_act,
        lora_up=fc1.proj_up,
        lora_down=fc2.proj_down,
        lora_act_out=qout_lora_act,
        bias=fc1.bias,
        smooth_factor=fc2.smooth_factor,
        fp4=fc1.precision == "nvfp4",
        alpha=fc1.wtscale,
        wcscales=fc1.wcscales,
    )
    output = torch.empty(batch_size * seq_len, fc2.out_features, dtype=x.dtype, device=x.device)
    output = fc2.forward_quant(qout_act, qout_ascales, qout_lora_act, output=output)
    output = output.view(batch_size, seq_len, -1)
    return output


def fused_qkv_norm_rottary(
    x: torch.Tensor,
    proj: SVDQW4A4Linear,
    norm_q: RMSNorm | None = None,
    norm_k: RMSNorm | None = None,
    rotary_emb: torch.Tensor | None = None,
    output: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    attn_tokens: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused quantized QKV projection with RMSNorm and rotary embeddings.

    Performs quantized QKV projection, applies RMS normalization to Q and K, and fuses rotary embeddings in a single CUDA kernel call.

    Parameters
    ----------
    x : torch.Tensor, shape (B, S, C_in), dtype float16 or bfloat16
        Input tensor.
    proj : SVDQW4A4Linear
        Quantized QKV projection layer.
    norm_q : RMSNorm
        RMSNorm for query.
    norm_k : RMSNorm
        RMSNorm for key.
    rotary_emb : torch.Tensor
        Packed rotary embedding tensor (see :func:`~nunchaku.models.embeddings.pack_rotemb`).
    output : torch.Tensor or tuple of torch.Tensor, optional
        Output tensor(s). If None, a new tensor is allocated.
        If tuple, should be (output_q, output_k, output_v) for fused attention packing.
    attn_tokens : int, optional
        Number of attention tokens. Default is 0.

    Returns
    -------
    torch.Tensor or tuple of torch.Tensor
        Output tensor of shape (B, S, C_out), or tuple (output_q, output_k, output_v).

    Notes
    -----
    Notations:
    - B: batch size
    - S: sequence length
    - C_in: input features
    - C_out: output features
    """
    assert norm_q is None or isinstance(norm_q, RMSNorm)
    assert norm_k is None or isinstance(norm_k, RMSNorm)

    batch_size, seq_len, channels = x.shape
    x = x.view(batch_size * seq_len, channels)
    quantized_x, ascales, lora_act = proj.quantize(x)

    if output is None:
        output = torch.empty(batch_size * seq_len, proj.out_features, dtype=x.dtype, device=x.device)

    if isinstance(output, tuple):
        assert len(output) == 3
        output_q, output_k, output_v = output
        svdq_gemm_w4a4_cuda(
            act=quantized_x,
            wgt=proj.qweight,
            ascales=ascales,
            wscales=proj.wscales,
            lora_act_in=lora_act,
            lora_up=proj.proj_up,
            bias=proj.bias,
            fp4=proj.precision == "nvfp4",
            alpha=proj.wtscale,
            wcscales=proj.wcscales,
            norm_q=norm_q.weight if norm_q is not None else None,
            norm_k=norm_k.weight if norm_k is not None else None,
            rotary_emb=rotary_emb,
            out_q=output_q,
            out_k=output_k,
            out_v=output_v,
            attn_tokens=attn_tokens,
        )
        return output_q, output_k, output_v
    else:
        svdq_gemm_w4a4_cuda(
            act=quantized_x,
            wgt=proj.qweight,
            out=output,
            ascales=ascales,
            wscales=proj.wscales,
            lora_act_in=lora_act,
            lora_up=proj.proj_up,
            bias=proj.bias,
            fp4=proj.precision == "nvfp4",
            alpha=proj.wtscale,
            wcscales=proj.wcscales,
            norm_q=norm_q.weight if norm_q is not None else None,
            norm_k=norm_k.weight if norm_k is not None else None,
            rotary_emb=rotary_emb,
        )
        output = output.view(batch_size, seq_len, -1)
        return output


def fused_qkv_norm_rottary_autograd(
    x: torch.Tensor,
    proj: SVDQW4A4Linear,
    norm_q: RMSNorm | None = None,
    norm_k: RMSNorm | None = None,
    rotary_emb: torch.Tensor | None = None,
    output: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    attn_tokens: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Autograd-enabled duplicate of fused_qkv_norm_rottary. Forward保持与原实现一致；
    Backward在Python里解epilogue（逆RoPE、RMSNorm反向、packed解包），随后复用量化+GEMM计算dx。
    """
    if isinstance(output, tuple) and output is not None:
        assert len(output) == 3
        out_q, out_k, out_v = output
        yq, yk, yv = _FusedQKVNormRotaryFunction.apply(
            x, proj, norm_q, norm_k, rotary_emb, attn_tokens, True, out_q, out_k, out_v
        )
        return yq, yk, yv
    else:
        y = _FusedQKVNormRotaryFunction.apply(
            x, proj, norm_q, norm_k, rotary_emb, attn_tokens, False, None, None, None
        )
        if output is not None:
            output.copy_(y)
            return output
        return y
