#!/usr/bin/env python3
"""Python-side NVFP4 linear layer simulation for validation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch


CODEBOOK_FP4 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
GROUP_SIZE = 16

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate NVFP4 linear quantization + matmul in Python")
    parser.add_argument("--oc", type=int, default=256, help="Output channels of Linear weight")
    parser.add_argument("--ic", type=int, default=1024, help="Input channels of Linear weight; must be divisible by 16")
    parser.add_argument("--rank", type=int, default=16, help="Optional LoRA rank (only affects random generation)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size for activation simulation")
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=["fp16", "bf16"], help="Base dtype for generated tensors"
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device to run simulation on (e.g. cpu or cuda:0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--verbose", action="store_true", help="Print extra diagnostics (scales, quantization stats, etc.)"
    )
    return parser.parse_args()


def rand_like(shape: tuple[int, ...], *, generator: torch.Generator, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.randn(shape, generator=generator, dtype=dtype, device=device)


def generate_random_tensors(
    oc: int,
    ic: int,
    rank: int,
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None]:
    assert ic % GROUP_SIZE == 0, "ic must be divisible by 16"
    assert oc % GROUP_SIZE == 0, "oc must be divisible by 16"

    weight = rand_like((oc, ic), generator=generator, dtype=dtype, device=device) * 0.5
    scale = torch.rand(1, generator=generator, dtype=dtype, device=device) * 1.5 + 0.5

    blocks_n = oc // GROUP_SIZE
    groups_k = ic // GROUP_SIZE
    subscale_blocks = torch.rand(
        (blocks_n, 1, groups_k, 1), generator=generator, dtype=dtype, device=device
    ) * 1.5 + 0.5
    subscale_forward = subscale_blocks.repeat_interleave(GROUP_SIZE, dim=0)

    bias = rand_like((oc,), generator=generator, dtype=dtype, device=device) * 0.1
    smooth = torch.rand(ic, generator=generator, dtype=dtype, device=device) * 0.2 + 0.9

    if rank > 0:
        lora_down = rand_like((rank, ic), generator=generator, dtype=dtype, device=device) * 0.02
        lora_up = rand_like((oc, rank), generator=generator, dtype=dtype, device=device) * 0.02
        lora = (lora_down, lora_up)
    else:
        lora = None

    return {
        "weight": weight,
        "scale": scale,
        "subscale_blocks": subscale_blocks,
        "subscale_forward": subscale_forward,
        "bias": bias,
        "smooth": smooth,
        "lora": lora,
    }


def fp4_quantize(values: torch.Tensor) -> torch.Tensor:
    codebook = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=values.dtype,
        device=values.device,
    )
    return (values.unsqueeze(-1) - codebook.unsqueeze(0)).abs().argmin(dim=-1)


def quantize_weight_nvfp4(
    weight: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    subscale_forward: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    oc, ic = weight.shape
    num_groups = ic // GROUP_SIZE

    scale_value = per_tensor_scale.view(-1)[0]
    scale_f32 = scale_value.to(torch.float32)
    weight_f32 = weight.to(torch.float32)
    subscale_f32 = subscale_forward.to(torch.float32).view(oc, num_groups, 1)

    weight_grouped = weight_f32.view(oc, num_groups, GROUP_SIZE) / scale_f32
    weight_grouped = weight_grouped / subscale_f32

    codes = fp4_quantize(weight_grouped)
    subscale_fp8 = subscale_f32.squeeze(-1).to(torch.float8_e4m3fn)
    return codes.to(torch.int16), scale_value.detach().clone(), subscale_fp8.detach().clone()


def quantize_activation_fp4(x: torch.Tensor, smooth: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim == 2, "activations must be [batch, features]"
    batch, features = x.shape
    assert features % GROUP_SIZE == 0, "features must be divisible by 16"

    # Apply smooth factor: bf16 -> float32 -> divide -> bf16
    if smooth is not None:
        x_smooth = (x.to(torch.float32) / smooth.to(torch.float32)).to(x.dtype)
    else:
        x_smooth = x

    num_groups = features // GROUP_SIZE
    x_f32 = x_smooth.to(torch.float32).view(batch, num_groups, GROUP_SIZE)
    maxvalue = x_f32.abs().amax(dim=-1, keepdim=True)
    maxvalue = torch.where(maxvalue == 0, torch.ones_like(maxvalue), maxvalue)
    
    # Scale calculation: scale = min(maxvalue / QVALUE_MAX, MSCALE_MAX)
    # QVALUE_MAX = 6.0 for FP4, MSCALE_MAX = 448.0 (matching kernel implementation)
    QVALUE_MAX = 6.0
    MSCALE_MAX = 448.0
    scales = torch.minimum(maxvalue / QVALUE_MAX, torch.full_like(maxvalue, MSCALE_MAX))

    normalized = x_f32 / scales
    codes = fp4_quantize(normalized)

    scale_fp8 = scales.squeeze(-1).to(torch.float8_e4m3fn)
    return codes.to(torch.int16), scale_fp8


def decode_weight_nvfp4(
    weight_codes: torch.Tensor,
    weight_subscale_fp8: torch.Tensor,
) -> torch.Tensor:
    oc, num_groups, _ = weight_codes.shape
    # Convert to long (int64) for indexing
    weight_values = CODEBOOK_FP4.to(weight_codes.device)[weight_codes.to(torch.int64)]
    subscale = weight_subscale_fp8.to(torch.float32).unsqueeze(-1)
    decoded = weight_values.to(torch.float32) * subscale
    return decoded.view(oc, num_groups * GROUP_SIZE)


def decode_activation_fp4(act_codes: torch.Tensor, act_scale_fp8: torch.Tensor) -> torch.Tensor:
    # Convert to long (int64) for indexing
    codes = CODEBOOK_FP4.to(act_codes.device)[act_codes.to(torch.int64)]
    scales = act_scale_fp8.to(torch.float32).unsqueeze(-1)
    decoded = codes.to(torch.float32) * scales
    batch, num_groups, _ = act_codes.shape
    return decoded.view(batch, num_groups * GROUP_SIZE)


def simulate_lowbit_matmul(
    weight_codes: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_subscale_fp8: torch.Tensor,
    act_codes: torch.Tensor,
    act_scale_fp8: torch.Tensor,
    activations_original: torch.Tensor | None = None,
    lora: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    # Main path: quantized weight @ quantized activation
    weight_full = decode_weight_nvfp4(weight_codes, weight_subscale_fp8)
    act_full = decode_activation_fp4(act_codes, act_scale_fp8)
    # bf16 @ bf16, accumulate to float32
    matmul = torch.matmul(act_full.to(torch.bfloat16), weight_full.T.to(torch.bfloat16)).to(torch.float32)
    result = matmul.to(torch.bfloat16) * weight_scale.to(torch.bfloat16)
    result = result.to(torch.bfloat16)

    # LoRA path: activations_original (bf16) @ lora_down (bf16) -> float32 -> bf16 -> @ lora_up (bf16)
    if lora is not None and activations_original is not None:
        lora_down, lora_up = lora
        # activation (bf16) @ lora_down.T (bf16) -> float32
        # activations: (batch, ic), lora_down: (rank, ic) -> (batch, rank)
        lora_intermediate = torch.matmul(activations_original.to(torch.bfloat16), lora_down.to(torch.bfloat16).T).to(torch.float32)
        # float32 -> bf16 -> @ lora_up.T (bf16)
        # lora_intermediate: (batch, rank), lora_up: (oc, rank) -> (batch, oc)
        lora_output = torch.matmul(lora_intermediate.to(torch.bfloat16), lora_up.to(torch.bfloat16).T)
        # Accumulate to float32, then back to bf16
        result = (result.to(torch.float32) + lora_output.to(torch.float32)).to(torch.bfloat16)

    return result


def main() -> None:
    args = parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    device = torch.device(args.device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    tensors = generate_random_tensors(
        args.oc,
        args.ic,
        args.rank,
        generator=generator,
        dtype=dtype,
        device=device,
    )

    weight_codes, per_tensor_scale, subscale = quantize_weight_nvfp4(
        tensors["weight"], tensors["scale"], tensors["subscale_forward"]
    )

    activations = rand_like((args.batch, args.ic), generator=generator, dtype=dtype, device=device)
    act_codes, act_scale_fp8 = quantize_activation_fp4(activations, smooth=tensors["smooth"])

    weight_codes = weight_codes.view(args.oc, -1, GROUP_SIZE)
    act_codes = act_codes.view(args.batch, -1, GROUP_SIZE)
    subscale = subscale.view(args.oc, -1)

    simulated = simulate_lowbit_matmul(
        weight_codes,
        per_tensor_scale,
        subscale,
        act_codes,
        act_scale_fp8,
        activations_original=activations,
        lora=tensors["lora"],
    )

    print("=== NVFP4 Linear Simulation ===")
    print(f"oc={args.oc}, ic={args.ic}, batch={args.batch}, dtype={args.dtype}, device={device}")
    print(f"weight scale (per-tensor): {per_tensor_scale.item():.6f}")
    print(f"simulated output dtype: {simulated.dtype}")
    if tensors["lora"] is not None:
        print(f"LoRA enabled: rank={args.rank}")

    if args.verbose:
        act_scale_fp32 = act_scale_fp8.to(torch.float32)
        print("--- diagnostics ---")
        print(f"activation scales (fp8->fp32) stats: min={act_scale_fp32.min().item():.6f}, max={act_scale_fp32.max().item():.6f}")
        subscale_fp32 = subscale.to(torch.float32)
        print(
            "weight subscale stats (fp8->fp32): min="
            f"{subscale_fp32.min().item():.6f}, max={subscale_fp32.max().item():.6f}, mean={subscale_fp32.mean().item():.6f}"
        )
        smooth_fp32 = tensors["smooth"].to(torch.float32)
        print(
            f"smooth factor stats: min={smooth_fp32.min().item():.6f}, max={smooth_fp32.max().item():.6f}, mean={smooth_fp32.mean().item():.6f}"
        )
        unique_codes_w = torch.unique(weight_codes)
        unique_codes_x = torch.unique(act_codes)
        print(f"weight code histogram (unique indices): {unique_codes_w.tolist()}")
        print(f"activation code histogram (unique indices): {unique_codes_x.tolist()}")
        if tensors["lora"] is not None:
            lora_down, lora_up = tensors["lora"]
            print(f"LoRA down shape: {lora_down.shape}, LoRA up shape: {lora_up.shape}")


if __name__ == "__main__":
    main()