import os
import sys
import numpy as np
import pytest
import torch

from nunchaku.models.linear import SVDQW4A4Linear, SVDQW4A4LinearAutograd

# Import simulation functions from simulate.py
sys.path.insert(0, os.path.dirname(__file__))
HAS_SIMULATE = True
GROUP_SIZE = 16
HEAD_DIM = 128

def _has_extension():
    try:
        from nunchaku._C import ops as _ops  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for quantized kernels")
@pytest.mark.skipif(not _has_extension(), reason="Nunchaku CUDA extension not available")
def test_placeholder_only_nvfp4_requested():
    # Keep file discovered even if param tests are deselected alone
    assert True


def _load_nvfp4_state_and_build(state: dict, mode: str, device: torch.device, dtype: torch.dtype, batch_size: int, seq_len: int):
    torch.manual_seed(0)

    meta = state.get("meta", {})
    out_features = int(meta.get("oc", 256))
    in_features = int(meta.get("ic", 128))
    rank = int(meta.get("rank", 16))

    base = SVDQW4A4Linear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        bias=True,
        precision="nvfp4",
        act_unsigned=False,
        torch_dtype=dtype,
        device=device,
    )
    auto = SVDQW4A4LinearAutograd(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        bias=True,
        precision="nvfp4",
        act_unsigned=False,
        torch_dtype=dtype,
        device=device,
        pad_size=256,
    )

    with torch.no_grad():
        # From checkpoint
        qw = state["weight"].to(torch.int8)
        base.qweight.copy_(qw.to(device))
        auto.qweight.copy_(qw.to(device))
        base.wtscale = 1.0
        auto.wtscale = 1.0

        if "scale" in state:
            scale_value = float(state["scale"].float().item())
            base.wcscales.data.fill_(scale_value)
            auto.wcscales.data.copy_(base.wcscales.data)

        ws = state["subscale"].to(torch.float8_e4m3fn)
        base.wscales.copy_(ws.to(device))
        auto.wscales.copy_(ws.to(device))

        if base.bias is not None and "bias" in state:
            base.bias.copy_(state["bias"].to(dtype).to(device))
            auto.bias.copy_(base.bias)

        if "smooth" in state and mode != "main_only":
            sm = state["smooth"].to(dtype)
            base.smooth_factor.copy_(sm.to(device))
            auto.smooth_factor.copy_(base.smooth_factor)
        else:
            smooth = torch.ones(in_features, device=device, dtype=dtype)
            base.smooth_factor.copy_(smooth)
            auto.smooth_factor.copy_(smooth)

        # LoRA staged
        if mode == "main_only" or mode == "with_smooth":
            base.proj_down.zero_(); base.proj_up.zero_()
        else:
            base.proj_down.copy_(state.get("lora_down", torch.randn_like(base.proj_down)).to(dtype).to(device))
            base.proj_up.copy_(state.get("lora_up", torch.randn_like(base.proj_up)).to(dtype).to(device))
        auto.proj_down.copy_(base.proj_down)
        auto.proj_up.copy_(base.proj_up)

        # Backward-packed buffers (load from checkpoint)
        if "weight_bw" in state:
            wbw = state["weight_bw"].to(torch.int8)  # (ic, oc//2)
            assert wbw.shape == (in_features, out_features // 2)
            auto.qweight_bw.copy_(wbw.to(device))
        if "subscale_bw" in state:
            sbw = state["subscale_bw"].to(torch.float8_e4m3fn)  # (oc//16, ic)
            assert sbw.shape == (out_features // 16, in_features)
            auto.wscales_bw.copy_(sbw.to(device))
        if mode == "main_only":
            auto.lora_down_bw.zero_(); auto.lora_up_bw.zero_()
        else:
            if "lora_down_bw" in state:
                auto.lora_down_bw.copy_(state["lora_down_bw"].to(dtype).to(device))
            else:
                auto.lora_down_bw.copy_(torch.randn(in_features, rank, device=device, dtype=dtype))
            if "lora_up_bw" in state:
                auto.lora_up_bw.copy_(state["lora_up_bw"].to(dtype).to(device))
            else:
                auto.lora_up_bw.copy_(torch.randn(out_features, rank, device=device, dtype=dtype))
        # Optional per-channel backward wcscales not present in checkpoint; leave None

    # num_groups = in_features // GROUP_SIZE
    # x = torch.zeros(batch_size, seq_len, in_features, device=device, dtype=dtype)
    # for b in range(batch_size):
    #     for s in range(seq_len):
    #         row_id = b * seq_len + s  # treat batch*seq as contiguous rows
    #         for group_idx in range(num_groups):
    #             start = group_idx * GROUP_SIZE
    #             end = start + GROUP_SIZE
    #             value = (row_id * num_groups + group_idx + 1) * 0.01
    #             x[b, s, start:end] = value
    #         if in_features % GROUP_SIZE != 0:
    #             start = num_groups * GROUP_SIZE
    #             value = (row_id * num_groups + num_groups + 1) * 0.01
    #             x[b, s, start:] = value
    x = torch.randn(batch_size, seq_len, in_features, device=device, dtype=dtype)
    # x = torch.ones(batch_size, seq_len, in_features, device=device, dtype=dtype) * 10
    return base, auto, x

from simulate_py import NunchakuLinear
from unpack import unpack_lowrank_weight, unpack_weight, unpack_scale, unpack_micro_scale

def _build_simulate_py_linear(
    state: dict,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
) -> "NunchakuLinear":
    """
    Build a NunchakuLinear model from checkpoint state for Python simulation.
    
    Parameters
    ----------
    state : dict
        Checkpoint state dictionary
    mode : str
        Mode: "main_only", "with_smooth", or "with_lora_and_smooth"
    device : torch.device
        Device to create model on
    dtype : torch.dtype
        Data type for model
    
    Returns
    -------
    NunchakuLinear
        Configured NunchakuLinear model ready for forward pass
    """
    
    meta = state.get("meta", {})
    out_features = int(meta.get("oc", 256))
    in_features = int(meta.get("ic", 128))
    rank = int(meta.get("rank", 16))
    
    # Create simulate_py model
    sim_model = NunchakuLinear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        bias=True,
        precision="nvfp4",
        torch_dtype=dtype,
        device=device,
    )
    
    # Check if data is already unpacked by checking weight shape
    # Packed weight shape: (out_features, in_features // 2)
    # Unpacked weight shape: (out_features, in_features)
    qw = state["weight"].to(torch.int8)
    is_packed = qw.shape == (out_features, in_features // 2)
    sim_model.wtscale.data.fill_(1.0)

    # Load data from checkpoint and unpack if needed
    with torch.no_grad():
        # Load and unpack weight
        sim_model.qweight.copy_(qw.to(device))
        if is_packed:
            sim_model.qweight.data = unpack_weight(sim_model.qweight.data, n=sim_model.out_features, k=sim_model.in_features, bits=4)
        
        if "scale" in state and sim_model.wcscales is not None:
            sim_model.wcscales.data.fill_(float(state["scale"].float().item()))
            sim_model.wcscales.data = unpack_scale(sim_model.wcscales.data, n=sim_model.out_features, group_size=sim_model.group_size)

        ws = state["subscale"].to(torch.float8_e4m3fn)
        sim_model.wscales.copy_(ws.to(device))
        if is_packed:
            sim_model.wscales.data = unpack_micro_scale(sim_model.wscales.data, n=sim_model.out_features, group_size=sim_model.group_size)
        
        if "bias" in state:
            bias_data = state["bias"].to(dtype).to(device)
            sim_model.bias.copy_(bias_data)
            if is_packed:
                sim_model.bias.data = unpack_scale(sim_model.bias.data, n=sim_model.out_features, group_size=sim_model.group_size).view(-1)
        
        if "smooth" in state and mode != "main_only":
            smooth_data = state["smooth"].to(dtype).to(device)
            sim_model.smooth_factor.copy_(smooth_data)
            if is_packed:
                sim_model.smooth_factor.data = unpack_scale(sim_model.smooth_factor.data, n=sim_model.in_features, group_size=sim_model.group_size).view(-1)
        else:
            sim_model.smooth_factor.fill_(1.0)
        
        # LoRA
        if mode == "main_only" or mode == "with_smooth":
            sim_model.proj_down.zero_()
            sim_model.proj_up.zero_()
        else:
            lora_down = state.get("lora_down", torch.randn_like(sim_model.proj_down)).to(dtype).to(device)
            lora_up = state.get("lora_up", torch.randn_like(sim_model.proj_up)).to(dtype).to(device)
            sim_model.proj_down.copy_(lora_down)
            sim_model.proj_up.copy_(lora_up)
            if is_packed:
                sim_model.proj_down.data = unpack_lowrank_weight(sim_model.proj_down.data, down=True)
                sim_model.proj_up.data = unpack_lowrank_weight(sim_model.proj_up.data, down=False)
        
        # Pre-compute dequantized weight
        sim_model.dequantized_weight = sim_model.dequantize_weight()
        
        # Mark as unpacked to skip unpack in forward
        sim_model.packed = False
    
    return sim_model

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for quantized kernels")
@pytest.mark.skipif(not _has_extension(), reason="Nunchaku CUDA extension not available")
@pytest.mark.parametrize("mode", ["main_only", "with_smooth", "with_lora_and_smooth"])
def test_simulate_py_vs_kernel_nvfp4(mode: str):
    """
    Test simulate_py.py implementation against kernel implementation.
    Data is loaded from checkpoint. If data is already unpacked, unpack step is skipped.
    """
    # import debugpy
    # debugpy.listen(5678)
    # print("Waiting for debugger to attach...")
    # debugpy.wait_for_client()
    # print("Debugger attached")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size, seq_len = 2, 128
    
    # Load checkpoint
    ckpt_path = os.path.join(os.path.dirname(__file__), "nunchaku_linear_w4x4y16_nvfp4.pt")
    ckpt_path = os.path.abspath(ckpt_path)
    if not os.path.exists(ckpt_path):
        alt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nunchaku_linear_w4x4y16_nvfp4.pt"))
        ckpt_path = alt if os.path.exists(alt) else ckpt_path
    state = torch.load(ckpt_path, map_location="cpu")
    
    # Create reference kernel model
    base, auto, x = _load_nvfp4_state_and_build(state, mode, device, dtype, batch_size, seq_len)

    # Create simulate_py model using helper function
    sim_model = _build_simulate_py_linear(state, mode, device, dtype)
    
    # Run forward
    with torch.no_grad():
        # Deep copy x to ensure it's not modified during forward pass
        x_ref = x.clone()
        y_ref = auto(x_ref).to(torch.float32)
    
    # Also clone x for sim_model to ensure consistency
    x_sim = x.clone()
    y_sim = sim_model(x_sim).to(torch.float32)
    
    # Compare results
    max_diff = (y_ref - y_sim).abs().max().item()
    mean_diff = (y_ref - y_sim).abs().mean().item()
    rel_error = ((y_ref - y_sim).abs() / (y_sim.abs() + 1e-6)).mean().item()
    
    print(f"\n[{mode}] simulate_py vs Kernel:")
    print(f"  max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}, rel_error={rel_error:.6f}")
    print(f"  y_sim shape: {y_sim.shape}, y_ref shape: {y_ref.shape}")
    print(f"  y_sim range: [{y_sim.min().item():.6f}, {y_sim.max().item():.6f}]")
    print(f"  y_ref range: [{y_ref.min().item():.6f}, {y_ref.max().item():.6f}]")
    
    # Assertions (adjust thresholds as needed)
    assert max_diff < 1.0, f"Max difference too large: {max_diff}"
    assert mean_diff < 0.1, f"Mean difference too large: {mean_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for quantized kernels")
@pytest.mark.skipif(not _has_extension(), reason="Nunchaku CUDA extension not available")
@pytest.mark.parametrize("mode", ["main_only", "with_smooth", "with_lora_and_smooth"])
def test_simulate_py_vs_kernel_nvfp4_backward(mode: str):
    """
    Test backward pass of simulate_py.py against kernel implementation.
    
    Analysis of automatic differentiation in simulate_py.py:
    1. ActivationQuantSTE uses Straight-Through Estimator (STE):
       - forward: quantize → dequantize (simulates quantization)
       - backward: directly passes grad_output (ignores quantization in backward)
    2. Other operations (F.linear, @, +) are standard PyTorch operations that support autograd
    3. Therefore, simulate_py.py can automatically compute gradients
    """
    # import debugpy
    # debugpy.listen(5678)
    # print("Waiting for debugger to attach...")
    # debugpy.wait_for_client()
    # print("Debugger attached")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size, seq_len = 2, 128

    # Load checkpoint
    ckpt_path = os.path.join(os.path.dirname(__file__), "nunchaku_linear_w4x4y16_nvfp4.pt")
    ckpt_path = os.path.abspath(ckpt_path)
    if not os.path.exists(ckpt_path):
        alt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nunchaku_linear_w4x4y16_nvfp4.pt"))
        ckpt_path = alt if os.path.exists(alt) else ckpt_path
    state = torch.load(ckpt_path, map_location="cpu")

    # Create reference kernel model
    base, auto, x = _load_nvfp4_state_and_build(state, mode, device, dtype, batch_size, seq_len)
    
    # Create simulate_py model using helper function
    sim_model = _build_simulate_py_linear(state, mode, device, dtype)
    
    # Prepare input with requires_grad=True for backward
    x_auto = x.clone().requires_grad_(True)
    x_sim = x.clone().requires_grad_(True)
    
    # Forward pass
    y_auto = auto(x_auto)
    y_sim = sim_model(x_sim)
    
    # Create a dummy loss (sum of output)
    loss_auto = y_auto.float().sum()
    loss_sim = y_sim.float().sum()
    
    # Backward pass
    loss_auto.backward()
    loss_sim.backward()
    
    # Compare input gradients
    assert x_auto.grad is not None, "auto input should have gradient"
    assert x_sim.grad is not None, "sim_model input should have gradient"
    
    x_grad_auto = x_auto.grad.to(torch.float32)
    x_grad_sim = x_sim.grad.to(torch.float32)
    
    x_grad_max_diff = (x_grad_auto - x_grad_sim).abs().max().item()
    x_grad_mean_diff = (x_grad_auto - x_grad_sim).abs().mean().item()
    x_grad_rel_error = ((x_grad_auto - x_grad_sim).abs() / (x_grad_auto.abs() + 1e-6)).mean().item()
    
    print(f"\n[{mode}] Backward - Input Gradients Comparison:")
    print(f"  x_grad max_diff={x_grad_max_diff:.6f}, mean_diff={x_grad_mean_diff:.6f}, rel_error={x_grad_rel_error:.6f}")
    print(f"  x_grad_auto shape: {x_grad_auto.shape}, x_grad_sim shape: {x_grad_sim.shape}")
    print(f"  x_grad_auto range: [{x_grad_auto.min().item():.6f}, {x_grad_auto.max().item():.6f}]")
    print(f"  x_grad_sim range: [{x_grad_sim.min().item():.6f}, {x_grad_sim.max().item():.6f}]")
    
    # Compare parameter gradients (if they have requires_grad=True)
    param_grad_stats = {}
    for name, param in sim_model.named_parameters():
        if param.requires_grad and param.grad is not None:
            # Find corresponding parameter in auto
            auto_param = None
            for auto_name, auto_p in auto.named_parameters():
                if auto_name == name:
                    auto_param = auto_p
                    break
            
            if auto_param is not None and auto_param.requires_grad and auto_param.grad is not None:
                grad_auto = auto_param.grad.to(torch.float32)
                grad_sim = param.grad.to(torch.float32)
                
                max_diff = (grad_auto - grad_sim).abs().max().item()
                mean_diff = (grad_auto - grad_sim).abs().mean().item()
                rel_error = ((grad_auto - grad_sim).abs() / (grad_auto.abs() + 1e-6)).mean().item()
                
                param_grad_stats[name] = {
                    "max_diff": max_diff,
                    "mean_diff": mean_diff,
                    "rel_error": rel_error,
                    "shape": grad_auto.shape,
                }
                
                print(f"\n  Parameter '{name}' gradients:")
                print(f"    max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}, rel_error={rel_error:.6f}")
                print(f"    shape: {grad_auto.shape}")
    
    # Assertions
    assert x_grad_max_diff < 1.0, f"Input gradient max difference too large: {x_grad_max_diff}"
    assert x_grad_mean_diff < 0.1, f"Input gradient mean difference too large: {x_grad_mean_diff}"
    
    # Check parameter gradients if any
    if param_grad_stats:
        for name, stats in param_grad_stats.items():
            assert stats["max_diff"] < 1.0, f"Parameter '{name}' gradient max difference too large: {stats['max_diff']}"
            assert stats["mean_diff"] < 0.1, f"Parameter '{name}' gradient mean difference too large: {stats['mean_diff']}"
    
    print(f"\n[{mode}] Backward test passed!")


def _load_norm_and_rotary_emb(device: torch.device, dtype: torch.dtype, batch_size: int, seq_len: int, out_features: int, use_rope: bool):
    """
    Load norm_q, norm_k, and rotary_emb for fused_qkv_norm_rottary test.
    
    Parameters
    ----------
    device : torch.device
        Device to create tensors on
    dtype : torch.dtype
        Data type for norm weights
    batch_size : int
        Batch size
    seq_len : int
        Sequence length
    out_features : int
        Output features of QKV projection (should be 3 * num_heads * head_dim)
    use_rope : bool
        Whether to use rotary embedding
    Returns
    -------
    norm_q : RMSNorm
        RMSNorm for query
    norm_k : RMSNorm
        RMSNorm for key
    rotary_emb : torch.Tensor
        Packed rotary embedding tensor
    """
    from torch.nn import RMSNorm
    
    # For QKV, we need to know head_dim. Assuming HEAD_DIM = 128 from fused.py
    HEAD_DIM = 128
    num_heads = out_features // (3 * HEAD_DIM)
    assert out_features % (3 * HEAD_DIM) == 0, f"out_features ({out_features}) must be divisible by 3 * HEAD_DIM ({3 * HEAD_DIM})"
    
    # Create norm_q and norm_k
    norm_q = RMSNorm(HEAD_DIM, device=device, dtype=dtype)
    norm_k = RMSNorm(HEAD_DIM, device=device, dtype=dtype)
    
    # Initialize norm weights (can be random or ones)
    with torch.no_grad():
        norm_q.weight.fill_(2.0)
        norm_k.weight.fill_(2.0)
    
    # Load rotary_emb from file (user will prepare this)
    # Expected format: packed rotary embedding tensor
    if use_rope:
        rotary_emb_path = os.path.join(os.path.dirname(__file__), "rotary_emb_img.pt")
        rotary_emb_path = os.path.abspath(rotary_emb_path)
        if os.path.exists(rotary_emb_path):
            rotary_emb = torch.load(rotary_emb_path, map_location=device)
    else:
        rotary_emb_path = os.path.join(os.path.dirname(__file__), "rotary_emb_identity_img.pt")
        rotary_emb_path = os.path.abspath(rotary_emb_path)
        if os.path.exists(rotary_emb_path):
            rotary_emb = torch.load(rotary_emb_path, map_location=device)
    
    return norm_q, norm_k, rotary_emb


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for quantized kernels")
@pytest.mark.skipif(not _has_extension(), reason="Nunchaku CUDA extension not available")
@pytest.mark.parametrize("mode", ["main_only", "with_smooth", "with_lora_and_smooth"])
def test_fused_qkv_norm_rottary_vs_python(mode: str):
    """
    Test fused_qkv_norm_rottary kernel implementation against Python simulation.
    
    This test compares the kernel implementation with a Python simulation to ensure correctness.
    Components (proj, norm_q, norm_k, rotary_emb) are shared between kernel and Python simulation.
    """
    from simulate_py import process_qkv_with_rope
    from nunchaku.ops.fused import fused_qkv_norm_rottary_autograd
    
    # import debugpy
    # debugpy.listen(5678)
    # print("Waiting for debugger to attach...")
    # debugpy.wait_for_client()
    # print("Debugger attached")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size, seq_len = 2, 256
    use_rope = True

    # Load checkpoint to get state for building Python simulation model
    ckpt_path = os.path.join(os.path.dirname(__file__), "nunchaku_linear_w4x4y16_nvfp4_qkv.pt")
    ckpt_path = os.path.abspath(ckpt_path)
    if not os.path.exists(ckpt_path):
        alt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nunchaku_linear_w4x4y16_nvfp4_qkv.pt"))
        ckpt_path = alt if os.path.exists(alt) else ckpt_path
    state = torch.load(ckpt_path, map_location="cpu")
    
    # Load proj and x using existing function
    base, proj_auto, x = _load_nvfp4_state_and_build(state, mode, device, dtype, batch_size, seq_len)
    
    # Load norm_q, norm_k, and rotary_emb separately
    norm_q, norm_k, rotary_emb = _load_norm_and_rotary_emb(
        device, dtype, batch_size, seq_len, proj_auto.out_features, use_rope=use_rope
    )
    
    # For Python simulation, create NunchakuLinear using helper function
    proj = _build_simulate_py_linear(state, mode, device, dtype)
    
    # Run kernel version (autograd)
    x_kernel = x.clone()
    with torch.no_grad():
        y_kernel = fused_qkv_norm_rottary_autograd(
            x_kernel,
            proj_auto,
            norm_q=norm_q,
            norm_k=norm_k,
            rotary_emb=rotary_emb,
        )
    
    # Run Python simulation
    x_python = x.clone()
    img_ids = torch.zeros(seq_len, 3, dtype=torch.long)
    for i in range(16):  # rows (0 to 15)
        for j in range(16):  # cols (0 to 15)
            idx = i * 16 + j
            img_ids[idx, 0] = 0  # First column always 0
            img_ids[idx, 1] = i  # Row coordinate
            img_ids[idx, 2] = j  # Column coordinate

    qkv_python = process_qkv_with_rope(
        to_qkv=proj,
        hidden_states=x_python,
        norm_q=norm_q,
        norm_k=norm_k,
        heads=proj_auto.out_features // (3 * HEAD_DIM),
        position_ids=img_ids,
        axes_dim=[16, 56, 56],
        theta=10000.0,
        use_rope=use_rope,
        head_dim=HEAD_DIM,
    )
    
    # Compare results
    y_kernel_f32 = y_kernel.to(torch.float32)
    y_python_f32 = qkv_python.to(torch.float32)
    
    max_diff = (y_kernel_f32 - y_python_f32).abs().max().item()
    mean_diff = (y_kernel_f32 - y_python_f32).abs().mean().item()
    rel_error = ((y_kernel_f32 - y_python_f32).abs() / (y_kernel_f32.abs() + 1e-6)).mean().item()
    
    print(f"\n[{mode}] fused_qkv_norm_rottary - Kernel vs Python:")
    print(f"  max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}, rel_error={rel_error:.6f}")
    print(f"  y_kernel shape: {y_kernel_f32.shape}, y_python shape: {y_python_f32.shape}")
    print(f"  y_kernel range: [{y_kernel_f32.min().item():.6f}, {y_kernel_f32.max().item():.6f}]")
    print(f"  y_python range: [{y_python_f32.min().item():.6f}, {y_python_f32.max().item():.6f}]")
    
    # Assertions
    assert max_diff < 1.0, f"Max difference too large: {max_diff}"
    assert mean_diff < 0.1, f"Mean difference too large: {mean_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for quantized kernels")
@pytest.mark.skipif(not _has_extension(), reason="Nunchaku CUDA extension not available")
@pytest.mark.parametrize("mode", ["main_only", "with_smooth", "with_lora_and_smooth"])
def test_fused_qkv_norm_rottary_backward(mode: str):
    """
    Test backward pass of fused_qkv_norm_rottary kernel implementation against Python simulation.
    
    This test compares the backward gradients of the kernel implementation with a Python simulation.
    Components (proj, norm_q, norm_k, rotary_emb) are shared between kernel and Python simulation.
    """
    from simulate_py import process_qkv_with_rope
    from nunchaku.ops.fused import fused_qkv_norm_rottary_autograd
    
    # import debugpy
    # debugpy.listen(5678)
    # print("Waiting for debugger to attach...")
    # debugpy.wait_for_client()
    # print("Debugger attached")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size, seq_len = 2, 256
    use_rope = False
    
    # Load checkpoint to get state for building Python simulation model
    ckpt_path = os.path.join(os.path.dirname(__file__), "nunchaku_linear_w4x4y16_nvfp4_qkv.pt")
    ckpt_path = os.path.abspath(ckpt_path)
    if not os.path.exists(ckpt_path):
        alt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nunchaku_linear_w4x4y16_nvfp4_qkv.pt"))
        ckpt_path = alt if os.path.exists(alt) else ckpt_path
    state = torch.load(ckpt_path, map_location="cpu")
    
    # Load proj and x using existing function
    base, proj_auto, x = _load_nvfp4_state_and_build(state, mode, device, dtype, batch_size, seq_len)
    
    # Load norm_q, norm_k, and rotary_emb separately
    norm_q, norm_k, rotary_emb = _load_norm_and_rotary_emb(
        device, dtype, batch_size, seq_len, proj_auto.out_features, use_rope=use_rope
    )
    
    # For Python simulation, create NunchakuLinear using helper function
    proj = _build_simulate_py_linear(state, mode, device, dtype)
    
    # Prepare input with requires_grad=True for backward
    x_kernel = x.clone().requires_grad_(True)
    x_python = x.clone().requires_grad_(True)
    
    # Prepare position_ids for Python simulation
    img_ids = torch.zeros(seq_len, 3, dtype=torch.long)
    for i in range(16):  # rows (0 to 15)
        for j in range(16):  # cols (0 to 15)
            idx = i * 16 + j
            img_ids[idx, 0] = 0  # First column always 0
            img_ids[idx, 1] = i  # Row coordinate
            img_ids[idx, 2] = j  # Column coordinate
    
    # Forward pass
    # Use tuple output format for both kernel and python versions for consistency
    batch_size, seq_len, _ = x_kernel.shape 
    num_heads = proj_auto.out_features // (3 * HEAD_DIM)

    y_kernel = fused_qkv_norm_rottary_autograd(
        x_kernel,
        proj_auto,
        norm_q=norm_q,
        norm_k=norm_k,
        rotary_emb=rotary_emb,
    )
    
    qkv_python = process_qkv_with_rope(
        to_qkv=proj,
        hidden_states=x_python,
        norm_q=norm_q,
        norm_k=norm_k,
        heads=num_heads,
        position_ids=img_ids,
        axes_dim=[16, 56, 56],
        theta=10000.0,
        use_rope=use_rope,
        head_dim=HEAD_DIM,
    )
    
    # Create a dummy loss (sum of all outputs)
    # Both y_kernel and qkv_python are tuples of (q, k, v)
    loss_kernel = sum(t.float().sum() for t in y_kernel)
    loss_python = sum(t.float().sum() for t in qkv_python)
    
    # Backward pass
    loss_kernel.backward()
    loss_python.backward()
    
    # Compare input gradients
    assert x_kernel.grad is not None, "kernel input should have gradient"
    assert x_python.grad is not None, "python input should have gradient"
    
    x_grad_kernel = x_kernel.grad.to(torch.float32)
    x_grad_python = x_python.grad.to(torch.float32)
    
    x_grad_max_diff = (x_grad_kernel - x_grad_python).abs().max().item()
    x_grad_mean_diff = (x_grad_kernel - x_grad_python).abs().mean().item()
    x_grad_rel_error = ((x_grad_kernel - x_grad_python).abs() / (x_grad_kernel.abs() + 1e-6)).mean().item()
    
    print(f"\n[{mode}] fused_qkv_norm_rottary Backward - Input Gradients Comparison:")
    print(f"  x_grad max_diff={x_grad_max_diff:.6f}, mean_diff={x_grad_mean_diff:.6f}, rel_error={x_grad_rel_error:.6f}")
    print(f"  x_grad_kernel shape: {x_grad_kernel.shape}, x_grad_python shape: {x_grad_python.shape}")
    print(f"  x_grad_kernel range: [{x_grad_kernel.min().item():.6f}, {x_grad_kernel.max().item():.6f}]")
    print(f"  x_grad_python range: [{x_grad_python.min().item():.6f}, {x_grad_python.max().item():.6f}]")
    
    # Assertions
    assert x_grad_max_diff < 1.0, f"Input gradient max difference too large: {x_grad_max_diff}"
    assert x_grad_mean_diff < 0.1, f"Input gradient mean difference too large: {x_grad_mean_diff}"
    
    print(f"\n[{mode}] fused_qkv_norm_rottary Backward test passed!")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for quantized kernels")
@pytest.mark.skipif(not _has_extension(), reason="Nunchaku CUDA extension not available")
def test_rope():
    """
    Test RoPE (Rotary Position Embedding) backward pass: compare Python autograd with kernel implementation.
    
    This test isolates the RoPE backward computation to debug numerical differences.
    It generates query and key tensors, applies RoPE, and compares gradients from:
    1. Python autograd (using apply_rotary_emb from simulate_py)
    2. Kernel implementation (inv_rope from fused.py)
    """
    from simulate_py import python_rope
    from nunchaku.models.embeddings import unpack_rotemb
    
    import debugpy
    debugpy.listen(5678)
    print("Waiting for debugger to attach...")
    debugpy.wait_for_client()
    print("Debugger attached")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size, seq_len = 2, 256
    num_heads = 1
    head_dim = HEAD_DIM  # 128
    
    # Generate input tensors: query and key
    # Shape: [batch_size, num_heads, seq_len, head_dim]
    torch.manual_seed(42)
    q_python = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    k_python = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    
    q_kernel = q_python.clone().detach().requires_grad_(True)
    k_kernel = k_python.clone().detach().requires_grad_(True)
    
    # Generate position_ids for 2D image (same as in fused test)
    img_ids = torch.zeros(seq_len, 3, dtype=torch.long)
    for i in range(16):  # rows (0 to 15)
        for j in range(16):  # cols (0 to 15)
            idx = i * 16 + j
            img_ids[idx, 0] = 0  # First column always 0
            img_ids[idx, 1] = i  # Row coordinate
            img_ids[idx, 2] = j  # Column coordinate
    
    # Generate rotary embedding using the same components as the kernel implementation
    position_ids = img_ids
    axes_dim = [16, 56, 56]
    theta = 10000.0
    q_rope_python, k_rope_python, _ = python_rope(q_python, k_python, None, position_ids, axes_dim, theta, head_dim, seq_len)

    # Forward pass for kernel version (matches fused.py logic using cos/sin from packed rotary embedding)
    def apply_rope_kernel(x, cos_small, sin_small):
        """Kernel-style RoPE forward mirroring fused.py implementation."""
        B, H, S, D = x.shape
        x_flat = x.view(B * S, H, D)
        cos = cos_small.view(B * S, D // 2).unsqueeze(1).float()
        sin = sin_small.view(B * S, D // 2).unsqueeze(1).float()
        x_even = x_flat.float()[..., 0::2]
        x_odd = x_flat.float()[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        out_flat = torch.empty_like(x_flat, dtype=torch.float32)
        out_flat[..., 0::2] = out_even
        out_flat[..., 1::2] = out_odd
        return out_flat.view(B, H, S, D).to(x.dtype)

    N = batch_size * seq_len
    rotary_emb_path = os.path.join(os.path.dirname(__file__), "rotary_emb_identity_img.pt")
    rotary_emb_path = os.path.abspath(rotary_emb_path)
    rotary_emb = torch.load(rotary_emb_path, map_location=device)
    rotemb_unpacked = unpack_rotemb(rotary_emb)
    cos = rotemb_unpacked[..., 1]
    sin = rotemb_unpacked[..., 0]
    cos = cos.view(N, HEAD_DIM // 2).unsqueeze(1)
    sin = sin.view(N, HEAD_DIM // 2).unsqueeze(1)
    
    q_rope_kernel = apply_rope_kernel(q_kernel, cos, sin)
    k_rope_kernel = apply_rope_kernel(k_kernel, cos, sin)

    # Create dummy loss (sum of all outputs)
    loss_python = (q_rope_python.sum() + k_rope_python.sum())
    
    # Backward pass with Python autograd
    loss_python.backward()

    # Backward pass with kernel implementation (inverse RoPE as in fused.py)
    def inv_rope_kernel(grad, cos, sin):
        """Kernel-style inverse RoPE mirroring fused.py implementation."""
        B, H, S, D = grad.shape
        grad_flat = grad.view(B * S, H, D)
        cos = cos.view(B * S, D // 2).unsqueeze(1).float()
        sin = sin.view(B * S, D // 2).unsqueeze(1).float()
        g_even = grad_flat.float()[..., 0::2]
        g_odd = grad_flat.float()[..., 1::2]
        rx = g_even * cos + g_odd * sin
        ry = -g_even * sin + g_odd * cos
        out_flat = torch.empty_like(grad_flat, dtype=torch.float32)
        out_flat[..., 0::2] = rx
        out_flat[..., 1::2] = ry
        return out_flat.view(B, H, S, D).to(grad.dtype)

    # Gradient from loss (sum -> all ones)
    grad_q_kernel = torch.ones_like(q_rope_kernel)
    grad_k_kernel = torch.ones_like(k_rope_kernel)

    dq_kernel = inv_rope_kernel(grad_q_kernel, cos, sin)
    dk_kernel = inv_rope_kernel(grad_k_kernel, cos, sin)
    
    # Compare gradients
    assert q_python.grad is not None, "Python query should have gradient"
    assert k_python.grad is not None, "Python key should have gradient"
    
    q_grad_python = q_python.grad.to(torch.float32)
    k_grad_python = k_python.grad.to(torch.float32)
    q_grad_kernel = dq_kernel.to(torch.float32)
    k_grad_kernel = dk_kernel.to(torch.float32)
    
    # Compare query gradients
    q_grad_max_diff = (q_grad_kernel - q_grad_python).abs().max().item()
    q_grad_mean_diff = (q_grad_kernel - q_grad_python).abs().mean().item()
    q_grad_rel_error = ((q_grad_kernel - q_grad_python).abs() / (q_grad_python.abs() + 1e-6)).mean().item()
    
    # Compare key gradients
    k_grad_max_diff = (k_grad_kernel - k_grad_python).abs().max().item()
    k_grad_mean_diff = (k_grad_kernel - k_grad_python).abs().mean().item()
    k_grad_rel_error = ((k_grad_kernel - k_grad_python).abs() / (k_grad_python.abs() + 1e-6)).mean().item()
    
    print(f"\nRoPE Backward - Query Gradients Comparison:")
    print(f"  q_grad max_diff={q_grad_max_diff:.6f}, mean_diff={q_grad_mean_diff:.6f}, rel_error={q_grad_rel_error:.6f}")
    print(f"  q_grad_kernel shape: {q_grad_kernel.shape}, q_grad_python shape: {q_grad_python.shape}")
    print(f"  q_grad_kernel range: [{q_grad_kernel.min().item():.6f}, {q_grad_kernel.max().item():.6f}]")
    print(f"  q_grad_python range: [{q_grad_python.min().item():.6f}, {q_grad_python.max().item():.6f}]")
    
    print(f"\nRoPE Backward - Key Gradients Comparison:")
    print(f"  k_grad max_diff={k_grad_max_diff:.6f}, mean_diff={k_grad_mean_diff:.6f}, rel_error={k_grad_rel_error:.6f}")
    print(f"  k_grad_kernel shape: {k_grad_kernel.shape}, k_grad_python shape: {k_grad_python.shape}")
    print(f"  k_grad_kernel range: [{k_grad_kernel.min().item():.6f}, {k_grad_kernel.max().item():.6f}]")
    print(f"  k_grad_python range: [{k_grad_python.min().item():.6f}, {k_grad_python.max().item():.6f}]")
    
    # Also compare forward outputs
    q_rope_python_f32 = q_rope_python.to(torch.float32)
    q_rope_kernel_f32 = q_rope_kernel.to(torch.float32)
    k_rope_python_f32 = k_rope_python.to(torch.float32)
    k_rope_kernel_f32 = k_rope_kernel.to(torch.float32)
    
    q_fwd_max_diff = (q_rope_kernel_f32 - q_rope_python_f32).abs().max().item()
    k_fwd_max_diff = (k_rope_kernel_f32 - k_rope_python_f32).abs().max().item()
    
    print(f"\nRoPE Forward - Output Comparison:")
    print(f"  q_rope max_diff={q_fwd_max_diff:.6f}")
    print(f"  k_rope max_diff={k_fwd_max_diff:.6f}")
    
    # Assertions
    # Forward should match closely
    assert q_fwd_max_diff < 0.01, f"Query forward output max difference too large: {q_fwd_max_diff}"
    assert k_fwd_max_diff < 0.01, f"Key forward output max difference too large: {k_fwd_max_diff}"
    
    # Backward gradients should match
    assert q_grad_max_diff < 0.1, f"Query gradient max difference too large: {q_grad_max_diff}"
    assert q_grad_mean_diff < 0.05, f"Query gradient mean difference too large: {q_grad_mean_diff}"
    assert k_grad_max_diff < 0.1, f"Key gradient max difference too large: {k_grad_max_diff}"
    assert k_grad_mean_diff < 0.05, f"Key gradient mean difference too large: {k_grad_mean_diff}"
    
    print(f"\nRoPE Backward test passed!")
