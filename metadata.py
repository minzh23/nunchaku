from safetensors.torch import load_file, save_file

# === 1️⃣ 读取原始权重 ===
data = load_file("/home/zihanm/nunchaku_dev_block_test/merged.safetensors")

# === 2️⃣ 定义 metadata ===
metadata = {
    "config": '''{
  "_class_name": "FluxTransformer2DModel",
  "_diffusers_version": "0.30.0.dev0",
  "_name_or_path": "../checkpoints/flux-dev/transformer",
  "attention_head_dim": 128,
  "guidance_embeds": true,
  "in_channels": 64,
  "joint_attention_dim": 4096,
  "num_attention_heads": 24,
  "num_layers": 19,
  "num_single_layers": 38,
  "patch_size": 1,
  "pooled_projection_dim": 768
}''',

    "comfy_config": '''{
  "model_class": "Flux",
  "model_config": {
    "axes_dim": [16, 56, 56],
    "context_in_dim": 4096,
    "depth": 19,
    "depth_single_blocks": 38,
    "disable_unet_model_creation": true,
    "guidance_embed": true,
    "hidden_size": 3072,
    "image_model": "flux",
    "in_channels": 16,
    "mlp_ratio": 4.0,
    "num_heads": 24,
    "out_channels": 16,
    "patch_size": 2,
    "qkv_bias": true,
    "theta": 10000,
    "vec_in_dim": 768
  }
}''',

    "quantization_config": '''{
  "method": "svdquant",
  "weight": {
    "dtype": "fp4_e2m1_all",
    "scale_dtype": [null, "fp8_e4m3_nan"],
    "group_size": 16
  },
  "activation": {
    "dtype": "fp4_e2m1_all",
    "scale_dtype": "fp8_e4m3_nan",
    "group_size": 16
  }
}''',

    "model_class": "NunchakuFluxTransformer2dModel",
}

# === 3️⃣ 保存为新文件 ===
save_file(data, "/home/zihanm/nunchaku_dev_block_test/merged_with_metadata.safetensors", metadata=metadata)

print("✅ 已成功添加 metadata 并保存到 merged_with_metadata.safetensors")
