from safetensors.torch import load_file, save_file

# 加载两个 safetensors 文件
a = load_file("/home/zihanm/nunchaku_dev_block_test/transformer_blocks.safetensors")
b = load_file("/home/zihanm/nunchaku_dev_block_test/unquantized_layers.safetensors")

# 合并权重（Python dict 级别）
merged = {**a, **b}

# 保存成新文件
save_file(merged, "/home/zihanm/nunchaku_dev_block_test/merged.safetensors")
