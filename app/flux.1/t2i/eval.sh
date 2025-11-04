# CUDA_VISIBLE_DEVICES=1 CUDA_LAUNCH_BLOCKING=1 TORCH_USE_CUDA_DSA=1 python evaluate.py -m dev -p fp4 -d MJHQ
CUDA_VISIBLE_DEVICES=1 python evaluate.py -m dev -p fp4 -d MJHQ -o results/dev/fp4_block
