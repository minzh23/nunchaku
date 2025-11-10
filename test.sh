export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=7
# pytest 'test_linear_autograd.py::test_fused_qkv_norm_rottary_vs_python[with_lora_and_smooth]' -v -s  
# pytest 'test_linear_autograd.py::test_simulate_py_vs_kernel_nvfp4[with_lora_and_smooth]' -v -s  
pytest 'test_linear_autograd.py::test_simulate_py_vs_kernel_nvfp4_backward[with_lora_and_smooth]' -v -s  