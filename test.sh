export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=0
# pytest 'test_linear_autograd.py::test_fused_qkv_norm_rottary_vs_python[with_lora_and_smooth]' -v -s  
# pytest 'test_linear_autograd.py::test_simulate_py_vs_kernel_nvfp4[main_only]' -v -s  
# pytest 'test_linear_autograd.py::test_simulate_py_vs_kernel_nvfp4_backward[main_only]' -v -s  
# pytest 'test_linear_autograd.py::test_fused_qkv_norm_rottary_backward[main_only]' -v -s  
pytest 'test_linear_autograd.py::test_rope' -v -s  