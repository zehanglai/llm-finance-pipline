import torch

# 验证env是否可用
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(device=0)}")
print(f"VARM: {torchi.cuda.get_device_properties(device=0).total_memory / 1024**3:.1f}GB")
print(f"Pytorch版本: {torch.__version__}")
print(f"CUDA版本: {torch.version.cuda}")