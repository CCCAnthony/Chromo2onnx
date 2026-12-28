import torch
import torch.nn as nn
from torchprofile import profile_macs
from msda1 import *

# 假设你的模型是这样的


device = torch.device('cpu')  # 判断是否有GPU
model = torch.load('weight_x.pth', map_location='cpu')  # 加载模型
input_tensor = torch.randn(1, 3, 336, 336)  # Batch size of 1

# 计算FLOPS
macs = profile_macs(model, input_tensor)
flops = macs * 2  # 每个MAC算子通常对应两个FLOPS
print(f"FLOPS: {flops}")
