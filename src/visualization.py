import netron
import torch.onnx
from msda1 import densenet

model = densenet()
x = torch.randn(1, 3, 336, 336)  # 随机生成一个输入
onnx_path = "msda1.onnx"  # 定义模型数据保存的路径

torch.onnx.export(model, x, onnx_path )  # 将 pytorch 模型以 onnx 格式导出并保存
netron.start(onnx_path)  # 输出网络结构