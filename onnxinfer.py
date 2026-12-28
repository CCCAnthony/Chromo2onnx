import onnx
import onnxruntime as ort
import os
import time
import numpy as np
from PIL import Image

from torchvision import transforms

test_transform = transforms.Compose([
    transforms.ToTensor(),
])


def LoadImages(image_path):
    # 打开图像并调整大小
    image = Image.open(image_path).convert('RGB')

    image_array = np.array(image).astype(np.float32)
    image_array = np.expand_dims(image_array, axis=0)  # 增加批次维度
    image_array = np.transpose(image_array, (0, 3, 1, 2))  # 重新排列通道
    #image_array = test_transform(image_array)  # 转换为张量
    return image_array

def count_parameters(model_path):
    # 加载 ONNX 模型
    model = onnx.load(model_path)

    # 初始化参数计数
    total_params = 0

    # 遍历模型的所有权重
    for initializer in model.graph.initializer:
        # 计算当前权重的参数数量
        param_count = 1
        for dim in initializer.dims:
            param_count *= dim
        total_params += param_count

    return total_params


# 加载 ONNX 模型
model_path = 'msda1.onnx'
onnx_model = onnx.load(model_path)
# providers = ['CUDAExecutionProvider']
session = ort.InferenceSession(model_path)
folder_path = 'images/'

# 遍历文件夹中的所有图片
# 记录开始时间
print(count_parameters(model_path))
start_time = time.time()
for filename in os.listdir(folder_path):
    if filename.endswith(('.jpg')):  # 支持的图像格式
        image_path = os.path.join(folder_path, filename)
        input_data = LoadImages(image_path)

        # 获取模型的输入名称
        input_name = session.get_inputs()[0].name

        # 进行预测
        predictions = session.run(None, {input_name: input_data})

        # 输出预测结果
        #print(f"Predictions for {filename}: {predictions}")

end_time = time.time()

# 计算运行时间
execution_time = end_time - start_time
print(f"Execution time: {execution_time:.6f} seconds")
