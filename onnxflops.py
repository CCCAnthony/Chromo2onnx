import onnx
import numpy as np


def get_flops(model_path):
    # 加载 ONNX 模型
    model = onnx.load(model_path)
    flops = 0

    # 遍历模型的所有节点
    for node in model.graph.node:
        if node.op_type == "Conv":
            # 获取 Conv 节点的参数
            kernel_shape = [int(dim) for dim in node.attribute[0].ints]
            input_channels = int(node.input[1])  # 假设第二个输入是权重
            output_channels = int(node.output[0])  # 假设第一个输出是结果

            # 计算每个 Conv 操作的 FLOPS
            flops += np.prod(kernel_shape) * input_channels * output_channels

        # 其他操作的 FLOPS 可以根据需要进行添加

    return flops


# 使用示例
model_path = "msda1.onnx"  # 替换为你的 ONNX 模型路径
flops = get_flops(model_path)
print(f"FLOPS: {flops}")