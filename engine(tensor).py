import os
import pycuda.driver as cuda  # GPU CPU之间的数据传输
import pycuda.autoinit  # 负责数据初始化，内存管理，销毁等
import tensorrt as trt
from PIL import Image
import numpy as np

import ctypes
import time
from torchvision import datasets, transforms

test_transform = transforms.Compose([
    # transforms.Resize((224, 224)),
    # transforms.RandomRotation((10, 180)),
    # transforms.RandomHorizontalFlip(p=0.5),
    # transforms.RandomVerticalFlip(p=0.5),
    transforms.ToTensor(),
    # Normalize a tensor image with mean and standard variance
    transforms.Normalize(0.5, 0.5)  # ((0.5,), (0.5,)),
])

TRT_LOGGER = trt.Logger()


def LoadImages(path):
    image = Image.open(path).convert()
    memory = 1 * 3 * (image.height * image.width)
    shape = (1, 3, image.height, image.width)
    matrix = test_transform(image)
    matrix = matrix.unsqueeze(0)
    matrix = matrix.element_size() * matrix.numel()

    return matrix, memory, shape


# def MSDA1egineInference(onnx_x):
#     with open('msda1.engine', "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
#         with runtime.deserialize_cuda_engine(f.read()) as engine:
#             with engine.create_execution_context() as context:
#                 context.set_binding_shape(engine.get_binding_index("input"), (1, 3, 366, 366))
#                 # 分配主机和设备缓冲区
#                 bindings = []
#
#                 # 在cpu和gpu上申请内存
#                 for binding in engine:
#                     #
#                     binding_idx = engine.get_binding_index(binding)
#                     # 数据大小
#                     size = trt.volume(context.get_binding_shape(binding_idx))
#                     # 数据类型
#                     dtype = trt.nptype(engine.get_binding_dtype(binding))
#                     if engine.binding_is_input(binding):
#                         # step3:分配输入数据的CPU锁页内存和GPU显存
#                         input_buffer = np.ascontiguousarray(onnx_x)
#                         # 分配输入数据的cuda显存
#                         input_memory = cuda.mem_alloc(input_buffer.nbytes)
#                         bindings.append(int(input_memory))
#                     else:
#                         # step3:分配输出数据的CPU锁页内存和GPU显存
#                         output_buffer = cuda.pagelocked_empty(size, dtype)
#                         # 分配输出数据的cuda显存
#                         output_memory = cuda.mem_alloc(output_buffer.nbytes)
#                         bindings.append(int(output_memory))
#
#                 # step4:创建cuda流
#                 stream = cuda.Stream()
#                 # 将输入数据转入cuda
#                 cuda.memcpy_htod_async(input_memory, input_buffer, stream)
#
#                 context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
#                 cuda.memcpy_dtoh_async(output_buffer, output_memory, stream)
#                 stream.synchronize()

def MSDA1egineInference(data, memory, shape):
    with open('msda1.engine', "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        with runtime.deserialize_cuda_engine(f.read()) as engine:
            # 创建执行上下文
            with engine.create_execution_context() as context:
                # 选择一个优化配置（profile），这里我们假设只有一个配置，其索引为0
                context.active_optimization_profile = 0

                # 获取输入和输出的绑定索引
                input_index = engine.get_binding_index("input")
                output_index = engine.get_binding_index("output")

                # 为动态输入维度设置具体的形状
                context.set_binding_shape(input_index, shape)

                # 确认所有绑定形状都已指定
                if not context.all_binding_shapes_specified:
                    raise ValueError("Not all binding shapes are specified")

                # 确定输出绑定的索引
                output_index = engine.get_binding_index("output")

                # 检查输出形状是否有效
                output_shape = context.get_binding_shape(output_index)
                if output_shape[0] < 0 or output_shape[1] < 0:
                    # 如果输出形状中有负值，则可能需要更新模型或检查输入数据
                    raise ValueError(f"Invalid output shape: {output_shape}")

                # 创建输出缓冲区
                output_buffer = np.empty(output_shape, dtype=trt.nptype(engine.get_binding_dtype(output_index)))

                # 分配GPU内存
                d_input = cuda.mem_alloc(memory)
                d_output = cuda.mem_alloc(output_buffer.nbytes)

                # 创建绑定数组
                bindings = [int(d_input), int(d_output)]

                # 将输入数据复制到GPU内存
                data_bytes = ctypes.c_int(data).value.to_bytes(ctypes.sizeof(ctypes.c_int), byteorder='little')
                cuda.memcpy_htod(d_input, data_bytes)

                # 执行推断
                context.execute_v2(bindings=bindings)

                # 将输出数据复制回CPU内存
                cuda.memcpy_dtoh(output_buffer, d_output)

                return output_buffer  # 返回输出数据


if __name__ == '__main__':
    total_time = 0.0
    path = 'images'
    results = []
    for filename in os.listdir(path):
        img = os.path.join(path, filename)
        image, memory, shape = LoadImages(img)

        start = time.time()
        output = MSDA1egineInference(image, memory, shape)  # 修改函数以返回输出
        end = time.time()

        total_time += (end - start)
        results.append(output)  # 保存推断结果以供后续处理
        # print("推断结果：", output)

    print("单次推断平均执行时间：", total_time / len(os.listdir(path)), "秒")
    print("总执行时间：", total_time, "秒")
