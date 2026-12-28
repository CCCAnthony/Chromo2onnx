import os
import pycuda.driver as cuda  # GPU CPU之间的数据传输
import pycuda.autoinit  # 负责数据初始化，内存管理，销毁等
import tensorrt as trt
from PIL import Image
import numpy as np

TRT_LOGGER = trt.Logger()


def LoadImages(path):
    image = Image.open(path)

    # # normaliztion
    matrix = np.array(image)
    matrix = matrix.astype(np.float32)

    # dim-fit
    temp = matrix.shape
    matrix = np.expand_dims(matrix, axis=0)
    matrix = np.reshape(matrix, (1, 3, temp[0], temp[1]))
    #memory = 1 * 3 * temp[0] * temp[1]

    return matrix, matrix.shape


def MSDA1egineInference(data, shape):
    with open('msda1.engine', "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        with runtime.deserialize_cuda_engine(f.read()) as engine:
            with engine.create_execution_context() as context:
                context.set_binding_shape(engine.get_binding_index("input"), shape)
                # 分配主机和设备缓冲区
                bindings = []

                # 在cpu和gpu上申请内存
                for binding in engine:
                    #
                    binding_idx = engine.get_binding_index(binding)
                    # 数据大小
                    size = trt.volume(context.get_binding_shape(binding_idx))
                    # 数据类型
                    dtype = trt.nptype(engine.get_binding_dtype(binding))
                    if engine.binding_is_input(binding):
                        # step3:分配输入数据的CPU锁页内存和GPU显存
                        input_buffer = np.ascontiguousarray(data)
                        # 分配输入数据的cuda显存
                        input_memory = cuda.mem_alloc(input_buffer.nbytes)
                        bindings.append(int(input_memory))
                    else:
                        # step3:分配输出数据的CPU锁页内存和GPU显存
                        output_buffer = cuda.pagelocked_empty(size, dtype)
                        # 分配输出数据的cuda显存
                        output_memory = cuda.mem_alloc(output_buffer.nbytes)
                        bindings.append(int(output_memory))

                # step4:创建cuda流
                stream = cuda.Stream()
                # 将输入数据转入cuda
                cuda.memcpy_htod_async(input_memory, input_buffer, stream)

                context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
                cuda.memcpy_dtoh_async(output_buffer, output_memory, stream)
                stream.synchronize()
                return np.argmax(output_buffer)


if __name__ == '__main__':
    import time

    total_time = 0.0
    path = 'images'
    results = []
    for filename in os.listdir(path):
        img = os.path.join(path, filename)
        # image, memory, shape = LoadImages(img)
        image,  shape = LoadImages(img)

        start = time.time()
        result = MSDA1egineInference(image, shape)
        #print(result)

        end = time.time()

        total_time += (end - start)

    print('It spend {} s'.format(total_time))