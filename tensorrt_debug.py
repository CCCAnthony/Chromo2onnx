import numpy as np
import os
import pycuda.driver as cuda #GPU CPU之间的数据传输
import pycuda.autoinit  #负责数据初始化，内存管理，销毁等
import tensorrt as trt
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
import torch.nn.functional as F

'''
step1:创建logger：日志记录器
'''
TRT_LOGGER = trt.Logger()


import cv2
# Filenames of TensorRT plan file and input/output images.
# For torchvision models, input images are loaded in to a range of [0, 1] and
# normalized using mean = [0.485, 0.456, 0.406] and stddev = [0.229, 0.224, 0.225].

'''
输入数据-前处理
'''
def preprocess(image):
    # Mean normalization
    mean = np.array([0.485, 0.456, 0.406]).astype('float32')
    stddev = np.array([0.229, 0.224, 0.225]).astype('float32')
    data = (np.asarray(image).astype('float32') / float(255.0) - mean) / stddev

    # Switch from HWC to to CHW order
    return np.moveaxis(data, 2, 0)


'''
模型输出数据-后处理
'''
def postprocess(data):
    num_classes = 21
    # create a color palette, selecting a color for each class
    palette = np.array([2 ** 25 - 1, 2 ** 15 - 1, 2 ** 21 - 1])
    colors = np.array([palette*i%255 for i in range(num_classes)]).astype("uint8")
    # plot the segmentation predictions for 21 classes in different colors
    img = Image.fromarray(data.astype('uint8'), mode='P')
    img.putpalette(colors)
    return img


'''
#step2:创建runtime并反序列化生成engine
'''
def load_engine(engine_file_path):
    assert os.path.exists(engine_file_path)
    print("Reading engine from file {}".format(engine_file_path))
    with open(engine_file_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())



'''
显示图像
'''
def pred2show(mask,iii):
    # 1.读取对应表,确定对应关系
    path_color2class_table = r".\color2class_table.csv"
    dataframe = pd.read_csv(path_color2class_table)
    list_rgb = []
    list_class_id = []
    for i in range(len(dataframe)):
        rgb = list(dataframe.iloc[i][2:])
        class_id = int(dataframe.iloc[i][0])
        list_rgb.append(rgb)
        list_class_id.append(class_id)
    for i in range(len(list_rgb)):
        list_rgb[i] = i*255
    dict_color2class = dict(zip(list_class_id, list_rgb))

    # 2.创建空数组
    crop_size = (640, 640)  # (512,512)
    pred = np.empty([crop_size[0], crop_size[1]], dtype=int)
    # print(frame.shape)  # shape内包含三个元素：按顺序为高、宽、通道数
    height = mask.shape[0]
    weight = mask.shape[1]

    # 3.遍历mask,根据对应关系填充rgb
    for row in range(height):  # 遍历高
        for col in range(weight):  # 遍历宽
            pred[row,col] = np.array(dict_color2class[mask[row,col]])
    cv2.imwrite(output_file,pred)
    img_show = cv2.imread("test"+str(iii)+".png")
    cv2.imshow("test",img_show)
    cv2.waitKey(0)

'''
推理
'''
def infer(engine, input_file, output_file):
    # 打印输入图像路径
    print("Reading input image from file {}".format(input_file))
    # 打开图像
    with Image.open(input_file) as img:
        img =img.resize((640, 640), Image.ANTIALIAS)
        input_image = preprocess(img)
        image_width = img.width
        image_height = img.height
    # step5:创建上下文context并进行推理
    with engine.create_execution_context() as context:
        # Set input shape based on image dimensions for inference
        # 设置推理的输入shape
        context.set_binding_shape(engine.get_binding_index("input"), (1, 3, image_height, image_width))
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
                input_buffer = np.ascontiguousarray(input_image)
                # 分配输入数据的cuda显存
                input_memory = cuda.mem_alloc(input_image.nbytes)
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
        # 执行推理
        import datetime
        startTime = datetime.datetime.now()
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        endTime = datetime.datetime.now()
        durTime = 'funtion time use:%dms' % (
                    (endTime - startTime).seconds * 1000 + (endTime - startTime).microseconds / 1000)
        print(durTime)

        # 从GPU中将输出数据取出（output_buffer）
        cuda.memcpy_dtoh_async(output_buffer, output_memory, stream)
        # 同步流
        stream.synchronize()

    print(output_buffer)
    # # reshape输出数据的维度
    res = np.reshape(output_buffer, (2,image_height, image_width))
    # # 转tensor
    # out = torch.tensor(res)
    # # 扩展维度
    # out = torch.unsqueeze(out,0)
    # # 激活函数
    # out = F.log_softmax(out, dim=1)
    # # 取mask
    # pre_label = out.max(1)[1].squeeze().cpu().data.numpy()
    # # 显示
    # rgb = pred2show(pre_label, 1)
    print(res)
    #with postprocess(np.reshape(output_buffer, (image_height, image_width,2))) as img:
        # print("Writing output image to file {}".format(output_file))
        # img.convert('RGB').save(output_file, "PPM")

'''
动态输入推理
'''
import common
def infer2(engine, input_file, output_file):
    # 打开图像
    with Image.open(input_file) as img:
        img =img.resize((640, 640), Image.ANTIALIAS)
        input_image = preprocess(img)
        width = img.width
        height = img.height

    # 创建执行上下文
    context = engine.create_execution_context()

    # 修改allocate_buffers函数,支持动态输入
    inputs, outputs, bindings, stream = common.allocate_buffers(engine, (height, width))

    # 指定使用哪个profile
    context.active_optimization_profile = 0  # 新增部分
    origin_inputshape = context.get_binding_shape(0)


    if origin_inputshape[-1] == -1:
        origin_inputshape[-2], origin_inputshape[-1] = (height, width)
        context.set_binding_shape(0, (origin_inputshape))

    print(f'Running inference on image {input_file}...')
    tmpImg = input_image[np.newaxis, :, :, :]  # CHW->NCHW
    inputs[0].host = np.ascontiguousarray(tmpImg)  # ************************
    trt_outputs = common.do_inference_v2(context, bindings=bindings, inputs=inputs, outputs=outputs, stream=stream)[0]
    # pdb.set_trace()
    trt_outputs = np.reshape(trt_outputs, (3,height, width))
    print(trt_outputs)
    # # postprocess trt output
    # trt_outputs = 1.0 - trt_outputs
    # trt_outputs_max = np.max(trt_outputs)
    # trt_output_min = np.min(trt_outputs)
    # trt_outputs = (trt_outputs - trt_output_min) / (trt_outputs_max - trt_output_min)
    #
    # trt_outputs = trt_outputs * 255
    # trt_outputs = np.clip(trt_outputs, 0, 255)
    #
    # cv2.imwrite(output_file, trt_outputs)


if __name__ == '__main__':
    flag = 0
    if flag:
        # 引擎路径
        engine_file = "msda1.engine" # "model_seg.engine"
        # 输入图像路径
        input_file = r".\liver\train\image\0.png"  # r"E0_0_E0_0_Image_20220907142018844.bmp"
        # 输出结果保存路径
        output_file = "output.png"
        # 读取图像数据流
        img = Image.open(input_file)
        #img.show()
        print("Running TensorRT inference for Seg")
        # 加载引擎
        with load_engine(engine_file) as engine:
            print(engine)
            # 推理
            infer(engine, input_file, output_file)
            # infer(engine, input_file, output_file)
            # infer(engine, input_file, output_file)
        # import datetime
        # startTime = datetime.datetime.now()
        # infer(engine, input_file, output_file)
        # endTime = datetime.datetime.now()
        # durTime = 'funtion time use:%dms' % ((endTime -startTime ).seconds * 1000 + (endTime -startTime ).microseconds / 1000)
        # print(durTime)
    else:
        engine_file = "msda1.engine"  # "model_seg.engine"
        # 输入图像路径
        input_file = "images/00041650-74d8-4bb5-9304-b584d97c3130_1664_1_0.jpg"  # r"E0_0_E0_0_Image_20220907142018844.bmp"
        # 输出结果保存路径
        output_file = "output.png"
        with load_engine(engine_file) as engine:
            infer2(engine,input_file,output_file)

