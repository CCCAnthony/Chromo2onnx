from __future__ import print_function, division
from torchvision import datasets, transforms
from PIL import Image
from msda1 import *

import time

# start_time = time.time()



device = torch.device('cpu')  # 判断是否有GPU
model = torch.load('weight_x.pth', map_location='cpu')  # 加载模型
model = model.to(device)  # 模型放到GPU上
model.eval()  # 把模型转为test模式

path = '../images/'

imgs = os.listdir(path)
timetemp=0.0
test_num = len(imgs)
for img_name in imgs:
    start_time = time.time()
    img = Image.open(path + img_name).convert('RGB')

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation((10, 180)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        # Normalize a tensor image with mean and standard variance
        transforms.Normalize(0.5, 0.5)  # ((0.5,), (0.5,)),
    ])

    img = test_transform(img)
    img = img.to(device)
    img = img.unsqueeze(0)
    outputs = model(img)  # 将图片输入到模型中
    _, predicted = outputs.max(1)

    pred_type = predicted.item()
    end=time.time()
    timetemp=timetemp+(end-start_time)

    # print('pred_type:', pred_type)

end_time = time.time()

execution_time = end_time - start_time
print("代码执行时间：", execution_time, "秒")

print("代码执行时间timetemp：", timetemp, "秒")
