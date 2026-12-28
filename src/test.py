import torch
import time
from torchvision import transforms
import torch.nn as nn
import os
from PIL import Image
from src.msda1 import densenet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 判断是否有GPU

model = torch.load('weight_x.pth', map_location='cpu').cuda()  # 加载模型

path = "../images/"  # 测试集

imgs = os.listdir(path)

test_num = len(imgs)
#print(f"test_dataset_quantity={test_num}")


start_time = time.time()
for img_name in imgs:
    img = Image.open(path + img_name)

    test_transform = transforms.Compose([transforms.ToTensor()])

    img = test_transform(img)
    img = img.to(device)
    img = img.unsqueeze(0)
    outputs = model(img)  # 将图片输入到模型中
    _, predicted = outputs.max(1)

    pred_type = predicted.item()


    #print(img_name, 'pred_type:', pred_type)

end_time = time.time()

print(end_time - start_time)
