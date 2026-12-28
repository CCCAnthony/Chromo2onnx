from src.msda1 import *

import torch


model = torch.load('src/weight_x.pth')
model = model.cuda()

model.eval()
input_names = ['input']
output_names = ['output']

input = torch.rand(1, 3, 336, 336).cuda()
output = 'msda1.onnx'

torch.onnx.export(model, input, output,
                  export_params=True,
                  input_names=input_names,
                  output_names=output_names
                  )
