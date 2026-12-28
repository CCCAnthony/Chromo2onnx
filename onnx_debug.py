import onnxruntime
import numpy as np
from PIL import Image

# load model
onnx_model = onnxruntime.InferenceSession('msda1.onnx', providers=["CPUExecutionProvider"])

# onnx predict
onnx_input_name = onnx_model.get_inputs()[0].name
onnx_output_name = onnx_model.get_outputs()[0].name

# load image
img = Image.open('images/00041650-74d8-4bb5-9304-b584d97c3130_1664_1_0.jpg')
onnx_x = np.array(img)

# normalizition
onnx_x = onnx_x.astype(np.float32) / 255.0
temp = onnx_x.shape


# dim-fit
onnx_x = np.expand_dims(onnx_x, axis=0)
onnx_x = np.reshape(onnx_x, (1, 3, temp[0], temp[1]))
print(onnx_x.shape)

# inference
onnx_pred_y = onnx_model.run([onnx_output_name], {onnx_input_name: onnx_x})
print('result:', onnx_pred_y)
print('predict:', int(np.argmax(onnx_pred_y)))
