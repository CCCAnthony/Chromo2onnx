import numpy as np
import matplotlib.pyplot as plt

# 定义 x 的范围
x = np.linspace(0, 5, 100)

# 计算 x 的 x 次方
y = x ** x

# 绘制图像
plt.figure(figsize=(8, 6))
plt.plot(x, y)
plt.grid(True)
plt.xlabel('x')
plt.ylabel('x^x')
plt.title('x^x 函数曲线')
plt.show()


