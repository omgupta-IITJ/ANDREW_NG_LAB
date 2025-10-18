import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
m = len(x_train)

plt.scatter(x_train, y_train, s=50, marker='x', c='r')
plt.title("Housing Price")
plt.ylabel("Price in 100 dollars")
plt.xlabel("Size")

w = 200
b = 100

def output(x, w_, b_):
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w_ * x[i] + b_
    return f_wb

plt.plot(x_train, output(x_train, w, b), c='g', label='Our Prediction')
plt.legend()
plt.show()
