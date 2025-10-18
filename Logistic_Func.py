import numpy as np 
import copy, math
import matplotlib.pyplot as plt
x_train = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])  
y_train = np.array([0, 0, 0, 1, 1, 1]) 

m = x_train.shape[0]

def sigmoid(z):
    g = 1/(1+ np.exp(-z))
    return g

def diff_w(x,y,w,b):
    sum = 0
    for i in range(m):
        sum += (w*x[i] + b - y[i])*x[i]
    gradient_w = (1/m)*sum
    return gradient_w

def diff_b(x,y,w,b):
    sum

def cost_func(x, y,w,b):
    cost = 0
    for i in range(m):
        z = np.dot(x[i], w) + b
        f_wb = sigmoid(z)
        cost += -y[i]*np.log(f_wb) - (1-y[i])*np.log(1 - f_wb)
    cost = cost/m
    return cost

alpha = 0.01
num_iter = 10000
w_in = 0
b_in = 0 
w = copy.deepcopy(w_in)
b = b_in
for i in range(num_iter):
    w = w - alpha*(cost_func(x_train, y_train, w, b))
    b = b - alpha*(cost_func(x_train, y_train, w, b))

print(w)
print(b)

