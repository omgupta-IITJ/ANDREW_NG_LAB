import numpy as np
import matplotlib.pyplot as plt
import math, copy
from sympy import symbols, diff
x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
y_train = np.array([3.1, 4.9, 7.2, 9.0, 10.9, 13.1, 14.8, 17.3, 19.1, 21.2])
m = len(x_train)

def compute_cost(x, y, w, b):
   
    m = x.shape[0] 
    cost = 0
    
    for i in range(m):
        f_wb = w * x[i] + b
        cost = cost + (f_wb - y[i])**2
    total_cost = 1 / (2 * m) * cost

    return total_cost

def diff_w(x,y,w,b):
    sum = 0
    for i in range(m):
        sum += (w*x[i] + b - y[i])*x[i]
    gradient_w = (1/m)*sum
    return gradient_w

def diff_b(x,y,w,b):
    sum1 = 0
    for i in range(m):
        sum1 += (w*x[i] + b - y[i])
    gradient_b = (1/m)*sum1
    return gradient_b

w_init = 0  #intials
b_init = 0
alpha = 1
iterations = 100
iteration = np.arange(0, 100)
j_w_b = np.zeros(100)
for j in range(iterations):
    j_w_b[j] = compute_cost(x_train, y_train, w_init, b_init) 
    w_init = w_init -(alpha/100)*diff_w(x_train, y_train, w_init, b_init)
    b_init = b_init -(alpha/100)*diff_b(x_train, y_train, w_init, b_init)
w_final = w_init
b_final = b_init
print(w_final) 
print(b_final)
line = np.zeros(m)
f_wb = np.zeros(m)
for k in range(m):
    f_wb[k] = w_final*x_train[k] + b_final
    line[k] = f_wb[k]

plt.scatter(x_train,y_train,marker = '*')
plt.plot(x_train,line)
plt.xlabel('x_train')
plt.ylabel('y_train')
plt.grid()
plt.show()







     