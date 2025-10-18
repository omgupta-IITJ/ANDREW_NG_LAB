import numpy as np 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

np.set_printoptions(precision = 2)
x_train = np.array([1.0, 2.0,3.0])   #features
y_train = np.array([300, 400,100.0])   #target value
LR = LinearRegression()
# actually training niche wala function krta hai and gets w and b
LR.fit(x_train.reshape(0,1),y_train)  # Reshape required only when there is only 1 feature

b = LR.intercept_
w = LR.coef_
print(w)
print(b)
# now y_hat calculation
y_pred = LR.predict(x_train.reshape(0,1))
print(y_pred)
plt.scatter(x_train,y_train)
plt.plot(x_train,y_pred,color = 'black')
plt.grid()
plt.show()