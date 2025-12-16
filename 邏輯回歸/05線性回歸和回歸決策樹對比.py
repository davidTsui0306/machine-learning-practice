import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

#準備數據
x_train = np.array(list(range(1, 11))).reshape(-1, 1)
y_train = np.array([5.56, 5.7, 5.91, 6.4, 6.8, 7.05, 8.9, 8.7, 9, 9.05])

estimator1 = LinearRegression()
estimator2 = DecisionTreeRegressor(max_depth=1)
estimator3 = DecisionTreeRegressor(max_depth=3)

estimator1.fit(x_train, y_train)
estimator2.fit(x_train, y_train)
estimator3.fit(x_train, y_train)

x_test = np.arange(0, 10, 0.1).reshape(-1, 1)

y_pred1 = estimator1.predict(x_test)
y_pred2 = estimator2.predict(x_test)
y_pred3 = estimator3.predict(x_test)

plt.scatter(x_train, y_train, color='red')
plt.plot(x_test, y_pred1, color='blue', label='Linear Regression')
plt.plot(x_test, y_pred2, color='green', label='Decision Tree (depth=1)')
plt.plot(x_test, y_pred3, color='orange', label='Decision Tree (depth=3)')
plt.legend()
plt.xlabel('data')
plt.ylabel('target')
plt.show()