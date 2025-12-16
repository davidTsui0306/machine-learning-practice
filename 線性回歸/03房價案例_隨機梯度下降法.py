from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
from sklearn.linear_model import Ridge, RidgeCV

import pandas as pd
import numpy as np

# 加載數據
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]


# 數據預處理
x_train, x_test, y_train, y_test = train_test_split(data, target, test_size=0.2, random_state=23)

# 特徵工程
transfer = StandardScaler()

x_train = transfer.fit_transform(x_train)
x_test = transfer.transform(x_test)

# 模型訓練
# learning_rate 學習率模式 --> 常量: 不會發生改變
# eta0: 學習率
estimator = SGDRegressor(max_iter=1000, fit_intercept=True, learning_rate='constant', eta0=0.01)

estimator.fit(x_train, y_train)

print(f'權重: {estimator.coef_}, 偏置: {estimator.intercept_}')

# 模型預測
y_pre = estimator.predict(x_test)
print(f'預測值為: {y_pre}')

# 模型評估
print(f'均方誤差: {mean_squared_error(y_test, y_pre)}')
print(f'均方根誤差: {root_mean_squared_error(y_test, y_pre)}')
print(f'平均絕對誤差: {mean_absolute_error(y_test, y_pre)}')