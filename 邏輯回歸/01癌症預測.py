import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 加載數據
data = pd.read_csv('./邏輯回歸/data/breast-cancer-wisconsin.csv')
# data.info()

# 處理缺失值
data.replace('?', np.nan, inplace=True)
data.dropna(axis='rows', inplace=True)
# data.info()

# 特徵工程
# 提取特徵和標籤
x = data.iloc[:, 1:-1]
y = data.iloc[:, -1]
# print(x[:5])
# print(y[:5])

# 切割訓練集和測試集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

# 特徵標準化
transfer = StandardScaler()
x_train = transfer.fit_transform(x_train)
x_test = transfer.transform(x_test)

# 建立邏輯回歸模型
estimator = LogisticRegression()
estimator.fit(x_train, y_train)

# 預測
y_pred = estimator.predict(x_test)
print("預測結果:", y_pred)

# 評估模型
accuracy = accuracy_score(y_test, y_pred)
print("準確率:", accuracy)