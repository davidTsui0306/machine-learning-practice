# 用於小數據集

from sklearn.preprocessing import MinMaxScaler

x_train = [[90, 2, 10 ,40], [60, 4, 15, 45], [75, 3, 13, 46]]

scaler = MinMaxScaler()

x_train_new = scaler.fit_transform(x_train)

print(x_train_new)
