import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

data = pd.read_csv("./邏輯回歸/data/train.csv")
# data.info()
# print(data.head())

# 數據預處理
x = data[['Pclass', 'Sex', 'Age']]
y = data['Survived']
# Age有缺失值，需要進行填充(平均值)
x['Age'] = x['Age'].fillna(x['Age'].mean()) 

# 對Sex進行one-hot編碼
x = pd.get_dummies(x, columns=['Sex'])

# 劃分訓練集和測試集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

# 模型訓練
estimator = DecisionTreeClassifier(max_depth=10)
estimator.fit(x_train, y_train)

# 模型預測
y_pred = estimator.predict(x_test)
print(f'預測結果: {y_pred}')

# 模型評估
print(f'分類評估報告:\n {classification_report(y_test, y_pred)}')

# 繪製決策樹
plt.figure(figsize=(30, 20))
plot_tree(estimator, filled=True, max_depth=10)
plt.savefig('./邏輯回歸/data/decision_tree.png')
plt.show()