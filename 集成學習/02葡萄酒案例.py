import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('./集成學習/data/wine0501.csv')
# df.info()

# 標籤列過濾掉一類別(因是二差樹分類)
df = df[df['Class label'] != 1]

x = df[['Alcohol', 'Hue']]
y = df['Class label']

# print(x.head())
# print(y.head())

# 把類別轉成標籤([2, 3] 轉成 [0, 1])
le = LabelEncoder()
y = le.fit_transform(y)
# print(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

# 單一決策樹
estimator1 = DecisionTreeClassifier(max_depth=3)
estimator1.fit(x_train, y_train)
y_pred1 = estimator1.predict(x_test)
print(f'單一決策樹準確率: {accuracy_score(y_test, y_pred1)}')
print('-' * 50)

# AdaBoost 
estimator2 = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=5), n_estimators=200, learning_rate=0.1)
estimator2.fit(x_train, y_train)
y_pred2 = estimator2.predict(x_test)
print(f'AdaBoost集成學習準確率: {accuracy_score(y_test, y_pred2)}')
print('-' * 50)