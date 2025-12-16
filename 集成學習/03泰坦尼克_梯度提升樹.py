import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

df = pd.read_csv('./集成學習/data/train.csv')
# df.info()

# 數據預處理
x = df[['Pclass', 'Sex', 'Age']].copy()
y = df['Survived']

# Age 缺失值處理
x['Age'] = x['Age'].fillna(x['Age'].mean())

# 熱編碼處理
x = pd.get_dummies(x)

# 切分訓練集與測試集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

# 單決策樹
estimator1 = DecisionTreeClassifier()
estimator1.fit(x_train, y_train)
y_pred1 = estimator1.predict(x_test)
print(f'單一決策樹分類評估報告: \n{classification_report(y_test, y_pred1)}')
print('-' * 50)


# 梯度提升樹
estimator2 = GradientBoostingClassifier()
estimator2.fit(x_train, y_train)
y_pred2 = estimator2.predict(x_test)
print(f'梯度提升樹分類評估報告: \n{classification_report(y_test, y_pred2)}')
print('-' * 50)

# 梯度提升樹採用網格搜索
estimator3 = GradientBoostingClassifier()
params = {'n_estimators': [60, 90, 100, 130, 200], 'max_depth': [3, 5, 7, 9], 'learning_rate': [0.01, 0.1, 0.2]}
# 網格搜索與交叉驗證
gs_estimator = GridSearchCV(estimator3, param_grid=params, cv=3)
gs_estimator.fit(x_train, y_train)
print(f'最佳參數組合: {gs_estimator.best_params_}')
y_pred3 = gs_estimator.predict(x_test)
print(f'最佳梯度提升樹分類評估報告: \n{classification_report(y_test, y_pred3)}')