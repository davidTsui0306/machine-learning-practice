import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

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

# 模型訓練 單一決策樹
estimator1 = DecisionTreeClassifier()
estimator1.fit(x_train, y_train)

# 模型預測
y_pred = estimator1.predict(x_test)

# 模型評估
print(f'決策樹模型準確率: {estimator1.score(x_test, y_test)}')
print('-' * 50)

# 模型訓練 隨機森林
estimator2 = RandomForestClassifier()
estimator2.fit(x_train, y_train)

# 模型預測
y_pred2 = estimator2.predict(x_test)

# 模型評估
print(f'隨機森林模型準確率: {estimator2.score(x_test, y_test)}')
print('-' * 50)

# 隨機森林採用網格搜索
estimator3 = RandomForestClassifier()
estimator3.fit(x_train, y_train)
params = {'n_estimators': [60, 90, 100, 130, 200], 'max_depth': [3, 5, 7, 9]}

# 網格搜索與交叉驗證
gs_estimator = GridSearchCV(estimator3, param_grid=params, cv=3)

gs_estimator.fit(x_train, y_train)
print(f'最佳參數組合: {gs_estimator.best_params_}')
print(f'最佳模型準確率: {gs_estimator.best_score_}')