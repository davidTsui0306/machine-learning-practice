from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler        
from sklearn.neighbors import KNeighborsClassifier      
from sklearn.metrics import accuracy_score  

iris_data = load_iris()

x_train, x_test, y_train, y_test = train_test_split(iris_data.data, iris_data.target, test_size=0.2, random_state=22)

transfer = StandardScaler()

x_train = transfer.fit_transform(x_train)
x_test = transfer.transform(x_test)

estimator = KNeighborsClassifier()

param_dict = {'n_neighbors': [i for i in range(1, 11)]}
estimator = GridSearchCV(estimator, param_dict, cv=4)

estimator.fit(x_train, y_train)

print(f'最優評分: {estimator.best_score_}')
print(f'最優超參: {estimator.best_params_}')
print(f'最優評估器: {estimator.best_estimator_}')
print(f'交叉驗證結果: {estimator.cv_results_}')

estimator = KNeighborsClassifier(n_neighbors=3)
estimator.fit(x_train, y_train)
y_pre = estimator.predict(x_test)
print(f'準確率: {accuracy_score(y_test, y_pre)}')

estimator = KNeighborsClassifier(n_neighbors=5)
estimator.fit(x_train, y_train)
y_pre = estimator.predict(x_test)
print(f'準確率: {accuracy_score(y_test, y_pre)}')