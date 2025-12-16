from sklearn.linear_model import LinearRegression

x_train = [[160], [166], [172], [174], [180]]
y_train = [56.3, 60.6, 65.1, 68.5, 75]
x_test = [[176]]

estimator = LinearRegression()

estimator.fit(x_train, y_train)

print(f'權重: {estimator.coef_}')
print(f'偏置: {estimator.intercept_}')

y_pre = estimator.predict(x_test)
print(f'預測值: {y_pre}')