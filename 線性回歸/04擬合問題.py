# 欠擬合: 模型在訓練集和測試集效果都不好
# 過擬合: 模型在測試集效果都不好， 訓練集好

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
from sklearn.linear_model import Ridge, Lasso

def dm01_under_fitting():
    #　指定隨機種子使生成躁聲固定
    np.random.seed(23)
    # 隨機生成x軸模擬特徵
    x = np.random.uniform(-3, 3, 100) # 最小/最大/生成數
    # 基於x軸生成y軸數據但要加上躁聲否則會完全線性
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0, 1, 100) # 躁聲(平均值, 標準差, 生成個數)

    # print(f'特徵x: {x}')    [1, 2, 3, ....]
    # print(f'標籤y: {y}')

    # 數據處理
    x_after = x.reshape(-1, 1) # [[1], [2], [3]....]

    # 模型訓練
    estimator = LinearRegression()
    estimator.fit(x_after, y)

    # 模型預測
    y_pre = estimator.predict(x_after)

    # 模型評估
    print(f'均方誤差: {mean_squared_error(y, y_pre)}')


    plt.scatter(x, y)
    plt.plot(x, y_pre, color='red')
    plt.show()  # 圖形顯示欠擬合


def dm02_just_fitting():
    np.random.seed(23)
    x = np.random.uniform(-3, 3, 100) 
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0, 1, 100) 

    x_after = x.reshape(-1, 1)
    # 因特徵列只有一列模型過於簡單所以增加一列增加複雜度
    # [[1], [2], [3]....]  --> [[1, 1^2], [2, 2^2], [3, 3^3]...]
    x2 = np.hstack([x_after, x_after ** 2])  # 水平拼接， 行數不變


    estimator = LinearRegression()
    estimator.fit(x2, y)

    y_pre = estimator.predict(x2)

    print(f'均方誤差: {mean_squared_error(y, y_pre)}')


    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pre[np.argsort(x)], color='red')  # np.sort(x): 對x軸特徵排序  np.argsort(x):案x排序後返回索引
    plt.show()  # 圖形顯示完全擬合


def dm03_over_fitting():
    np.random.seed(23)
    x = np.random.uniform(-3, 3, 100) 
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0, 1, 100) 

    x_after = x.reshape(-1, 1)
    x3 = np.hstack([x_after, x_after ** 2, x_after ** 3, x_after ** 4, x_after ** 5, x_after ** 6, x_after ** 7, x_after ** 8, x_after ** 9, x_after ** 10])  


    estimator = LinearRegression()
    estimator.fit(x3, y)

    y_pre = estimator.predict(x3)

    print(f'均方誤差: {mean_squared_error(y, y_pre)}')


    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pre[np.argsort(x)], color='red')  
    plt.show()  # 圖形顯示過擬合

# L1 正則化
def dm04_l1_regulation():
    np.random.seed(23)
    x = np.random.uniform(-3, 3, 100) 
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0, 1, 100) 

    x_after = x.reshape(-1, 1)
    x4 = np.hstack([x_after, x_after ** 2, x_after ** 3, x_after ** 4, x_after ** 5, x_after ** 6, x_after ** 7, x_after ** 8, x_after ** 9, x_after ** 10])  

    # L1正則化對象
    estimator = Lasso(alpha=0.1)
    estimator.fit(x4, y)

    y_pre = estimator.predict(x4)

    print(f'均方誤差: {mean_squared_error(y, y_pre)}')


    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pre[np.argsort(x)], color='red')  
    plt.show()  #圖形顯示L1正則化後的效果

#　L2 正則化
def dm05_l2_regulation():
    np.random.seed(23)
    x = np.random.uniform(-3, 3, 100) 
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0, 1, 100) 

    x_after = x.reshape(-1, 1)
    x5 = np.hstack([x_after, x_after ** 2, x_after ** 3, x_after ** 4, x_after ** 5, x_after ** 6, x_after ** 7, x_after ** 8, x_after ** 9, x_after ** 10])  

    # L2正則化對象
    estimator = Ridge(alpha=10)
    estimator.fit(x5, y)

    y_pre = estimator.predict(x5)

    print(f'均方誤差: {mean_squared_error(y, y_pre)}')


    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pre[np.argsort(x)], color='red')  
    plt.show()  #圖形顯示L2正則化後的效果


if __name__ == '__main__':
    # dm01_under_fitting()
    # dm02_just_fitting()
    # dm03_over_fitting()
    # dm04_l1_regulation()
    dm05_l2_regulation()