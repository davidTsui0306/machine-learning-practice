from sklearn.cluster import KMeans
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, calinski_harabasz_score

# 找k值
def dm01_find_k():
    df = pd.read_csv("./Kmean/data/customers.csv")

    sse_list = []
    sc_list = []

    # 抽取特徵
    x = df.iloc[:, 3:5]

    for k in range(2, 20):
        # 創建模型
        estimator = KMeans(n_clusters=k, max_iter=100, random_state=23)
        # 模型訓練預測
        estimator.fit(x)
        y_pred = estimator.predict(x)

        # 加評分到對應列表
        sse_list.append(estimator.inertia_)
        sc_list.append(silhouette_score(x, y_pred))
    
    # 繪製折線圖， 要分開兩圖因為兩單位差太多
    plt.figure(figsize=(20, 10))
    plt.plot(range(2, 20), sse_list, label="SSE")
    plt.show()

    plt.figure(figsize=(20, 10))
    plt.plot(range(2, 20), sc_list, label="SC")
    plt.show()

    #　k=5 效果最好

# 模型訓練預測評估
def dm02_train_predict_evaluate():
    df = pd.read_csv("./Kmean/data/customers.csv")
    x = df.iloc[:, 3:5]

    #　模型訓練
    estimator = KMeans(n_clusters=5, max_iter=100, random_state=23)
    estimator.fit(x)
    
    # 模型預測
    y_pred = estimator.predict(x)

    # 繪製散點圖           x軸值                      y軸值
    plt.scatter(x.values[y_pred == 0, 0], x.values[y_pred == 0, 1], c='red', label='Standard') # x.value --> [[15, 39], [15, 81]....]  y_pred --> [2, 3, 2, 1....]
    plt.scatter(x.values[y_pred == 1, 0], x.values[y_pred == 1, 1], c='green')
    plt.scatter(x.values[y_pred == 2, 0], x.values[y_pred == 2, 1], c='yellow')
    plt.scatter(x.values[y_pred == 3, 0], x.values[y_pred == 3, 1], c='blue')
    plt.scatter(x.values[y_pred == 4, 0], x.values[y_pred == 4, 1], c='gray')

    # 繪製質心
    plt.scatter(estimator.cluster_centers_[:, 0], estimator.cluster_centers_[:, 1])

    plt.xlabel('Annual income')
    plt.ylabel('Spending score')
    plt.legend(loc='best')
    plt.show()


if __name__ == "__main__":
    # dm01_find_k()
    dm02_train_predict_evaluate()