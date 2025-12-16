from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score, silhouette_score

def dm01_sse():
    # sse列表
    sse = []

    # 生成模拟数据
    x, y = make_blobs(n_samples=500, n_features=2, centers=4, cluster_std=[0.4, 0.2, 0.3, 0.5], random_state=23)

    # 計算每個k值對應sse值
    for k in range(1, 100):
        estimator = KMeans(n_clusters=k, max_iter=100, random_state=23)
        estimator.fit(x)
        sse.append(estimator.inertia_) # inertia_屬性即為sse值

    # 繪製k值與sse值的關係圖
    plt.figure(figsize=(20, 10))
    # 設置x刻度
    plt.xticks(range(0, 100, 2))
    plt.grid()
    plt.plot(range(1, 100), sse)
    plt.show()

def dm02_sc():
    sc = []

    # 生成模拟数据
    x, y = make_blobs(n_samples=500, n_features=2, centers=4, cluster_std=[0.4, 0.2, 0.3, 0.5], random_state=23)

    # 計算每個k值對應sc值
    for k in range(2, 100):
        estimator = KMeans(n_clusters=k, max_iter=100, random_state=23)
        y_pred = estimator.fit_predict(x)
        sc.append(silhouette_score(x, y_pred)) #

    # 繪製k值與sc值的關係圖
    plt.figure(figsize=(20, 10))
    # 設置x刻度
    plt.xticks(range(0, 100, 2))
    plt.grid()
    plt.plot(range(2, 100), sc)
    plt.show()

def dm03_ch():
    ch = []

    # 生成模拟数据
    x, y = make_blobs(n_samples=500, n_features=2, centers=4, cluster_std=[0.4, 0.2, 0.3, 0.5], random_state=23)

    # 計算每個k值對應ch值
    for k in range(2, 100):
        estimator = KMeans(n_clusters=k, max_iter=100, random_state=23)
        y_pred = estimator.fit_predict(x)
        ch.append(calinski_harabasz_score(x, y_pred)) 

    # 繪製k值與ch值的關係圖
    plt.figure(figsize=(20, 10))
    # 設置x刻度
    plt.xticks(range(0, 100, 2))
    plt.grid()
    plt.plot(range(2, 100), ch)
    plt.show()



if __name__ == "__main__":
    # dm01_sse()
    # dm02_sc()
    dm03_ch()