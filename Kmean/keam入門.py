from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score

# 生成數據
x, y = make_blobs(n_samples=1000, n_features=2, centers=[[-1, -1], [0, 0], [1, 1], [2, 2]], cluster_std=[0.4, 0.2, 0.3, 0.4], random_state=23)

# 繪製圖
plt.scatter(x[:, 0], x[:, 1])
plt.show()

# 建立KMeans模型
estimator = KMeans(n_clusters=4, random_state=23)

# 訓練模型
y_pred = estimator.fit_predict(x)

# 繪製結果
plt.scatter(x[:, 0], x[:, 1], c=y_pred)
plt.show()

# 評價指標
print(f'評分: {calinski_harabasz_score(x, y_pred)}')