from sklearn.datasets import load_iris
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split   
from sklearn.preprocessing import StandardScaler        
from sklearn.neighbors import KNeighborsClassifier      
from sklearn.metrics import accuracy_score   

def dm01_loadiris():
    iris_data = load_iris()

    # print(f'數據集: {iris_data}')
    # print(f'數據集的鍵: {iris_data.keys()}')
    # print(f'具體數據: {iris_data.data[:5]}')
    # print(f'具體標籤: {iris_data.target[:5]}')
    # print(f'標籤對應名稱: {iris_data.target_names}')
    # print(f'特徵對應名稱: {iris_data.feature_names}')
    # print(f'數據集描述: {iris_data.DESCR}')
    # print(f'數據集框架: {iris_data.frame}')

def dm02_showiris():
    iris_data = load_iris()

    iris_df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)

    # 新增標籤列
    iris_df['label'] = iris_data.target
    # print(iris_df)

    sns.lmplot(data=iris_df, x='sepal length (cm)', y='sepal width (cm)', hue='label', fit_reg=True)

    plt.title('iris_data')
    plt.tight_layout()
    plt.show()

def dm03_split_train_test():
    iris_data = load_iris()

    # 案8:2切分訓練集和測試集, random_state --> 隨機種子一致每次生成隨機數據集才會固定
    x_train, x_test, y_train, y_test = train_test_split(iris_data.data, iris_data.target, test_size=0.2, random_state=23) 

    # print(x_train)
    # print(x_test)
    # print(y_train)
    # print(y_test)

def dm04_iris_evaluate_test():
    iris_data = load_iris()

    x_train, x_test, y_train, y_test = train_test_split(iris_data.data, iris_data.target, test_size=0.2, random_state=22)

    transfer = StandardScaler()

    # fit_transform 適用於第一次標準化使用，一般用於訓練集 / transform重複動作用，一般用於測試集
    x_train = transfer.fit_transform(x_train)
    x_test = transfer.transform(x_test)

    estimator = KNeighborsClassifier(n_neighbors=3)

    estimator.fit(x_train, y_train)

    y_pre = estimator.predict(x_test)
    print(f'預測為: {y_pre}')

    # 也可以對新數據測試
    my_data = [[7.8, 2.1, 3.9, 1.6]]
    my_data = transfer.transform(my_data)
    y_pre_new = estimator.predict(my_data)
    print(f'新數據預測為: {y_pre_new}')

    # 查看數據集預測概率
    y_pre_proba = estimator.predict_proba(my_data)
    print(f'預測概率為: {y_pre_proba}')

    # 基於訓練集特徵標籤評分
    print(f'正確率:  {estimator.score(x_train, y_train)}')

    # 基於訓練集標籤和預測結果評分
    print(f'正確率:  {accuracy_score(y_test, y_pre)}')

if __name__ == '__main__':
    # dm01_loadiris()
    # dm02_showiris()
    # dm03_split_train_test()
    dm04_iris_evaluate_test()