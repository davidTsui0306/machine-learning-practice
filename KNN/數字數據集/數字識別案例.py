import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split    
from sklearn.neighbors import KNeighborsClassifier      
import joblib
from collections import Counter

#　忽略警告
import warnings
warnings.filterwarnings('ignore', module='sklearn')

def show_digit(idx):
    df = pd.read_csv('./數字數據集/手写数字识别.csv')
    # print(df)

    #　判斷是否越界
    if idx < 0 or idx > (len(df) - 1):
        return

    x = df.iloc[:, 1:]
    y = df.iloc[:, 0]

    # print(f'該圖片對應數字: {y.iloc[idx]}')
    # print(f'所有標籤有多少數字: {Counter(y)}')
    
    # 原本為784一整排數字要變成28 * 28才會跟圖片一樣(28 * 28像素點)
    x = x.iloc[idx].values.reshape(28, 28)

    plt.imshow(x, cmap='gray') # 灰度圖
    plt.axis('off')
    plt.show()

def train_model():
    df = pd.read_csv('./數字數據集/手写数字识别.csv')

    # 拆分出特徵列
    x = df.iloc[:, 1:]
    # 標籤列
    y = df.iloc[:, 0]
    # print(f'x形狀: {x.shape}')
    # print(f'y形狀: {y.shape}')

    # 特徵列歸一化
    x = x / 255
    # stratify 確保每個參數都有
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=22, stratify=y)

    estimator = KNeighborsClassifier(n_neighbors=3)

    estimator.fit(x_train, y_train)

    print(f'準確率: {estimator.score(x_test, y_test)}')

    # 保存模型
    joblib.dump(estimator, './model/手寫數字識別.pkl')

def use_model():
    x = plt.imread('./數字數據集/demo.png') # 28*28

    # plt.imshow(x, cmap='gray')
    # plt.show()

    # 加載模型
    estimator = joblib.load('./數字數據集/model/手寫數字識別.pkl')
    # 模型用784做的
    x = x.reshape(1, -1)

    y_pre = estimator.predict(x)

    print(f'預測值為: {y_pre}')

if __name__ == '__main__':
    # show_digit(9)
    # train_model()
    use_model()