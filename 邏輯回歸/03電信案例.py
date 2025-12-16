import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# 數據預處理
def dm01_data_preprocess():
    churn_df = pd.read_csv("./邏輯回歸/data/churn.csv")
    # churn_df.info()
    # print(churn_df.head())
    # churn 和 gender 是字符串， 需要進行one-hot編碼變成bool類型
    churn_df = pd.get_dummies(churn_df, columns=['Churn', 'gender'])
    # print(churn_df.head())
    # 刪除one-hot編碼後的冗餘列
    churn_df.drop(columns=['Churn_No', 'gender_Male'], axis='columns', inplace=True)
    # print(churn_df.head())
    churn_df.rename(columns={'Churn_Yes':'flag'}, inplace=True) # flag=True表示用戶流失
    # print(churn_df.head())

# 數據可視化
def dm02_feature_selection():
    churn_df = pd.read_csv("./邏輯回歸/data/churn.csv")
    churn_df = pd.get_dummies(churn_df, columns=['Churn', 'gender'])
    churn_df.drop(columns=['Churn_No', 'gender_Male'], axis='columns', inplace=True)
    churn_df.rename(columns={'Churn_Yes':'flag'}, inplace=True)

    # 查看列名，抽取特徵
    print(churn_df.columns)

    # 數據可視化，繪製計數柱狀圖
    # x軸為月度會員
    sns.countplot(data=churn_df, x='Contract_Month', hue='flag')
    plt.show()

# 構建邏輯回歸模型, 預測評估
def dm03_logistic_regression():
    churn_df = pd.read_csv("./邏輯回歸/data/churn.csv")
    churn_df = pd.get_dummies(churn_df, columns=['Churn', 'gender'])
    churn_df.drop(columns=['Churn_No', 'gender_Male'], axis='columns', inplace=True)
    churn_df.rename(columns={'Churn_Yes':'flag'}, inplace=True)

    # 選取特徵列, 標籤列
    x = churn_df[['Contract_Month', 'internet_other', 'PaymentElectronic']]
    y = churn_df['flag']

    # 劃分訓練集測試集
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

    # 模型訓練
    estimator = LogisticRegression()
    estimator.fit(x_train, y_train)

    # 模型預測
    y_pred = estimator.predict(x_test)

    # 模型評估
    print(f'準確率: {estimator.score(x_test, y_test)}')
    print(f'準確率: {accuracy_score(y_test, y_pred)}')
    print(f'精確率: {precision_score(y_test, y_pred)}')
    print(f'召回率: {recall_score(y_test, y_pred)}')
    print(f'F1值: {f1_score(y_test, y_pred)}')

    print(f'分類評估報告: \n{classification_report(y_test, y_pred)}')

if __name__ == "__main__":
    # dm01_data_preprocess()
    # dm02_feature_selection()
    dm03_logistic_regression()