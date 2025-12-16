import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from collections import Counter
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import class_weight

# 拆分原數據
def dm01_split_data():
    df = pd.read_csv("./集成學習/data/红酒品质分类.csv")
    # df.info()

    x = df.iloc[:, :-1]
    y = df.iloc[:, -1] - 3 # 最後一列為標籤, 這裡將標籤從3開始編號所以-3後從開始為0
    # print(x[:5])
    # print(y[:5])
    # print(f'查看數據結果是否均衡: {Counter(y)}') 

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=2024, stratify=y) # 參考數據集標籤分布

    # 把拆分後的數據集特徵和標籤合併
    pd.concat([x_train, y_train], axis=1).to_csv("./集成學習/data/红酒品质分类_train.csv", index=False)
    # 把拆分後的測試集特徵和標籤合併
    pd.concat([x_test, y_test], axis=1).to_csv("./集成學習/data/红酒品质分类_test.csv", index=False)

# 訓練模型
def dm02_train_model():
    train_data = pd.read_csv("./集成學習/data/红酒品质分类_train.csv")
    test_data = pd.read_csv("./集成學習/data/红酒品质分类_test.csv")

    x_train = train_data.iloc[:, :-1]
    y_train = train_data.iloc[:, -1]
    x_test = test_data.iloc[:, :-1]
    y_test = test_data.iloc[:, -1]

    # 創建模型對象
    estimator = xgb.XGBClassifier(
        objective='multi:softmax', # 損失函數, 多分類問題
        learning_rate=0.1,
        n_estimators=100,
        max_depth=5,
        random_state=24,
    )

    # 加入平衡權重， 因數據集不均衡
    class_weight.compute_sample_weight('balanced', y_train)

    # 訓練模型
    estimator.fit(x_train, y_train)

    # 模型評估
    print(f'準確率: {estimator.score(x_test, y_test)}')

    # 保存模型
    joblib.dump(estimator, "./集成學習/model/xgb_red_wine_model.pkl")

# 測試模型
def dm03_test_model():
    train_data = pd.read_csv("./集成學習/data/红酒品质分类_train.csv")
    test_data = pd.read_csv("./集成學習/data/红酒品质分类_test.csv")

    x_train = train_data.iloc[:, :-1]
    y_train = train_data.iloc[:, -1]
    x_test = test_data.iloc[:, :-1]
    y_test = test_data.iloc[:, -1]

    # 加載模型
    estimator = joblib.load("./集成學習/model/xgb_red_wine_model.pkl")

    # 創建網格搜索+交叉驗證(結合分層採樣)， 找最優參數
    param_dict = {'max_depth': [2, 3, 5, 6, 7], 'n_estimators': [50, 100, 150], 'learning_rate': [0.2, 0.3, 1, 1,3]}
    # 創建分層採樣對象
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=23) 
    # 創建網格搜索對象
    gs_estimator = GridSearchCV(estimator, param_grid=param_dict, cv=skf)


    # 訓練模型
    gs_estimator.fit(x_train, y_train)
    # 輸出最佳參數
    print(f'最佳參數組合: {gs_estimator.best_params_}')
    # 預測測試集
    y_pred = gs_estimator.predict(x_test)
    print(f'最優評分: {gs_estimator.best_score_}')
    print({y_pred})

if __name__ == "__main__":
    # dm01_split_data()
    # dm02_train_model()
    dm03_test_model()