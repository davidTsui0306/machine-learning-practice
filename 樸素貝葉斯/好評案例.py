import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jieba
from sklearn.feature_extraction.text import CountVectorizer  # 詞頻統計包
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv('./樸素貝葉斯/data/书籍评价.csv', encoding='gbk')
# df.info()

# 數據預處理
df['label'] = np.where(df['评价'] == '好评', 1, 0)  # 好评標記為1，差评標記為0

# 抽取label為標籤
y = df['label']

# jieba分詞
comment_list = [','.join(jieba.lcut(line)) for line in df['内容']]  # 用join轉為字符串列表
# print(comment_list[:5])

# 加載停用詞列表，裡面詞不需要參與模型訓練
with open('./樸素貝葉斯/data/stopwords.txt', 'r', encoding='utf-8') as f:
    # 一次讀取所有行
    stopwords = f.readlines()
    # 刪除'\n'
    stopwords = [word.strip() for word in stopwords]
    # 去重
    stopwords = list(set(stopwords))
    # print(stopwords)

# 刪除停用詞並統計詞頻
tranfer = CountVectorizer(stop_words=stopwords) 
# 訓練後轉換轉數組 去除停用詞後總共會有37詞, x轉換後為大小為37數組, 0代表對應詞未出現，1代表出現
x = tranfer.fit_transform(comment_list).toarray()

# 切分訓練集測試集
x_train = x[:10]
y_train = y[:10]
x_test = x[10:]
y_test = y[10:]

# 模型訓練
estimator = MultinomialNB()  # 樸素貝葉斯模型
estimator.fit(x_train, y_train) 

# 預測結果
y_pred = estimator.predict(x_test)  
print(f'預測結果: {y_pred}')
print(f'準確率: {estimator.score(x_test, y_test)}') 