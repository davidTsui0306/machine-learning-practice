import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

y_train =      ['惡性', '惡性', '惡性', '惡性', '惡性', '惡性',     '良性', '良性', '良性', '良性']
y_pred_A =     ['惡性', '惡性', '惡性', '良性', '良性', '良性',     '良性', '良性', '良性', '良性']
y_pred_B =     ['惡性', '惡性', '惡性', '惡性', '惡性', '惡性',     '良性', '惡性', '惡性', '惡性']


# 計算混淆矩陣
cm_A = confusion_matrix(y_train, y_pred_A, labels=['惡性', '良性'])
df_A = pd.DataFrame(cm_A, index=['實際惡性', '實際良性'], columns=['預測惡性', '預測良性'])
print(f"混淆矩陣A: {df_A}")

cm_B = confusion_matrix(y_train, y_pred_B, labels=['惡性', '良性'])
df_B = pd.DataFrame(cm_B, index=['實際惡性', '實際良性'], columns=['預測惡性', '預測良性'])
print(f"混淆矩陣B: {df_B}")

# 計算精確率
print('模型A精確率:', precision_score(y_train, y_pred_A, pos_label='惡性'))
print('模型B精確率:', precision_score(y_train, y_pred_B, pos_label='惡性'))

# 計算召回率
print('模型A召回率:', recall_score(y_train, y_pred_A, pos_label='惡性'))
print('模型B召回率:', recall_score(y_train, y_pred_B, pos_label='惡性'))

# 計算F1分數
print('模型A F1分數:', f1_score(y_train, y_pred_A, pos_label='惡性'))
print('模型B F1分數:', f1_score(y_train, y_pred_B, pos_label='惡性'))