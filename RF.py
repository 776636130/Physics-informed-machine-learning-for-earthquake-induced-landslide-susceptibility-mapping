import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import numpy as np
from pylab import mpl
import shap  # 新增

mpl.rcParams['font.sans-serif'] = ['SimHei']

# 导入数据集
df = pd.read_csv("样本点5.csv", encoding="utf-8")
data = df.iloc[:, 1:-1]
target = df.iloc[:, -1]

# 切分训练集和测试集
train_x, test_x, train_y, test_y = train_test_split(data, target, test_size=0.2, random_state=15)

# 随机森林模型
rf = RandomForestClassifier(n_estimators=1273, max_depth=6, max_features=0.5,
                            min_samples_split=5, min_samples_leaf=4, random_state=200)

rf.fit(train_x, train_y)
rf_pred_proba = rf.predict_proba(test_x)[:, 1]

# 设置阈值
rf_pred = (rf_pred_proba >= 0.5).astype(int)

# 评价指标
print('精度：%.4f' % metrics.precision_score(test_y, rf_pred))
print('召回率：%.4f' % metrics.recall_score(test_y, rf_pred))
print('F1 分数：%.4f' % metrics.f1_score(test_y, rf_pred))
print('准确率：%.4f' % metrics.accuracy_score(test_y, rf_pred))
print('AUC：%.4f' % metrics.roc_auc_score(test_y, rf_pred_proba))
print('Kappa 系数：%.4f' % metrics.cohen_kappa_score(test_y, rf_pred))
print('MCC（Matthews相关系数）：%.4f' % metrics.matthews_corrcoef(test_y, rf_pred))

# 特征重要性
feature_importances = rf.feature_importances_
print("特征重要性：", feature_importances)

# 绘制特征重要性
plt.figure()
plt.bar(range(len(feature_importances)), feature_importances, tick_label=data.columns)
plt.title("影响滑坡的重要特征")
plt.xlabel("特征")
plt.ylabel("重要性")
plt.show()

# ROC 曲线
rf_fpr, rf_tpr, _ = metrics.roc_curve(test_y, rf_pred_proba)
rf_roc_auc = metrics.auc(rf_fpr, rf_tpr)

plt.figure()
plt.plot(rf_fpr, rf_tpr, color='darkorange', lw=2, label='ROC 曲线（面积 = %0.2f）' % rf_roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('假阳性率')
plt.ylabel('真阳性率')
plt.title('接受者操作特征 - BP神经网络')
plt.legend(loc="lower right")
plt.show()

# F1 与阈值曲线
rf_thresholds = np.linspace(0, 1, 100)
rf_f1_scores = [metrics.f1_score(test_y, (rf_pred_proba >= t).astype(int)) for t in rf_thresholds]

plt.figure()
plt.plot(rf_thresholds, rf_f1_scores, color='blue', lw=2)
plt.xlabel('阈值')
plt.ylabel('F1 分数')
plt.title('F1 分数与阈值 - 随机森林')
plt.show()

# ------------------ SHAP 值解释部分 ------------------
# SHAP解释
# 使用 TreeExplainer 来解释模型
explainer = shap.Explainer(rf)
shap_values = explainer(test_x)


# # 绘制SHAP值汇总图
shap.summary_plot(shap_values, test_x, feature_names=data.columns)


# 可选：解释单个样本（比如第1个测试样本）
#shap.force_plot(explainer.expected_value[1], shap_values[1][0,:], test_x.iloc[0,:], matplotlib=True)


#加载新的 CSV 文件
new_df = pd.read_csv("栅格点5.csv",encoding="utf-8")
new_data = new_df.iloc[:, 1:]

# 预测新数据集并输出概率
new_rf_pred_proba = rf.predict_proba(new_data)[:, 1]

# 将预测概率写入新的 DataFrame 并保存到文件
new_rf_test_result = pd.DataFrame({'rf': new_rf_pred_proba})
new_rf_test_result = new_rf_test_result.reset_index(drop=False)
new_rf_test_result.to_csv('rfRFresult5.csv', index=False)

