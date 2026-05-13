# -*- coding: utf-8 -*-
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
import xgboost as xgb
import matplotlib.pyplot as plt
from pylab import mpl
import numpy as np
import shap  # 导入SHAP库
import statsmodels.api as sm
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from scipy.interpolate import interp1d
from sklearn.metrics import r2_score
from matplotlib.lines import Line2D
import os

# 设置字体为Times New Roman
mpl.rcParams['font.sans-serif'] = ['Times New Roman']  # Times New Roman字体
mpl.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方框的问题
# 统一图片保存目录
os.makedirs("shap_plots", exist_ok=True)

# 导入数据集
df = pd.read_csv("样本点1.csv", encoding='utf-8')
data = df.iloc[:, 1:-1]
target = df.iloc[:, -1]

# 切分训练集和测试集
train_x, test_x, train_y, test_y = train_test_split(data, target, test_size=0.2, random_state=50)

# xgboost模型初始化设置
dtrain = xgb.DMatrix(train_x, label=train_y)
dtest = xgb.DMatrix(test_x)
watchlist = [(dtrain, 'train')]

# booster参数设置
params = {'booster': 'gbtree',
          'objective': 'binary:logistic',
          'eval_metric': 'auc',
          'max_depth': 8,
          'lambda': 10,
          'subsample': 0.98,
          'colsample_bytree': 0.92,
          'min_child_weight': 3,
          'seed': 0,
          'nthread': 8,
          'gamma': 0.91,
          'n_estimators': 1288,
          'learning_rate': 0.06}

# 建模与预测
bst = xgb.train(params, dtrain, num_boost_round=100, evals=watchlist)
ypred = bst.predict(dtest)

# 设置阈值、评价指标
y_pred = (ypred >= 0.5) * 1
print('Precision: %.4f' % metrics.precision_score(test_y, y_pred))
print('Recall: %.4f' % metrics.recall_score(test_y, y_pred))
print('F1-score: %.4f' % metrics.f1_score(test_y, y_pred))
print('Accuracy: %.4f' % metrics.accuracy_score(test_y, y_pred))
print('AUC: %.4f' % metrics.roc_auc_score(test_y, ypred))
print('Kappa 系数：%.4f' % metrics.cohen_kappa_score(test_y, y_pred))
print('MCC（Matthews相关系数）：%.4f' % metrics.matthews_corrcoef(test_y, y_pred))

# SHAP解释
explainer = shap.TreeExplainer(bst)  # 创建SHAP解释器
shap_values = explainer.shap_values(test_x)  # 计算SHAP值
# 绘制SHAP值汇总图（保持原功能，同时优化保存格式为300dpi TIFF）
# 临时修改Matplotlib默认画布尺寸
plt.rcParams['figure.figsize'] = (12, 8)
shap.summary_plot(shap_values, test_x, feature_names=data.columns, show=False)
plt.xticks(fontsize=12, fontweight='bold')
plt.yticks(fontsize=12, fontweight='bold')
plt.savefig("shap_plots/full_dataset_summary.tiff", dpi=300, bbox_inches='tight', format='tiff')
plt.close()

# 计算每个特征的平均绝对SHAP值
mean_abs_shap = np.abs(shap_values).mean(axis=0)

# 创建DataFrame存储每个特征的平均绝对SHAP值
importance_df = pd.DataFrame({'Feature': data.columns, 'MeanAbsSHAP': mean_abs_shap})

# 按照平均绝对SHAP值降序排列
importance_df = importance_df.sort_values(by='MeanAbsSHAP', ascending=False)

# 绘制特征重要性图，基于平均绝对SHAP值
plt.figure(figsize=(10, 8))
bars = plt.barh(importance_df['Feature'], importance_df['MeanAbsSHAP'], color='skyblue')

# Add labels to each bar
for bar in bars:
    plt.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
             f'{bar.get_width():.4f}', va='center', ha='left', fontsize=12, fontweight='bold')

# Remove the top and right borders
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

# Set the tick marks and labels to bold（修正：先配置刻度参数，再单独设置标签字体粗细）
plt.tick_params(axis='both', which='major', labelsize=12, width=2)
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.xlabel('Mean Absolute SHAP Value', fontsize=16, fontweight='bold')
plt.title('Feature Importance Based on Mean Absolute SHAP Value', fontsize=20, fontweight='bold')
plt.gca().invert_yaxis()  # 反转Y轴，使得最重要的特征在上方
plt.savefig('XGBoost_importance_SHAP.png', dpi=300, bbox_inches='tight')  # 优化保存参数
plt.close()  # 关闭图形，避免内存占用

# 获取前4个重要特征
top_features = importance_df.head(4)['Feature'].values

# 绘制前4个特征的SHAP依赖图（完全对齐第一段代码样式，修正fontweight问题+调整图例样式）
for feature in top_features:
    # 获取特征的SHAP值和对应特征数据
    feature_idx = data.columns.get_loc(feature)
    y = shap_values[:, feature_idx]
    x = test_x[feature].values

    # 跳过无效数据（全NaN或特征值无波动）
    if np.all(np.isnan(y)) or np.std(x) < 1e-6:
        print(f"跳过无效特征：{feature}（数据无波动或全为NaN）")
        continue

    # LOWESS 拟合（平滑趋势线）
    z = sm.nonparametric.lowess(y, x, frac=0.3, return_sorted=True)
    x_sorted_raw, y_smoothed_raw = z[:, 0], z[:, 1]
    # 去重，避免插值报错
    x_sorted, idx = np.unique(x_sorted_raw, return_index=True)
    y_smoothed = y_smoothed_raw[idx]

    # 插值拟合，用于计算残差和置信区间
    f_fit = interp1d(x_sorted, y_smoothed, bounds_error=False, fill_value="extrapolate")
    residuals = y - f_fit(x)
    std_err = np.std(residuals)
    # 计算95%置信区间
    y_upper = y_smoothed + 1.96 * std_err
    y_lower = y_smoothed - 1.96 * std_err

    # 计算LOWESS拟合的R²值
    y_pred = f_fit(x)
    mask_valid = ~np.isnan(y_pred)
    r2 = r2_score(y[mask_valid], y_pred[mask_valid])

    # 彩色散点配置（基于特征值大小着色）
    norm = Normalize(vmin=np.min(x), vmax=np.max(x))
    cmap = cm.cool
    colors = cmap(norm(x))

    # 绘制图形
    fig, ax = plt.subplots(figsize=(8, 6))
    # 绘制散点图（SHAP值）
    ax.scatter(x, y, color=colors, alpha=0.6, label='SHAP values')
    # 绘制LOWESS平滑趋势线
    ax.plot(x_sorted, y_smoothed, color='darkred', linewidth=2, label='Trendline (LOWESS)')
    # 绘制95%置信区间填充
    ax.fill_between(x_sorted, y_lower, y_upper, color='lightcoral', alpha=0.3, label='95% CI (LOWESS)')

    # 添加颜色条
    smap = cm.ScalarMappable(cmap=cmap, norm=norm)
    smap.set_array(x)
    cbar = fig.colorbar(smap, ax=ax)
    cbar.set_label('Feature Value', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)
    # 单独设置颜色条刻度标签的字体粗细
    for label in cbar.ax.get_yticklabels():
        label.set_fontweight('bold')

    # -------------------------- 调整图例样式（核心修改部分） --------------------------
    # 自定义图例元素，匹配你上传的样式
    legend_elements = [
        # SHAP values：粉色点
        Line2D([0], [0], marker='o', color='w', label='SHAP values',
               markerfacecolor='pink', markersize=8),
        # Trendline (LOWESS)：红色线
        Line2D([0], [0], color='darkred', lw=2, label='Trendline (LOWESS)'),
        # 95% CI (LOWESS)：浅粉色填充
        Line2D([0], [0], color='lightcoral', lw=4, label='95% CI (LOWESS)'),
        # R²值
        Line2D([0], [0], color='none', label=f'$R^2_{{LOWESS}}$ = {r2:.2f}')
    ]
    # 设置图例位置和样式
    ax.legend(handles=legend_elements, fontsize=10, loc='center left',
              bbox_to_anchor=(1.05, -0.3), borderaxespad=0., frameon=True)
    # --------------------------------------------------------------------------------

    # 设置图形标签和样式
    ax.set_xlabel(feature, fontsize=14, fontweight='bold')
    ax.set_ylabel(f'SHAP Value for {feature}', fontsize=14, fontweight='bold')
    ax.set_title(f'SHAP Dependence Plot for {feature}', fontsize=16, fontweight='bold')

    # 修正核心：移除tick_params中的fontweight，单独设置刻度标签粗细
    ax.tick_params(axis='both', labelsize=12, width=1)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 保存图形（300dpi TIFF格式，对齐第一段代码）
    plt.tight_layout()
    save_path = f"shap_plots/SHAP_dependence_{feature}.tiff"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', format='tiff')
    plt.close()
    print(f"已保存 {feature} 的SHAP依赖图：{save_path}")

# 计算FPR, TPR以及阈值
fpr, tpr, thresholds = metrics.roc_curve(test_y, ypred)
roc_auc = metrics.auc(fpr, tpr)

# 绘制ROC曲线（优化中文显示，保持样式一致）
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.3f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')  # 改为英文，避免字体兼容问题
plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')  # 改为英文，避免字体兼容问题
plt.title('Receiver Operating Characteristic', fontsize=16, fontweight='bold')  # 改为英文
plt.legend(loc="lower right", fontsize=12)
# 修正：设置刻度标签粗细
plt.tick_params(axis='both', labelsize=12)
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')
plt.savefig('ROC_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# 计算不同阈值下的F1-score
thresholds = np.linspace(0, 1, 100)  # 设置不同的阈值
f1_scores = [metrics.f1_score(test_y, ypred >= threshold) for threshold in thresholds]  # 计算每个阈值下的F1-score

# 绘制F1-score曲线（优化样式）
plt.figure()
plt.plot(thresholds, f1_scores, color='blue', lw=2)
plt.xlabel('Threshold', fontsize=14, fontweight='bold')
plt.ylabel('F1-score', fontsize=14, fontweight='bold')
plt.title('F1-score vs Threshold', fontsize=16, fontweight='bold')
# 修正：设置刻度标签粗细
plt.tick_params(axis='both', labelsize=12)
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')
plt.savefig('F1_score_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# 将预测结果添加到测试集DataFrame中
test_result = pd.DataFrame({'test_y': test_y, 'prediction': ypred})
test_result = test_result.reset_index(drop=False)  # 添加输出序号
test_result.to_csv('22.csv', index=False)

# 输出预测结果
print("\n测试集预测结果（前5行）：")
print(test_result.head())

# 用所有样本（train_x + test_x）重新计算SHAP
full_data = pd.concat([train_x, test_x])
full_target = pd.concat([train_y, test_y])

# 重新建一个完整的DMatrix（仅用于预测，SHAP计算直接使用DataFrame）
dfull = xgb.DMatrix(full_data)

# 用explainer计算完整样本的SHAP值
shap_values_full = explainer.shap_values(full_data)

# 保存完整样本SHAP值
shap_df_full = pd.DataFrame(shap_values_full, columns=full_data.columns)
shap_df_full['sample_index'] = full_data.index.values
shap_df_full['true_label'] = full_target.values
shap_df_full.to_csv('full_samples_SHAP_values.csv', index=False)

print('\n全部样本（训练+测试）的SHAP值已保存到 full_samples_SHAP_values.csv')

# 加载新的CSV文件
new_df = pd.read_csv("栅格点5.csv", encoding='utf-8')

# 提取特征数据并进行预测
new_data = new_df.iloc[:, 1:]  # 调整列索引以匹配您的数据集结构
dnew = xgb.DMatrix(new_data)
ypred_new = bst.predict(dnew)

# 设置阈值、评价指标
new_y_pred = (ypred_new >= 0.5) * 1

# 将预测结果写入新的DataFrame并保存到文件
new_test_result = pd.DataFrame({'XGBprediction': ypred_new})
new_test_result = new_test_result.reset_index(drop=False)  # 添加输出序号
new_test_result.to_csv('textXGresult5.csv', index=False)

print('\n栅格点预测结果已保存到 textXGresult5.csv')