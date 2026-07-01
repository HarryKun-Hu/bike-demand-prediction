# ============================================================
# 文件名：predict_model.py
# 功能：构建共享单车需求预测模型（时间序列 + 机器学习）
# 作者：数据科学与大数据技术专业
# 说明：使用随机森林回归等模型预测共享单车每小时需求量
#       包含：特征工程、模型训练、评估、可视化预测结果
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os
import warnings
import time

# --- 机器学习相关库 ---
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             r2_score, mean_absolute_percentage_error)
import joblib  # 用于保存模型

# ============================================================
# 第一部分：环境配置
# ============================================================

# --- 设置风格（必须在字体设置之前！）---
sns.set_style("whitegrid")
warnings.filterwarnings('ignore')

# --- 解决中文乱码：必须在sns.set_style之后！---
import matplotlib.font_manager as fm

_font_candidates = [
    ('SimHei', 'C:/Windows/Fonts/simhei.ttf'),
    ('Microsoft YaHei', 'C:/Windows/Fonts/msyh.ttc'),
    ('SimSun', 'C:/Windows/Fonts/simsun.ttc'),
    ('KaiTi', 'C:/Windows/Fonts/kaiti.ttf'),
    ('FangSong', 'C:/Windows/Fonts/fangsong.ttf'),
    ('DengXian', 'C:/Windows/Fonts/dengxian.ttf'),
    ('Noto Sans SC', 'C:/Windows/Fonts/NotoSansSC-Regular.ttf'),
]

_font_loaded = False
_font_name = None

for _fname, _fpath in _font_candidates:
    if os.path.exists(_fpath):
        try:
            fm.fontManager.addfont(_fpath)
            _font_name = _fname
            _font_loaded = True
            break
        except Exception:
            continue

if _font_loaded and _font_name:
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [_font_name]
else:
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']

plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("🤖 共享单车需求预测模型系统")
print("=" * 60)

# ============================================================
# 第二部分：加载数据
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, 'bike_demand_data.csv')

if not os.path.exists(data_path):
    print("❌ 错误：找不到数据文件 bike_demand_data.csv")
    print("   请先运行 generate_data.py 生成数据！")
    exit(1)

print(f"\n📂 正在加载数据...")
df = pd.read_csv(data_path, encoding='utf-8-sig')
df['datetime'] = pd.to_datetime(df['datetime'])

print(f"✅ 数据加载成功！共 {len(df)} 条记录")

# ============================================================
# 第三部分：特征工程（核心步骤！）
# ============================================================

print(f"\n🔧 特征工程...")

# --- 3.1 时间特征增强 ---
# 添加更多时间维度特征，帮助模型理解时间模式
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)   # 小时的正弦编码
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)   # 小时的余弦编码
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)  # 月份的正弦编码
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)  # 月份的余弦编码
df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)  # 星期的正弦编码
df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)  # 星期的余弦编码

# --- 3.2 滞后特征（时间序列核心！） ---
# 用过去的需求量来预测未来的需求量
# 这是时间序列预测的关键技巧
print("   创建滞后特征（lag features）...")

# 过去1小时、2小时、3小时的需求量
for lag in [1, 2, 3, 6, 12, 24]:
    df[f'demand_lag_{lag}'] = df['demand'].shift(lag)

# 过去24小时的滚动统计量
df['demand_rolling_mean_24'] = df['demand'].rolling(window=24).mean()   # 24小时均值
df['demand_rolling_std_24'] = df['demand'].rolling(window=24).std()     # 24小时标准差
df['demand_rolling_max_24'] = df['demand'].rolling(window=24).max()     # 24小时最大值
df['demand_rolling_min_24'] = df['demand'].rolling(window=24).min()     # 24小时最小值

# 过去7天（168小时）的滚动均值
df['demand_rolling_mean_168'] = df['demand'].rolling(window=168).mean()

# --- 3.3 交互特征 ---
# 组合多个特征，捕捉非线性关系
df['temp_humidity'] = df['temperature'] * df['humidity']       # 温度×湿度
df['hour_is_weekend'] = df['hour'] * df['is_weekend']          # 小时×是否周末
df['temp_weather'] = df['temperature'] * df['weather_code']    # 温度×天气

# --- 3.4 删除因创建滞后特征而产生的空值 ---
# 前24行因为没有足够的历史数据，会产生NaN
df_clean = df.dropna().copy()
print(f"   特征工程后数据量：{len(df_clean)} 条（删除了 {len(df) - len(df_clean)} 条空值行）")

# ============================================================
# 第四部分：准备训练数据
# ============================================================

print(f"\n📐 准备训练数据...")

# --- 4.1 定义特征列和目标列 ---
# 选择所有可用的特征
feature_columns = [
    # 基础时间特征
    'hour', 'month', 'day', 'weekday', 'is_weekend', 'is_holiday', 'season',
    # 三角编码时间特征
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'weekday_sin', 'weekday_cos',
    # 天气特征
    'temperature', 'humidity', 'windspeed', 'weather_code',
    # 滞后特征（最重要的特征！）
    'demand_lag_1', 'demand_lag_2', 'demand_lag_3', 
    'demand_lag_6', 'demand_lag_12', 'demand_lag_24',
    # 滚动统计特征
    'demand_rolling_mean_24', 'demand_rolling_std_24',
    'demand_rolling_max_24', 'demand_rolling_min_24',
    'demand_rolling_mean_168',
    # 交互特征
    'temp_humidity', 'hour_is_weekend', 'temp_weather',
]

target_column = 'demand'  # 目标：预测需求量

X = df_clean[feature_columns].values  # 特征矩阵
y = df_clean[target_column].values     # 目标向量

print(f"   特征数量：{X.shape[1]} 个")
print(f"   样本数量：{X.shape[0]} 条")

# --- 4.2 划分训练集和测试集 ---
# 时间序列数据不能随机打乱！按时间顺序划分
# 前80%作为训练集，后20%作为测试集
split_index = int(len(X) * 0.8)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# 同时保存对应的日期信息（用于后续可视化）
dates_test = df_clean['datetime'].values[split_index:]

print(f"   训练集：{X_train.shape[0]} 条（前80%）")
print(f"   测试集：{X_test.shape[0]} 条（后20%）")

# --- 4.3 特征标准化 ---
# 对特征进行标准化，使不同量纲的特征具有可比性
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 在训练集上拟合
X_test_scaled = scaler.transform(X_test)         # 用同样的参数转换测试集

# ============================================================
# 第五部分：模型训练与评估
# ============================================================

print(f"\n🚀 开始训练模型...")
print("-" * 60)

# 定义要训练的模型
models = {
    '线性回归 (Linear Regression)': LinearRegression(),
    '岭回归 (Ridge Regression)': Ridge(alpha=1.0),
    '随机森林 (Random Forest)': RandomForestRegressor(
        n_estimators=100,       # 100棵树
        max_depth=15,           # 最大深度15
        min_samples_split=5,    # 最小分裂样本数
        min_samples_leaf=2,     # 最小叶子样本数
        random_state=42,        # 随机种子
        n_jobs=-1,              # 使用所有CPU核心
        verbose=0
    ),
    '梯度提升 (Gradient Boosting)': GradientBoostingRegressor(
        n_estimators=100,       # 100棵树
        max_depth=6,            # 最大深度6
        learning_rate=0.1,      # 学习率
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        verbose=0
    ),
}

# 存储所有模型的结果
results = {}
trained_models = {}

for name, model in models.items():
    print(f"\n📊 训练模型：{name}")
    start_time = time.time()
    
    # --- 训练模型 ---
    # 线性模型使用标准化数据，树模型使用原始数据
    if 'Random Forest' in name or 'Gradient Boosting' in name:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    
    train_time = time.time() - start_time
    
    # --- 计算评估指标 ---
    mse = mean_squared_error(y_test, y_pred)           # 均方误差
    rmse = np.sqrt(mse)                                 # 均方根误差
    mae = mean_absolute_error(y_test, y_pred)           # 平均绝对误差
    r2 = r2_score(y_test, y_pred)                       # R²决定系数
    
    # MAPE计算：过滤掉真实值为0的样本（避免除零错误）
    nonzero_mask = y_test > 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(np.abs((y_test[nonzero_mask] - y_pred[nonzero_mask]) 
                              / y_test[nonzero_mask])) * 100
    else:
        mape = 0.0
    
    # --- 保存结果 ---
    results[name] = {
        'MSE': mse, 'RMSE': rmse, 'MAE': mae, 
        'R²': r2, 'MAPE': mape, '训练时间': train_time,
        '预测值': y_pred
    }
    trained_models[name] = model
    
    # --- 输出评估结果 ---
    print(f"   ✅ 训练完成！耗时：{train_time:.2f} 秒")
    print(f"   📈 评估指标：")
    print(f"      R² 决定系数：  {r2:.4f}  （越接近1越好）")
    print(f"      RMSE 均方根误差：{rmse:.2f}  （越小越好）")
    print(f"      MAE  平均绝对误差：{mae:.2f}  （越小越好）")
    print(f"      MAPE 平均百分比误差：{mape:.2f}%  （越小越好）")

# ============================================================
# 第六部分：模型对比与最佳模型选择
# ============================================================

print(f"\n{'=' * 60}")
print(f"📊 模型对比总结")
print(f"{'=' * 60}")

# 创建对比表格
comparison_df = pd.DataFrame({
    name: {
        'R²': f"{res['R²']:.4f}",
        'RMSE': f"{res['RMSE']:.2f}",
        'MAE': f"{res['MAE']:.2f}",
        'MAPE(%)': f"{res['MAPE']:.2f}",
        '训练时间(s)': f"{res['训练时间']:.2f}"
    }
    for name, res in results.items()
}).T

print(f"\n{comparison_df.to_string()}")

# 选择最佳模型（以R²为标准）
best_model_name = max(results.keys(), key=lambda x: results[x]['R²'])
best_model = trained_models[best_model_name]
best_result = results[best_model_name]

print(f"\n🏆 最佳模型：{best_model_name}")
print(f"   R² = {best_result['R²']:.4f}，RMSE = {best_result['RMSE']:.2f}")

# ============================================================
# 第七部分：可视化预测结果（共4张图表）
# ============================================================

print(f"\n🎨 生成预测结果可视化图表...")

chart_dir = os.path.join(script_dir, 'charts')
os.makedirs(chart_dir, exist_ok=True)

# ----------------------------------------------------------
# 图表7：模型对比图
# ----------------------------------------------------------
print("   📈 图表7：模型性能对比...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

model_names_short = ['Linear\nRegression', 'Ridge\nRegression', 'Random\nForest', 'Gradient\nBoosting']
model_names_full = list(results.keys())

# R²对比
r2_values = [results[n]['R²'] for n in model_names_full]
colors_r2 = ['#4CAF50' if v == max(r2_values) else '#2196F3' for v in r2_values]
bars = axes[0].bar(model_names_short, r2_values, color=colors_r2, edgecolor='white', 
                   linewidth=1.5, alpha=0.85)
for bar, val in zip(bars, r2_values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0].set_ylabel('R² 决定系数', fontsize=12)
axes[0].set_title('模型 R² 对比（越高越好）', fontsize=14, fontweight='bold')
axes[0].set_ylim(0, max(r2_values) * 1.15)
axes[0].grid(True, alpha=0.3, axis='y')

# RMSE对比
rmse_values = [results[n]['RMSE'] for n in model_names_full]
colors_rmse = ['#4CAF50' if v == min(rmse_values) else '#FF5722' for v in rmse_values]
bars = axes[1].bar(model_names_short, rmse_values, color=colors_rmse, edgecolor='white',
                   linewidth=1.5, alpha=0.85)
for bar, val in zip(bars, rmse_values):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[1].set_ylabel('RMSE', fontsize=12)
axes[1].set_title('模型 RMSE 对比（越低越好）', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

# MAPE对比
mape_values = [results[n]['MAPE'] for n in model_names_full]
colors_mape = ['#4CAF50' if v == min(mape_values) else '#FF9800' for v in mape_values]
bars = axes[2].bar(model_names_short, mape_values, color=colors_mape, edgecolor='white',
                   linewidth=1.5, alpha=0.85)
for bar, val in zip(bars, mape_values):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.2,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[2].set_ylabel('MAPE (%)', fontsize=12)
axes[2].set_title('模型 MAPE 对比（越低越好）', fontsize=14, fontweight='bold')
axes[2].grid(True, alpha=0.3, axis='y')

plt.suptitle('四种预测模型性能对比', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart7_model_comparison.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart7_model_comparison.png")

# ----------------------------------------------------------
# 图表8：最佳模型预测结果对比（时间序列图）
# ----------------------------------------------------------
print("   📈 图表8：最佳模型预测结果对比...")

fig, axes = plt.subplots(2, 1, figsize=(16, 10))

y_pred_best = best_result['预测值']

# 上图：整体预测对比（取最后500个点展示）
n_show = min(500, len(y_test))
axes[0].plot(range(n_show), y_test[-n_show:], 
             linewidth=1.5, color='#2196F3', label='真实值', alpha=0.8)
axes[0].plot(range(n_show), y_pred_best[-n_show:], 
             linewidth=1.5, color='#FF5722', label='预测值', alpha=0.8)
axes[0].fill_between(range(n_show), y_test[-n_show:], y_pred_best[-n_show:],
                    alpha=0.15, color='gray', label='预测误差')
axes[0].set_xlabel('样本序号（最后500个测试样本）', fontsize=12)
axes[0].set_ylabel('需求量（辆）', fontsize=12)
axes[0].set_title(f'最佳模型（{best_model_name}）预测结果 vs 真实值', 
                  fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# 下图：散点图（真实值 vs 预测值）
axes[1].scatter(y_test, y_pred_best, alpha=0.3, s=10, color='#4CAF50', edgecolors='none')

# 添加完美预测线（对角线）
min_val = min(y_test.min(), y_pred_best.min())
max_val = max(y_test.max(), y_pred_best.max())
axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测线')

axes[1].set_xlabel('真实需求量（辆）', fontsize=12)
axes[1].set_ylabel('预测需求量（辆）', fontsize=12)
axes[1].set_title(f'真实值 vs 预测值散点图（R² = {best_result["R²"]:.4f}）', 
                  fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart8_prediction_result.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart8_prediction_result.png")

# ----------------------------------------------------------
# 图表9：特征重要性分析（仅树模型）
# ----------------------------------------------------------
print("   📈 图表9：特征重要性分析...")

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# 随机森林特征重要性
if hasattr(trained_models['随机森林 (Random Forest)'], 'feature_importances_'):
    rf_importance = trained_models['随机森林 (Random Forest)'].feature_importances_
    rf_indices = np.argsort(rf_importance)[-15:]  # 取最重要的15个特征
    
    axes[0].barh(range(len(rf_indices)), rf_importance[rf_indices], 
                color=plt.cm.viridis(np.linspace(0.3, 0.9, len(rf_indices))),
                edgecolor='white', linewidth=1, alpha=0.85)
    axes[0].set_yticks(range(len(rf_indices)))
    axes[0].set_yticklabels([feature_columns[i] for i in rf_indices], fontsize=10)
    axes[0].set_xlabel('重要性', fontsize=12)
    axes[0].set_title('随机森林 - Top 15 特征重要性', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')

# 梯度提升特征重要性
if hasattr(trained_models['梯度提升 (Gradient Boosting)'], 'feature_importances_'):
    gb_importance = trained_models['梯度提升 (Gradient Boosting)'].feature_importances_
    gb_indices = np.argsort(gb_importance)[-15:]
    
    axes[1].barh(range(len(gb_indices)), gb_importance[gb_indices],
                color=plt.cm.plasma(np.linspace(0.3, 0.9, len(gb_indices))),
                edgecolor='white', linewidth=1, alpha=0.85)
    axes[1].set_yticks(range(len(gb_indices)))
    axes[1].set_yticklabels([feature_columns[i] for i in gb_indices], fontsize=10)
    axes[1].set_xlabel('重要性', fontsize=12)
    axes[1].set_title('梯度提升 - Top 15 特征重要性', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart9_feature_importance.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart9_feature_importance.png")

# ----------------------------------------------------------
# 图表10：预测误差分析
# ----------------------------------------------------------
print("   📈 图表10：预测误差分析...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 计算误差
errors = y_test - y_pred_best

# 左图：误差分布直方图
axes[0].hist(errors, bins=50, color='#2196F3', edgecolor='white', 
            linewidth=0.5, alpha=0.85, density=True)

# 添加正态分布拟合曲线
from scipy import stats
mu, sigma = stats.norm.fit(errors)
x_norm = np.linspace(errors.min(), errors.max(), 100)
axes[0].plot(x_norm, stats.norm.pdf(x_norm, mu, sigma), 
            'r-', linewidth=2, label=f'正态拟合\nμ={mu:.2f}, σ={sigma:.2f}')

axes[0].axvline(x=0, color='black', linewidth=1, linestyle='--', alpha=0.5)
axes[0].set_xlabel('预测误差（真实值 - 预测值）', fontsize=12)
axes[0].set_ylabel('密度', fontsize=12)
axes[0].set_title('预测误差分布', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# 右图：各模型的预测误差箱线图
all_errors = {}
for name in model_names_full:
    all_errors[name.split('(')[0].strip()] = y_test - results[name]['预测值']

bp = axes[1].boxplot(all_errors.values(), labels=all_errors.keys(), 
                     patch_artist=True, showmeans=True)
colors_box = ['#2196F3', '#4CAF50', '#FF9800', '#FF5722']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

axes[1].axhline(y=0, color='black', linewidth=1, linestyle='--', alpha=0.5)
axes[1].set_ylabel('预测误差', fontsize=12)
axes[1].set_title('各模型预测误差对比', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart10_error_analysis.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart10_error_analysis.png")

# ============================================================
# 第八部分：保存模型
# ============================================================

print(f"\n💾 保存模型...")

model_dir = os.path.join(script_dir, 'models')
os.makedirs(model_dir, exist_ok=True)

# 保存最佳模型
model_path = os.path.join(model_dir, 'best_model.pkl')
joblib.dump(best_model, model_path)
print(f"   ✅ 最佳模型已保存至：{model_path}")

# 保存特征列表
feature_path = os.path.join(model_dir, 'feature_columns.pkl')
joblib.dump(feature_columns, feature_path)
print(f"   ✅ 特征列表已保存至：{feature_path}")

# 保存标准化器
scaler_path = os.path.join(model_dir, 'scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f"   ✅ 标准化器已保存至：{scaler_path}")

# ============================================================
# 第九部分：输出最终总结
# ============================================================

print(f"\n{'=' * 60}")
print(f"🎉 项目运行完成！最终总结")
print(f"{'=' * 60}")

print(f"""
📋 项目概述：
   项目名称：基于时间序列的共享单车需求预测系统
   数据规模：{len(df)} 条小时级记录（2年）
   特征数量：{len(feature_columns)} 个（含时间/天气/滞后/滚动统计特征）
   预测目标：每小时共享单车需求量

🏆 最佳模型：{best_model_name}

📊 核心评估指标：
   ┌─────────────────────────────────────────┐
   │  R² 决定系数：    {best_result['R²']:.4f}              │
   │  RMSE 均方根误差： {best_result['RMSE']:.2f}             │
   │  MAE  平均绝对误差：{best_result['MAE']:.2f}             │
   │  MAPE 百分比误差：  {best_result['MAPE']:.2f}%            │
   │  训练耗时：        {best_result['训练时间']:.2f} 秒            │
   └─────────────────────────────────────────┘

📁 输出文件列表：
   📊 数据文件：bike_demand_data.csv
   📈 可视化图表（共10张）：
      1. chart1_hourly_demand.png     - 24小时需求分布
      2. chart2_weather_impact.png    - 天气影响分析
      3. chart3_monthly_season.png    - 月份/季节影响
      4. chart4_weekday_impact.png    - 星期几影响
      5. chart5_correlation.png       - 特征相关性
      6. chart6_time_series.png       - 时间序列趋势
      7. chart7_model_comparison.png  - 模型性能对比
      8. chart8_prediction_result.png - 预测结果展示
      9. chart9_feature_importance.png- 特征重要性
      10.chart10_error_analysis.png   - 误差分析
   🤖 模型文件：
      models/best_model.pkl           - 最佳预测模型
      models/feature_columns.pkl      - 特征列表
      models/scaler.pkl               - 标准化器

🔑 关键技术点：
   1. 时间序列滞后特征（lag features）：利用历史需求预测未来
   2. 滚动统计特征：捕捉需求的短期和长期趋势
   3. 三角编码：将周期性时间特征编码为连续值
   4. 多模型对比：线性回归/岭回归/随机森林/梯度提升
   5. 时间序列划分：按时间顺序划分训练集和测试集

💡 实际应用价值：
   - 帮助共享单车企业优化车辆调度
   - 减少车辆堆积和供需不平衡
   - 提高用户骑行体验和企业运营效率
   - 为城市交通规划提供数据支撑
""")

print(f"📁 所有图表已保存至：{chart_dir}")
print(f"{'=' * 60}")
print(f"🎉 全部运行完毕！感谢使用！")
print(f"{'=' * 60}")
