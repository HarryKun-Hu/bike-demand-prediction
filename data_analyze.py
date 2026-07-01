# ============================================================
# 文件名：data_analyze.py
# 功能：数据预处理 + 可视化分析
# 作者：数据科学与大数据技术专业
# 说明：对共享单车数据进行探索性分析（EDA），包括：
#       1. 数据加载与预处理
#       2. 时段对需求的影响分析
#       3. 天气对需求的影响分析
#       4. 日期/月份对需求的影响分析
#       5. 生成专业可视化图表
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os
import warnings

# ============================================================
# 第一部分：环境配置（解决中文乱码问题）
# ============================================================

# --- 1.1 设置Seaborn风格（必须在字体设置之前！）---
sns.set_style("whitegrid")  # 白色网格背景，更专业
sns.set_palette("husl")     # 使用丰富的颜色方案

# --- 1.2 忽略警告信息 ---
warnings.filterwarnings('ignore')

# --- 1.3 解决Matplotlib中文显示问题（必须在sns.set_style之后！）---
# 方案：通过字体路径直接加载中文字体（最可靠的方式）
import matplotlib.font_manager as fm

# 候选字体文件路径（按优先级排列）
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
            print(f"   ✅ 成功加载字体：{_fname} ({_fpath})")
            break
        except Exception as e:
            continue

# 关键：必须在sns.set_style之后设置字体，否则会被覆盖
if _font_loaded and _font_name:
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [_font_name]
else:
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# --- 1.4 设置图表全局参数 ---
plt.rcParams['figure.dpi'] = 120          # 图表清晰度
plt.rcParams['savefig.dpi'] = 150         # 保存图片清晰度
plt.rcParams['figure.figsize'] = (12, 6)  # 默认图表大小

print("=" * 60)
print("📊 共享单车数据可视化分析系统")
print("=" * 60)

# ============================================================
# 第二部分：加载数据
# ============================================================

# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, 'bike_demand_data.csv')

# 检查数据文件是否存在
if not os.path.exists(data_path):
    print("❌ 错误：找不到数据文件 bike_demand_data.csv")
    print("   请先运行 generate_data.py 生成数据！")
    exit(1)

# 加载数据
print(f"\n📂 正在加载数据文件：{data_path}")
df = pd.read_csv(data_path, encoding='utf-8-sig')

# 将datetime列转换为日期时间格式
df['datetime'] = pd.to_datetime(df['datetime'])

print(f"✅ 数据加载成功！")
print(f"   数据维度：{df.shape[0]} 行 × {df.shape[1]} 列")
print(f"   时间范围：{df['datetime'].min()} ~ {df['datetime'].max()}")

# ============================================================
# 第三部分：数据预处理
# ============================================================

print(f"\n🔧 数据预处理...")

# --- 3.1 检查缺失值 ---
missing_values = df.isnull().sum()
if missing_values.sum() > 0:
    print(f"   发现缺失值，正在填充...")
    df = df.fillna(method='ffill')  # 用前一个值填充
else:
    print(f"   ✅ 无缺失值")

# --- 3.2 检查重复值 ---
duplicates = df.duplicated().sum()
if duplicates > 0:
    print(f"   发现 {duplicates} 条重复数据，正在删除...")
    df = df.drop_duplicates()
else:
    print(f"   ✅ 无重复数据")

# --- 3.3 添加额外特征 ---
df['date'] = df['datetime'].dt.date           # 日期
df['year_month'] = df['datetime'].dt.to_period('M')  # 年月

# --- 3.4 数据基本统计 ---
print(f"\n📊 需求量统计：")
print(f"   平均值：{df['demand'].mean():.1f} 辆/小时")
print(f"   中位数：{df['demand'].median():.1f} 辆/小时")
print(f"   标准差：{df['demand'].std():.1f}")
print(f"   最大值：{df['demand'].max():.0f} 辆/小时")
print(f"   最小值：{df['demand'].min():.0f} 辆/小时")

# ============================================================
# 第四部分：可视化分析（共6张图表）
# ============================================================

print(f"\n🎨 开始生成可视化图表...")

# 创建图表保存目录
chart_dir = os.path.join(script_dir, 'charts')
os.makedirs(chart_dir, exist_ok=True)

# ----------------------------------------------------------
# 图表1：24小时需求量分布（核心图表）
# ----------------------------------------------------------
print("   📈 图表1：24小时需求量分布...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 左图：工作日 vs 周末的24小时需求对比
hourly_weekday = df[df['is_weekend'] == 0].groupby('hour')['demand'].mean()
hourly_weekend = df[df['is_weekend'] == 1].groupby('hour')['demand'].mean()

axes[0].plot(hourly_weekday.index, hourly_weekday.values, 
             marker='o', linewidth=2.5, color='#2196F3', label='工作日', markersize=5)
axes[0].plot(hourly_weekend.index, hourly_weekend.values, 
             marker='s', linewidth=2.5, color='#FF5722', label='周末/节假日', markersize=5)
axes[0].fill_between(hourly_weekday.index, hourly_weekday.values, alpha=0.15, color='#2196F3')
axes[0].fill_between(hourly_weekend.index, hourly_weekend.values, alpha=0.15, color='#FF5722')

# 标注高峰时段
axes[0].axvspan(7, 9, alpha=0.1, color='red', label='早高峰')
axes[0].axvspan(17, 19, alpha=0.1, color='orange', label='晚高峰')

axes[0].set_xlabel('小时', fontsize=12)
axes[0].set_ylabel('平均需求量（辆）', fontsize=12)
axes[0].set_title('工作日 vs 周末：24小时需求量对比', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].set_xticks(range(0, 24))
axes[0].grid(True, alpha=0.3)

# 右图：24小时需求量箱线图
hourly_data = [df[df['hour'] == h]['demand'].values for h in range(24)]
bp = axes[1].boxplot(hourly_data, patch_artist=True, labels=range(24))

# 给箱线图上色
colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, 24))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

axes[1].set_xlabel('小时', fontsize=12)
axes[1].set_ylabel('需求量（辆）', fontsize=12)
axes[1].set_title('各时段需求量分布（箱线图）', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart1_hourly_demand.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart1_hourly_demand.png")

# ----------------------------------------------------------
# 图表2：天气对需求量的影响
# ----------------------------------------------------------
print("   📈 图表2：天气对需求量的影响...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 左图：不同天气的需求量对比（柱状图）
weather_order = ['晴', '多云', '阴', '雨', '雪']
weather_stats = df.groupby('weather')['demand'].agg(['mean', 'std']).reindex(weather_order)
weather_colors = ['#FFD700', '#87CEEB', '#708090', '#4169E1', '#FFFFFF']

bars = axes[0].bar(weather_stats.index, weather_stats['mean'], 
                   yerr=weather_stats['std'], capsize=5,
                   color=weather_colors, edgecolor='gray', linewidth=1.2, alpha=0.85)

# 在柱子上显示数值
for bar, val in zip(bars, weather_stats['mean']):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                f'{val:.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

axes[0].set_xlabel('天气状况', fontsize=12)
axes[0].set_ylabel('平均需求量（辆）', fontsize=12)
axes[0].set_title('不同天气条件下的平均需求量', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='y')

# 右图：温度与需求量的散点图（采样显示）
sample_df = df.sample(n=min(3000, len(df)), random_state=42)
scatter = axes[1].scatter(sample_df['temperature'], sample_df['demand'],
                         c=sample_df['weather_code'], cmap='RdYlBu_r',
                         alpha=0.4, s=15, edgecolors='none')
cbar = plt.colorbar(scatter, ax=axes[1])
cbar.set_label('天气编码（1=晴→5=雪）', fontsize=10)

# 添加趋势线
z = np.polyfit(sample_df['temperature'], sample_df['demand'], 2)
p = np.poly1d(z)
temp_range = np.linspace(df['temperature'].min(), df['temperature'].max(), 100)
axes[1].plot(temp_range, p(temp_range), 'r--', linewidth=2, label='趋势线')

axes[1].set_xlabel('温度（℃）', fontsize=12)
axes[1].set_ylabel('需求量（辆）', fontsize=12)
axes[1].set_title('温度与需求量的关系', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart2_weather_impact.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart2_weather_impact.png")

# ----------------------------------------------------------
# 图表3：月份和季节对需求量的影响
# ----------------------------------------------------------
print("   📈 图表3：月份和季节对需求量的影响...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 左图：月度需求趋势
monthly_demand = df.groupby('year_month')['demand'].mean()
monthly_x = range(len(monthly_demand))
monthly_y = monthly_demand.values

axes[0].plot(monthly_x, monthly_y, marker='o', linewidth=2.5, 
             color='#4CAF50', markersize=6, markerfacecolor='white', markeredgewidth=2)
axes[0].fill_between(monthly_x, monthly_y, alpha=0.2, color='#4CAF50')

# 添加趋势线
z = np.polyfit(monthly_x, monthly_y, 3)
p = np.poly1d(z)
axes[0].plot(monthly_x, p(monthly_x), 'r--', linewidth=1.5, alpha=0.7, label='趋势线')

axes[0].set_xlabel('月份', fontsize=12)
axes[0].set_ylabel('平均需求量（辆）', fontsize=12)
axes[0].set_title('月度平均需求量变化趋势', fontsize=14, fontweight='bold')
axes[0].set_xticks(monthly_x[::2])
axes[0].set_xticklabels([str(m) for m in monthly_demand.index[::2]], rotation=45, fontsize=9)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# 右图：季节需求对比（小提琴图）
season_names = {1: '春季', 2: '夏季', 3: '秋季', 4: '冬季'}
df['season_name'] = df['season'].map(season_names)

season_data = [df[df['season'] == s]['demand'].values for s in [1, 2, 3, 4]]
vp = axes[1].violinplot(season_data, positions=[1, 2, 3, 4], showmeans=True, showmedians=True)

season_colors = ['#90EE90', '#FF6347', '#FFA500', '#87CEEB']
for i, body in enumerate(vp['bodies']):
    body.set_facecolor(season_colors[i])
    body.set_alpha(0.7)

axes[1].set_xticks([1, 2, 3, 4])
axes[1].set_xticklabels(['春季', '夏季', '秋季', '冬季'], fontsize=12)
axes[1].set_xlabel('季节', fontsize=12)
axes[1].set_ylabel('需求量（辆）', fontsize=12)
axes[1].set_title('不同季节的需求量分布', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart3_monthly_season.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart3_monthly_season.png")

# ----------------------------------------------------------
# 图表4：星期几对需求量的影响
# ----------------------------------------------------------
print("   📈 图表4：星期几对需求量的影响...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 左图：星期几的平均需求量
weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
weekday_demand = df.groupby('weekday')['demand'].mean()

colors_weekday = ['#2196F3'] * 5 + ['#FF5722'] * 2  # 工作日蓝色，周末红色
bars = axes[0].bar(range(7), weekday_demand.values, color=colors_weekday, 
                   edgecolor='white', linewidth=1.5, alpha=0.85)

for bar, val in zip(bars, weekday_demand.values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{val:.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

axes[0].set_xticks(range(7))
axes[0].set_xticklabels(weekday_names, fontsize=12)
axes[0].set_ylabel('平均需求量（辆）', fontsize=12)
axes[0].set_title('星期几的平均需求量', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='y')

# 右图：工作日 vs 周末的热力图（小时 × 星期几）
heatmap_data = df.pivot_table(values='demand', index='weekday', columns='hour', aggfunc='mean')
heatmap_data.index = weekday_names

sns.heatmap(heatmap_data, cmap='YlOrRd', annot=False, fmt='.0f',
           ax=axes[1], linewidths=0.5, cbar_kws={'label': '需求量'})
axes[1].set_xlabel('小时', fontsize=12)
axes[1].set_ylabel('星期几', fontsize=12)
axes[1].set_title('需求量热力图（星期 × 小时）', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart4_weekday_impact.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart4_weekday_impact.png")

# ----------------------------------------------------------
# 图表5：特征相关性分析
# ----------------------------------------------------------
print("   📈 图表5：特征相关性分析...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 左图：数值特征相关性热力图
numeric_cols = ['hour', 'temperature', 'humidity', 'windspeed', 
                'weather_code', 'is_weekend', 'is_holiday', 'demand']
corr_matrix = df[numeric_cols].corr()

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # 上三角遮罩
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
           center=0, ax=axes[1], linewidths=0.5, 
           square=True, vmin=-1, vmax=1,
           cbar_kws={'label': '相关系数'})
axes[1].set_title('特征相关性热力图', fontsize=14, fontweight='bold')

# 右图：各特征与需求量的相关性排序
demand_corr = corr_matrix['demand'].drop('demand').sort_values()
colors_corr = ['#FF5722' if x < 0 else '#4CAF50' for x in demand_corr.values]

bars = axes[0].barh(range(len(demand_corr)), demand_corr.values, color=colors_corr, 
                    edgecolor='white', linewidth=1, alpha=0.85)
axes[0].set_yticks(range(len(demand_corr)))
axes[0].set_yticklabels(demand_corr.index, fontsize=11)
axes[0].set_xlabel('与需求量的相关系数', fontsize=12)
axes[0].set_title('各特征与需求量的相关性', fontsize=14, fontweight='bold')
axes[0].axvline(x=0, color='black', linewidth=0.8)
axes[0].grid(True, alpha=0.3, axis='x')

# 在条形上标注数值
for bar, val in zip(bars, demand_corr.values):
    x_pos = val + 0.01 if val >= 0 else val - 0.05
    axes[0].text(x_pos, bar.get_y() + bar.get_height()/2.,
                f'{val:.3f}', ha='left' if val >= 0 else 'right',
                va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart5_correlation.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart5_correlation.png")

# ----------------------------------------------------------
# 图表6：需求量时间序列趋势图
# ----------------------------------------------------------
print("   📈 图表6：需求量时间序列趋势图...")

fig, axes = plt.subplots(2, 1, figsize=(16, 10))

# 上图：每日需求量趋势
daily_demand = df.groupby('date')['demand'].mean()
daily_x = range(len(daily_demand))
daily_y = daily_demand.values

axes[0].plot(daily_x, daily_y, linewidth=0.8, color='#2196F3', alpha=0.7)

# 添加7天移动平均线
if len(daily_y) >= 7:
    moving_avg = pd.Series(daily_y).rolling(window=7).mean()
    axes[0].plot(daily_x, moving_avg, linewidth=2.5, color='#FF5722', 
                label='7天移动平均', alpha=0.9)

axes[0].set_xlabel('日期', fontsize=12)
axes[0].set_ylabel('日均需求量（辆）', fontsize=12)
axes[0].set_title('每日平均需求量趋势（含7天移动平均）', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# 设置x轴标签（每隔30天显示一个）
tick_positions = list(range(0, len(daily_demand), 30))
tick_labels = [str(daily_demand.index[i]) for i in tick_positions]
axes[0].set_xticks(tick_positions)
axes[0].set_xticklabels(tick_labels, rotation=45, fontsize=8)

# 下图：一周的小时级需求量（选取典型周）
# 选取2024年3月的第二周作为示例
sample_week_start = pd.Timestamp('2024-03-11')
sample_week_end = sample_week_start + pd.Timedelta(days=7)
sample_week = df[(df['datetime'] >= sample_week_start) & (df['datetime'] < sample_week_end)]

day_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
for i in range(7):
    day_start = sample_week_start + pd.Timedelta(days=i)
    day_end = day_start + pd.Timedelta(days=1)
    day_data = sample_week[(sample_week['datetime'] >= day_start) & 
                          (sample_week['datetime'] < day_end)]
    
    color = '#FF5722' if i >= 5 else '#2196F3'  # 周末红色，工作日蓝色
    axes[1].plot(day_data['hour'], day_data['demand'], 
                marker='o', linewidth=2, markersize=4, 
                color=color, label=day_names[i], alpha=0.8)

axes[1].set_xlabel('小时', fontsize=12)
axes[1].set_ylabel('需求量（辆）', fontsize=12)
axes[1].set_title('典型一周的小时级需求量变化（2024年3月第2周）', fontsize=14, fontweight='bold')
axes[1].set_xticks(range(24))
axes[1].legend(fontsize=10, ncol=4, loc='upper left')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(chart_dir, 'chart6_time_series.png'), bbox_inches='tight')
plt.close()
print("      ✅ 已保存：chart6_time_series.png")

# ============================================================
# 第五部分：输出分析总结
# ============================================================

print(f"\n{'=' * 60}")
print(f"📊 数据分析总结")
print(f"{'=' * 60}")

print(f"""
🔑 关键发现：

1. 【时段特征】
   - 工作日呈现明显的"早晚双高峰"模式（8点和18点）
   - 周末/节假日呈现"单峰"模式（10-16点需求最高）
   - 凌晨0-5点需求量最低

2. 【天气影响】
   - 晴天需求量最高（平均 {df[df['weather']=='晴']['demand'].mean():.0f} 辆/小时）
   - 雪天需求量最低（平均 {df[df['weather']=='雪']['demand'].mean():.0f} 辆/小时）
   - 温度在15-25℃时需求量最大

3. 【季节特征】
   - 春季和秋季需求量最高
   - 冬季需求量最低
   - 9月（开学季）需求量明显上升

4. 【星期特征】
   - 工作日平均需求量：{df[df['is_weekend']==0]['demand'].mean():.0f} 辆/小时
   - 周末平均需求量：{df[df['is_weekend']==1]['demand'].mean():.0f} 辆/小时

5. 【相关性分析】
   - 与需求量正相关最强的特征：温度、时段
   - 与需求量负相关最强的特征：天气编码（天气越差需求越低）、湿度
""")

print(f"📁 所有图表已保存至：{chart_dir}")
print(f"\n{'=' * 60}")
print(f"🎉 data_analyze.py 运行完毕！")
print(f"   下一步请运行 predict_model.py 构建预测模型")
print(f"{'=' * 60}")
