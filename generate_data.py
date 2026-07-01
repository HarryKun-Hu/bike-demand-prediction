# ============================================================
# 文件名：generate_data.py
# 功能：自动生成模拟的共享单车时间序列数据集
# 作者：数据科学与大数据技术专业
# 说明：模拟真实城市共享单车的使用数据，包含日期、时段、
#       天气、温度、湿度、风速、是否节假日、星期几、需求量等字段
# ============================================================

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# ============================================================
# 第一部分：设置随机种子，保证每次运行生成的数据一致
# ============================================================
np.random.seed(42)  # 固定随机种子，方便复现结果

# ============================================================
# 第二部分：定义数据生成参数
# ============================================================

# 数据时间范围：2023年1月1日 ~ 2024年12月31日（共2年）
start_date = datetime(2023, 1, 1)
end_date = datetime(2024, 12, 31, 23, 0)  # 到最后一天的23点

# 生成每小时的时间序列（共 365*2*24 = 17520 条记录）
date_range = pd.date_range(start=start_date, end=end_date, freq='h')

print(f"📊 正在生成共享单车数据集...")
print(f"   时间范围：{start_date.strftime('%Y-%m-%d')} ~ {end_date.strftime('%Y-%m-%d')}")
print(f"   总记录数：{len(date_range)} 条")

# ============================================================
# 第三部分：生成基础特征
# ============================================================

# 创建DataFrame，以小时为索引
df = pd.DataFrame({'datetime': date_range})

# --- 3.1 提取时间特征 ---
df['year'] = df['datetime'].dt.year           # 年份
df['month'] = df['datetime'].dt.month         # 月份（1-12）
df['day'] = df['datetime'].dt.day             # 日期（1-31）
df['hour'] = df['datetime'].dt.hour           # 小时（0-23）
df['weekday'] = df['datetime'].dt.weekday     # 星期几（0=周一，6=周日）
df['is_weekend'] = (df['weekday'] >= 5).astype(int)  # 是否周末（1=周末，0=工作日）

# --- 3.2 生成节假日标记 ---
# 模拟中国法定节假日（简化版）
holidays = []
for year in [2023, 2024]:
    # 元旦
    holidays.extend(pd.date_range(f'{year}-01-01', periods=3).tolist())
    # 春节（假设1月底到2月初）
    holidays.extend(pd.date_range(f'{year}-01-25', periods=7).tolist())
    # 清明节
    holidays.extend(pd.date_range(f'{year}-04-05', periods=3).tolist())
    # 劳动节
    holidays.extend(pd.date_range(f'{year}-05-01', periods=5).tolist())
    # 端午节
    holidays.extend(pd.date_range(f'{year}-06-10', periods=3).tolist())
    # 中秋节+国庆节
    holidays.extend(pd.date_range(f'{year}-09-29', periods=8).tolist())

df['is_holiday'] = df['datetime'].dt.date.apply(
    lambda x: 1 if x in [h.date() for h in holidays] else 0
)

# --- 3.3 生成季节特征 ---
# 3-5月=春季(1)，6-8月=夏季(2)，9-11月=秋季(3)，12-2月=冬季(4)
df['season'] = df['month'].map({
    12: 4, 1: 4, 2: 4,   # 冬季
    3: 1, 4: 1, 5: 1,    # 春季
    6: 2, 7: 2, 8: 2,    # 夏季
    9: 3, 10: 3, 11: 3   # 秋季
})

# ============================================================
# 第四部分：生成天气特征
# ============================================================

# --- 4.1 生成温度（℃）：根据月份和时段变化 ---
# 基础温度随月份变化（模拟中国中部城市如信阳的气候）
base_temp_by_month = {
    1: 2, 2: 5, 3: 11, 4: 17, 5: 22, 6: 26,
    7: 29, 8: 28, 9: 23, 10: 17, 11: 10, 12: 4
}

# 温度 = 月基础温度 + 时段波动 + 随机噪声
df['temperature'] = df.apply(
    lambda row: base_temp_by_month[row['month']] 
    + 3 * np.sin((row['hour'] - 6) * np.pi / 12)  # 白天温度高，夜晚低
    + np.random.normal(0, 2),  # 随机噪声
    axis=1
).round(1)

# --- 4.2 生成湿度（%）：与温度负相关 ---
df['humidity'] = (70 - 0.5 * df['temperature'] + np.random.normal(0, 10)).clip(20, 100).round(1)

# --- 4.3 生成风速（m/s）：随机波动 ---
df['windspeed'] = np.abs(np.random.normal(3, 2, len(df))).clip(0, 15).round(1)

# --- 4.4 生成天气状况 ---
# 根据温度和湿度概率性生成天气
def generate_weather(row):
    """根据温度和湿度生成天气状况"""
    temp = row['temperature']
    humidity = row['humidity']
    
    # 湿度高+温度低 → 雨雪天气概率大
    rain_prob = min(0.6, humidity / 150)
    
    if humidity > 85 and temp < 0:
        return np.random.choice(['雪', '阴'], p=[0.6, 0.4])
    elif humidity > 80:
        return np.random.choice(['雨', '阴', '多云'], p=[0.4, 0.3, 0.3])
    elif humidity > 60:
        return np.random.choice(['多云', '阴', '晴'], p=[0.4, 0.3, 0.3])
    else:
        return np.random.choice(['晴', '多云'], p=[0.7, 0.3])

df['weather'] = df.apply(generate_weather, axis=1)

# --- 4.5 天气编码（用于后续建模）---
weather_map = {'晴': 1, '多云': 2, '阴': 3, '雨': 4, '雪': 5}
df['weather_code'] = df['weather'].map(weather_map)

# ============================================================
# 第五部分：生成需求量（核心！模拟真实使用模式）
# ============================================================

def generate_demand(row):
    """
    根据多种因素综合计算共享单车需求量
    
    影响因素：
    1. 时段（早晚高峰需求大）
    2. 工作日vs周末（模式不同）
    3. 天气（恶劣天气需求减少）
    4. 温度（极端温度影响出行）
    5. 季节（春秋需求高）
    6. 节假日（需求模式改变）
    """
    
    hour = row['hour']
    is_weekend = row['is_weekend']
    is_holiday = row['is_holiday']
    weather_code = row['weather_code']
    temp = row['temperature']
    season = row['season']
    month = row['month']
    
    # --- 基础需求量（按时段） ---
    if is_weekend or is_holiday:
        # 周末/节假日：上午10点到下午4点需求高，呈单峰分布
        base_demand = 80 * np.exp(-0.5 * ((hour - 14) / 4) ** 2)
    else:
        # 工作日：早晚双高峰（通勤模式）
        morning_peak = 120 * np.exp(-0.5 * ((hour - 8) / 1.5) ** 2)   # 早高峰8点
        evening_peak = 130 * np.exp(-0.5 * ((hour - 18) / 1.5) ** 2)  # 晚高峰18点
        base_demand = morning_peak + evening_peak + 20  # 基础通勤需求
    
    # --- 天气影响系数 ---
    weather_factor = {
        1: 1.0,    # 晴天：100%
        2: 0.9,    # 多云：90%
        3: 0.75,   # 阴天：75%
        4: 0.4,    # 雨天：40%
        5: 0.2     # 雪天：20%
    }
    
    # --- 温度影响系数（极端温度降低需求） ---
    if temp < 0:
        temp_factor = 0.5 + temp * 0.02  # 低温影响
    elif temp < 10:
        temp_factor = 0.7 + (temp - 0) * 0.03
    elif temp <= 28:
        temp_factor = 1.0  # 舒适温度
    else:
        temp_factor = 1.0 - (temp - 28) * 0.05  # 高温影响
    temp_factor = max(0.3, min(1.2, temp_factor))
    
    # --- 季节影响系数 ---
    season_factor = {1: 0.85, 2: 1.1, 3: 1.15, 4: 0.7}  # 春秋高，冬夏低
    
    # --- 月份影响系数（模拟开学季等） ---
    month_factor = {
        1: 0.7, 2: 0.6,   # 寒假
        3: 1.0, 4: 1.1, 5: 1.1,  # 春季回暖
        6: 1.0, 7: 0.8, 8: 0.7,  # 暑假（学生少）
        9: 1.2, 10: 1.1, 11: 1.0,  # 开学季
        12: 0.75  # 冬季
    }
    
    # --- 综合计算需求量 ---
    demand = (base_demand 
              * weather_factor.get(weather_code, 0.8)
              * temp_factor
              * season_factor.get(season, 1.0)
              * month_factor.get(month, 1.0))
    
    # --- 添加随机噪声（模拟真实数据的波动） ---
    noise = np.random.normal(0, demand * 0.15)  # 15%的随机波动
    demand = max(0, demand + noise)  # 需求量不能为负
    
    return round(demand)

print("   正在生成需求量数据（考虑时段/天气/温度/季节等因素）...")
df['demand'] = df.apply(generate_demand, axis=1)

# ============================================================
# 第六部分：数据整理和保存
# ============================================================

# 选择最终输出的列
output_columns = [
    'datetime', 'year', 'month', 'day', 'hour', 'weekday', 'is_weekend',
    'is_holiday', 'season', 'temperature', 'humidity', 'windspeed',
    'weather', 'weather_code', 'demand'
]

df = df[output_columns]

# 保存为CSV文件
output_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(output_dir, 'bike_demand_data.csv')
df.to_csv(output_path, index=False, encoding='utf-8-sig')

# ============================================================
# 第七部分：输出数据统计信息
# ============================================================
print(f"\n✅ 数据生成完成！")
print(f"   文件保存路径：{output_path}")
print(f"   总记录数：{len(df)} 条")
print(f"   时间范围：{df['datetime'].min()} ~ {df['datetime'].max()}")
print(f"\n📊 数据统计摘要：")
print(f"   平均每小时需求量：{df['demand'].mean():.1f} 辆")
print(f"   最大需求量：{df['demand'].max():.0f} 辆")
print(f"   最小需求量：{df['demand'].min():.0f} 辆")
print(f"   需求量标准差：{df['demand'].std():.1f}")
print(f"\n🌤️ 天气分布：")
print(df['weather'].value_counts().to_string())
print(f"\n📅 前10条数据预览：")
print(df.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("🎉 generate_data.py 运行完毕！")
print("   下一步请运行 data_analyze.py 进行数据分析和可视化")
print("=" * 60)
