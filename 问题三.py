import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ===================== 1. 基础参数设置 =====================
# 每月调理成本（元/月）
TREATMENT_COST = {1: 30, 2: 80, 3: 130}
# 单次训练成本（元/次）
TRAINING_COST = {1: 3, 2: 5, 3: 8}
# 总干预周期：6个月 = 24周
WEEKS = 24
# 总成本上限
COST_LIMIT = 2000


# ===================== 2. 规则提取函数 =====================
def extract_rules(all_results):
    """从优化结果中总结人群干预规则"""
    df = pd.DataFrame(all_results)

    # 年龄组分段
    df['年龄区间'] = df['年龄组'].map({
        1: '40-49岁', 2: '50-59岁', 3: '60-69岁',
        4: '70-79岁', 5: '80-89岁'
    })

    # 活动能力分段
    df['活动能力'] = pd.cut(
        df['活动量表总分'],
        bins=[0, 40, 60, 100],
        labels=['低(<40)', '中(40-60)', '高(≥60)']
    )

    # 按人群特征聚合最优方案
    rules = df.groupby(['年龄区间', '活动能力', '初始痰湿积分'], dropna=False).agg({
        '活动强度': lambda x: x.mode()[0] if len(x.mode()) > 0 else np.nan,
        '训练频率': lambda x: x.mode()[0] if len(x.mode()) > 0 else np.nan,
        '6个月后痰湿积分': 'mean',
        '痰湿积分下降率': lambda x: x.mode()[0]
    }).reset_index()

    return rules


# ===================== 3. 干预等级与约束函数 =====================
def get_treatment_level(phlegm_score):
    """根据痰湿积分确定调理等级"""
    if 0 <= phlegm_score <= 58:
        return 1
    elif 59 <= phlegm_score <= 61:
        return 2
    else:
        return 3


def get_age_limit(age_group):
    """年龄对运动强度的约束"""
    if age_group in [1, 2]:
        return 3
    elif age_group in [3, 4]:
        return 2
    else:
        return 1


def get_activity_limit(activity_score):
    """活动能力对运动强度的约束"""
    if activity_score < 40:
        return 1
    elif activity_score < 60:
        return 2
    else:
        return 3


# ===================== 4. 效果与成本计算 =====================
def calculate_phlegm_after_6months(p0, intensity, frequency):
    """计算6个月干预后的痰湿积分（复利下降模型）"""
    base_drop = 0.0
    if frequency >= 5:
        base_drop = 0.03 * intensity
        extra = frequency - 5
        base_drop += 0.01 * extra

    p6 = p0 * ((1 - base_drop) ** 6)
    return max(round(p6, 2), 0)


def calculate_total_cost(treatment_lv, intensity, frequency):
    """计算6个月总费用"""
    treatment = TREATMENT_COST[treatment_lv] * 6
    training = TRAINING_COST[intensity] * frequency * WEEKS
    return treatment + training


# ===================== 5. 核心优化算法 =====================
def optimize_intervention(patient):
    """为单个患者搜索最优干预方案（成本约束下最小化痰湿积分）"""
    p0 = patient['痰湿质']
    age_group = patient['年龄组']
    act_score = patient['活动量表总分（ADL总分+IADL总分）']

    # 确定调理等级
    treat_lv = get_treatment_level(p0)

    # 运动强度上限（年龄+活动能力双重约束）
    age_max = get_age_limit(age_group)
    act_max = get_activity_limit(act_score)
    max_intensity = min(age_max, act_max)

    best_obj = float('inf')
    best_sol = None

    # 枚举所有可行方案
    for intensity in range(1, max_intensity + 1):
        for freq in range(1, 11):
            cost = calculate_total_cost(treat_lv, intensity, freq)
            if cost > COST_LIMIT:
                continue

            p6 = calculate_phlegm_after_6months(p0, intensity, freq)
            # 优化目标：最小化6个月痰湿积分
            if p6 < best_obj:
                best_obj = p6
                best_sol = {
                    '样本ID': patient['样本ID'],
                    '初始痰湿积分': round(p0, 2),
                    '年龄组': age_group,
                    '活动量表总分': round(act_score, 2),
                    '调理分级': treat_lv,
                    '调理方式': ['基础调理', '中度调理', '强化调理'][treat_lv - 1],
                    '活动强度': intensity,
                    '单次时长': f'{10 * intensity}分钟',
                    '训练频率(次/周)': freq,
                    '每周总时长': f'{10 * intensity * freq}分钟',
                    '6个月总成本(元)': round(cost, 2),
                    '6个月后痰湿积分': round(p6, 2),
                    '痰湿积分下降率': f'{round((p0 - p6) / p0 * 100, 1)}%',
                    '强度约束': f'年龄上限{age_max}级，活动上限{act_max}级'
                }

    return best_sol


# ===================== 6. 主程序执行 =====================
if __name__ == '__main__':
    # 读取数据
    df = pd.read_excel('附件1：样例数据.xlsx')

    # 筛选痰湿质人群（体质标签=5）
    phlegm_df = df[df['体质标签'] == 5].copy()
    print(f'痰湿质患者总数：{len(phlegm_df)}')

    # 对样本1、2、3进行个性化优化
    target_ids = [1, 2, 3]
    result_list = []

    for pid in target_ids:
        patient_row = df[df['样本ID'] == pid]
        if patient_row.empty:
            print(f'\n样本{pid}不存在')
            continue

        patient = patient_row.iloc[0]
        if patient['体质标签'] != 5:
            print(f'\n样本{pid}非痰湿质，跳过')
            continue

        print(f'\n==================== 样本{pid} 最优干预方案 ====================')
        sol = optimize_intervention(patient)
        result_list.append(sol)

        # 打印方案
        for k, v in sol.items():
            print(f'{k}：{v}')

    # 汇总输出
    if result_list:
        result_df = pd.DataFrame(result_list)
        print('\n==================== 方案汇总表 ====================')
        print(result_df[['样本ID', '调理分级', '活动强度', '训练频率(次/周)',
                         '6个月总成本(元)', '6个月后痰湿积分', '痰湿积分下降率']].to_string(index=False))

        # 保存结果
        result_df.to_csv('问题3_最优干预方案.csv', index=False, encoding='utf-8-sig')
        print('\n结果已保存至：问题3_最优干预方案.csv')