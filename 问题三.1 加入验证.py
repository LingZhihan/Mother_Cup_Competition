
import matplotlib
matplotlib.use('Agg')  # 非GUI后端，适合虚拟环境/无桌面环境，不影响绘图保存
import pandas as pd
import numpy as np
import warnings
from collections import defaultdict
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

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
# 效果参数（可调整用于敏感性分析）
BASE_DROP_RATE = 0.03  # 每级强度每月下降率
EXTRA_DROP_RATE = 0.01  # 每周额外1次的附加下降率
EFFECT_NOISE = 0.15  # 模拟验证中的效果变异系数


# ===================== 2. 约束与等级函数 =====================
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
    if age_group in [1, 2]:  # 40-59岁
        return 3
    elif age_group in [3, 4]:  # 60-79岁
        return 2
    else:  # 80-89岁
        return 1


def get_activity_limit(activity_score):
    """活动能力对运动强度的约束"""
    if activity_score < 40:
        return 1
    elif activity_score < 60:
        return 2
    else:
        return 3


# ===================== 3. 效果与成本计算 =====================
def calculate_phlegm_after_6months(p0, intensity, frequency,
                                   base_drop=BASE_DROP_RATE,
                                   extra_drop=EXTRA_DROP_RATE):
    """计算6个月干预后的痰湿积分（复利下降模型）"""
    base_drop_month = 0.0
    if frequency >= 5:
        base_drop_month = base_drop * intensity
        extra = frequency - 5
        base_drop_month += extra_drop * extra

    p6 = p0 * ((1 - base_drop_month) ** 6)
    return max(round(p6, 2), 0)


def calculate_total_cost(treatment_lv, intensity, frequency):
    """计算6个月总费用"""
    treatment = TREATMENT_COST[treatment_lv] * 6
    training = TRAINING_COST[intensity] * frequency * WEEKS
    return treatment + training


def calculate_drop_rate(p0, p6):
    """计算下降率"""
    if p0 <= 0:
        return 0
    return round((p0 - p6) / p0 * 100, 2)


# ===================== 4. 【新增】模拟验证函数 =====================
def simulate_intervention_effect(patient, scheme, n_simulations=1000, noise=EFFECT_NOISE):
    """
    蒙特卡洛模拟：考虑个体差异性的效果验证
    假设实际效果围绕理论值呈正态分布
    """
    p0 = patient['痰湿质']
    intensity = scheme['活动强度']
    frequency = scheme['训练频率(次/周)']

    # 理论下降率
    base_drop = 0.0
    if frequency >= 5:
        base_drop = BASE_DROP_RATE * intensity
        extra = frequency - 5
        base_drop += EXTRA_DROP_RATE * extra

    # 模拟n次，加入随机噪声
    final_scores = []
    for _ in range(n_simulations):
        # 实际下降率 = 理论下降率 × N(1, noise²)
        actual_drop = base_drop * np.random.normal(1, noise)
        actual_drop = max(0, min(actual_drop, 0.5))  # 限制在合理范围
        p6 = p0 * ((1 - actual_drop) ** 6)
        final_scores.append(max(p6, 0))

    final_scores = np.array(final_scores)

    # 计算达标概率（假设目标为下降50%或积分<50）
    target_score = min(p0 * 0.5, 50)
    success_rate = np.mean(final_scores <= target_score)

    return {
        '理论积分': scheme['6个月后痰湿积分'],
        '模拟期望积分': round(np.mean(final_scores), 2),
        '模拟标准差': round(np.std(final_scores), 2),
        '95%CI下限': round(np.percentile(final_scores, 2.5), 2),
        '95%CI上限': round(np.percentile(final_scores, 97.5), 2),
        '达标概率(%)': round(success_rate * 100, 1),
        '目标积分': round(target_score, 2)
    }


# ===================== 5. 【新增】成本-效果分析 =====================
def calculate_icer(baseline, new_scheme):
    """
    计算增量成本效果比 (ICER)
    即：每多获得1%的痰湿积分下降，需要增加多少成本
    """
    # 解析基线方案（最低成本方案：强度1，频率1）
    baseline_cost = new_scheme['6个月总成本']  # 实际计算时需要传入基线

    # 简化：以强度1频率1为基线
    baseline_p6 = new_scheme['初始痰湿积分'] * ((1 - 0.0) ** 6)  # 无效果
    baseline_drop = 0

    delta_cost = new_scheme['6个月总成本'] - 180  # 基线成本估算：30*6 + 3*1*24 = 180
    delta_effect = new_scheme['痰湿积分下降率数值'] - baseline_drop

    if delta_effect > 0:
        icer = delta_cost / delta_effect
    else:
        icer = np.inf

    return {
        'ICER(元/%)': round(icer, 2) if icer != np.inf else 'N/A',
        '增量成本': round(delta_cost, 2),
        '增量效果': round(delta_effect, 2),
        '成本效果比(总)': round(new_scheme['6个月总成本'] / max(new_scheme['痰湿积分下降率数值'], 0.01), 2)
    }


def get_pareto_solutions(all_solutions, patient_id):
    """
    获取帕累托最优解集（成本 vs 效果权衡）
    """
    # 过滤该患者的所有可行解
    patient_sols = [s for s in all_solutions if s['样本ID'] == patient_id]

    # 按成本排序
    patient_sols.sort(key=lambda x: x['6个月总成本'])

    pareto = []
    best_effect = -1

    for sol in patient_sols:
        if sol['痰湿积分下降率数值'] > best_effect:
            pareto.append(sol)
            best_effect = sol['痰湿积分下降率数值']

    return pareto


# ===================== 6. 【改进】多目标优化版本 =====================
def optimize_intervention_multiobj(patient, w_cost=0.3, w_effect=0.7):
    """
    多目标优化：同时考虑成本和效果
    目标函数 = w_effect * (效果得分) + w_cost * (成本得分)
    """
    p0 = patient['痰湿质']
    age_group = patient['年龄组']
    act_score = patient['活动量表总分（ADL总分+IADL总分）']

    treat_lv = get_treatment_level(p0)
    age_max = get_age_limit(age_group)
    act_max = get_activity_limit(act_score)
    max_intensity = min(age_max, act_max)

    solutions = []

    for intensity in range(1, max_intensity + 1):
        for freq in range(1, 11):
            cost = calculate_total_cost(treat_lv, intensity, freq)
            if cost > COST_LIMIT:
                continue

            p6 = calculate_phlegm_after_6months(p0, intensity, freq)
            drop_rate = calculate_drop_rate(p0, p6)

            # 归一化得分（越高越好）
            effect_score = drop_rate / 100  # 假设最大下降100%
            cost_score = 1 - (cost / COST_LIMIT)  # 成本越低越好

            # 加权综合得分
            composite_score = w_effect * effect_score + w_cost * cost_score

            sol = {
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
                '6个月总成本': round(cost, 2),
                '6个月后痰湿积分': round(p6, 2),
                '痰湿积分下降率': f'{drop_rate}%',
                '痰湿积分下降率数值': drop_rate,
                '综合得分': round(composite_score, 4),
                '效果得分': round(effect_score, 4),
                '成本得分': round(cost_score, 4),
                '强度约束': f'年龄上限{age_max}级，活动上限{act_max}级'
            }
            solutions.append(sol)

    # 按综合得分排序
    solutions.sort(key=lambda x: x['综合得分'], reverse=True)
    return solutions


# ===================== 7. 【保留】单目标优化（积分最小化） =====================
def optimize_intervention(patient):
    """单目标优化：最小化6个月后痰湿积分"""
    p0 = patient['痰湿质']
    age_group = patient['年龄组']
    act_score = patient['活动量表总分（ADL总分+IADL总分）']

    treat_lv = get_treatment_level(p0)
    age_max = get_age_limit(age_group)
    act_max = get_activity_limit(act_score)
    max_intensity = min(age_max, act_max)

    best_obj = float('inf')
    best_sol = None
    all_solutions = []

    for intensity in range(1, max_intensity + 1):
        for freq in range(1, 11):
            cost = calculate_total_cost(treat_lv, intensity, freq)
            if cost > COST_LIMIT:
                continue

            p6 = calculate_phlegm_after_6months(p0, intensity, freq)
            drop_rate = calculate_drop_rate(p0, p6)

            sol = {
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
                '6个月总成本': round(cost, 2),
                '6个月后痰湿积分': round(p6, 2),
                '痰湿积分下降率': f'{drop_rate}%',
                '痰湿积分下降率数值': drop_rate,
                '强度约束': f'年龄上限{age_max}级，活动上限{act_max}级'
            }
            all_solutions.append(sol)

            if p6 < best_obj:
                best_obj = p6
                best_sol = sol

    return best_sol, all_solutions


# ===================== 8. 【新增】决策树规则提取 =====================
def extract_decision_tree_rules(all_results, max_depth=4):
    """
    使用决策树自动提取"患者特征→最优方案"的显式规则
    """
    df = pd.DataFrame(all_results)

    # 特征工程
    X = df[['年龄组', '活动量表总分', '初始痰湿积分']].copy()

    # 目标：最优活动强度
    y_intensity = df['活动强度']

    # 训练决策树
    clf_intensity = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf_intensity.fit(X, y_intensity)

    # 提取规则
    feature_names = ['年龄组', '活动量表总分', '初始痰湿积分']
    rules_intensity = export_text(clf_intensity, feature_names=feature_names)

    # 预测频率（回归问题，简化为分类）
    y_freq = pd.cut(df['训练频率(次/周)'], bins=[0, 3, 6, 10], labels=['低', '中', '高'])
    le = LabelEncoder()
    y_freq_encoded = le.fit_transform(y_freq)

    clf_freq = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf_freq.fit(X, y_freq_encoded)
    rules_freq = export_text(clf_freq, feature_names=feature_names)

    # 特征重要性
    importance_df = pd.DataFrame({
        '特征': feature_names,
        '强度预测重要性': clf_intensity.feature_importances_,
        '频率预测重要性': clf_freq.feature_importances_
    })

    return {
        '强度规则': rules_intensity,
        '频率规则': rules_freq,
        '特征重要性': importance_df,
        '强度树': clf_intensity,
        '频率树': clf_freq
    }


# ===================== 9. 【新增】敏感性分析 =====================
def sensitivity_analysis(patient, param_name, param_values):
    """
    对关键参数进行敏感性分析
    """
    results = []
    base_sol, _ = optimize_intervention(patient)

    for val in param_values:
        if param_name == 'base_drop_rate':
            global BASE_DROP_RATE
            original = BASE_DROP_RATE
            BASE_DROP_RATE = val
            sol, _ = optimize_intervention(patient)
            BASE_DROP_RATE = original
        elif param_name == 'cost_limit':
            global COST_LIMIT
            original = COST_LIMIT
            COST_LIMIT = val
            sol, _ = optimize_intervention(patient)
            COST_LIMIT = original
        else:
            continue

        results.append({
            '参数值': val,
            '最优强度': sol['活动强度'],
            '最优频率': sol['训练频率(次/周)'],
            '总成本': sol['6个月总成本'],
            '6个月后积分': sol['6个月后痰湿积分'],
            '下降率': sol['痰湿积分下降率数值']
        })

    return pd.DataFrame(results)


# ===================== 10. 【改进】Excel多sheet输出 =====================
def save_comprehensive_results(results_dict, filename='问题3_综合分析结果.xlsx'):
    """
    将完整分析结果输出到Excel多sheet
    """
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:

        # Sheet 1: 最优方案汇总
        if 'optimal_solutions' in results_dict:
            df_opt = pd.DataFrame(results_dict['optimal_solutions'])
            # 展开详细信息
            display_cols = ['样本ID', '初始痰湿积分', '年龄组', '活动量表总分',
                            '调理分级', '调理方式', '活动强度', '单次时长',
                            '训练频率(次/周)', '每周总时长', '6个月总成本',
                            '6个月后痰湿积分', '痰湿积分下降率', '强度约束']
            df_opt[display_cols].to_excel(writer, sheet_name='1-最优干预方案', index=False)

        # Sheet 2: 模拟验证结果
        if 'simulation_results' in results_dict:
            df_sim = pd.DataFrame(results_dict['simulation_results'])
            df_sim.to_excel(writer, sheet_name='2-模拟验证结果', index=False)

        # Sheet 3: 成本-效果分析
        if 'cea_results' in results_dict:
            df_cea = pd.DataFrame(results_dict['cea_results'])
            df_cea.to_excel(writer, sheet_name='3-成本效果分析', index=False)

        # Sheet 4: 帕累托前沿
        if 'pareto_solutions' in results_dict:
            df_par = pd.DataFrame(results_dict['pareto_solutions'])
            df_par.to_excel(writer, sheet_name='4-帕累托最优解集', index=False)

        # Sheet 5: 决策树规则
        if 'tree_rules' in results_dict:
            rules = results_dict['tree_rules']
            # 规则文本
            rules_text = f"""
=== 活动强度预测规则 ===
{rules['强度规则']}

=== 训练频率预测规则 ===
{rules['频率规则']}
"""
            rules_df = pd.DataFrame({'规则文本': [rules_text]})
            rules_df.to_excel(writer, sheet_name='5-决策树规则', index=False)

            # 特征重要性
            rules['特征重要性'].to_excel(writer, sheet_name='5-特征重要性', index=False)

        # Sheet 6: 敏感性分析
        if 'sensitivity' in results_dict:
            for param_name, df_sens in results_dict['sensitivity'].items():
                # 缩短sheet名称
                short_name = f'6-敏感性_{param_name[:5]}'
                df_sens.to_excel(writer, sheet_name=short_name, index=False)

        # Sheet 7: 所有可行解（供参考）
        if 'all_solutions' in results_dict:
            df_all = pd.DataFrame(results_dict['all_solutions'])
            df_all.to_excel(writer, sheet_name='7-所有可行方案', index=False)

        # Sheet 8: 多目标优化对比
        if 'multiobj_comparison' in results_dict:
            df_multi = pd.DataFrame(results_dict['multiobj_comparison'])
            df_multi.to_excel(writer, sheet_name='8-多目标优化对比', index=False)

    print(f"\n✓ 综合分析结果已保存至: {filename}")
    print(f"  包含 {len(results_dict)} 个分析维度")
    return filename


# ===================== 11. 主程序执行 =====================
if __name__ == '__main__':

    # 读取数据
    df = pd.read_excel('附件1：样例数据.xlsx')

    # 筛选痰湿质人群（体质标签=5）
    phlegm_df = df[df['体质标签'] == 5].copy()
    print(f'痰湿质患者总数：{len(phlegm_df)}')

    # 初始化结果存储
    results_dict = {
        'optimal_solutions': [],
        'simulation_results': [],
        'cea_results': [],
        'pareto_solutions': [],
        'all_solutions': [],
        'multiobj_comparison': []
    }

    # 目标患者
    target_ids = [1, 2, 3]

    print("\n" + "=" * 80)
    print("开始为样本1、2、3生成最优干预方案及全面分析")
    print("=" * 80)

    for pid in target_ids:
        patient_row = df[df['样本ID'] == pid]
        if patient_row.empty:
            print(f'\n⚠ 样本{pid}不存在')
            continue

        patient = patient_row.iloc[0]
        if patient['体质标签'] != 5:
            print(f'\n⚠ 样本{pid}非痰湿质，跳过')
            continue

        print(f'\n{"=" * 60}')
        print(f'【样本{pid}】个性化干预方案分析')
        print(f'{"=" * 60}')

        # 患者基本信息
        print(f"初始痰湿积分: {patient['痰湿质']:.1f}")
        print(f"年龄组: {patient['年龄组']} (1=40-49, 2=50-59, 3=60-69, 4=70-79, 5=80-89)")
        print(f"活动量表总分: {patient['活动量表总分（ADL总分+IADL总分）']:.1f}")

        # ===== 单目标优化（原方法） =====
        best_sol, all_sols = optimize_intervention(patient)
        results_dict['optimal_solutions'].append(best_sol)
        results_dict['all_solutions'].extend(all_sols)

        print(f'\n>>> 单目标最优方案（痰湿积分最小化）')
        for k, v in best_sol.items():
            if k != '痰湿积分下降率数值':
                print(f'  {k}: {v}')

        # ===== 多目标优化对比 =====
        multi_sols = optimize_intervention_multiobj(patient, w_cost=0.3, w_effect=0.7)
        best_multi = multi_sols[0] if multi_sols else None

        if best_multi:
            print(f'\n>>> 多目标最优方案（效果70%+成本30%）')
            print(f'  综合得分: {best_multi["综合得分"]}')
            print(f'  活动强度: {best_multi["活动强度"]}, 频率: {best_multi["训练频率(次/周)"]}次/周')
            print(f'  总成本: {best_multi["6个月总成本"]}元, 6个月后积分: {best_multi["6个月后痰湿积分"]}')

            # 记录对比
            results_dict['multiobj_comparison'].append({
                '样本ID': pid,
                '单目标_强度': best_sol['活动强度'],
                '单目标_频率': best_sol['训练频率(次/周)'],
                '单目标_成本': best_sol['6个月总成本'],
                '单目标_6月后积分': best_sol['6个月后痰湿积分'],
                '多目标_强度': best_multi['活动强度'],
                '多目标_频率': best_multi['训练频率(次/周)'],
                '多目标_成本': best_multi['6个月总成本'],
                '多目标_6月后积分': best_multi['6个月后痰湿积分'],
                '多目标_综合得分': best_multi['综合得分']
            })

        # ===== 模拟验证 =====
        print(f'\n>>> 蒙特卡洛模拟验证（n=1000）')
        sim_result = simulate_intervention_effect(patient, best_sol, n_simulations=1000)
        sim_record = {
            '样本ID': pid,
            **sim_result
        }
        results_dict['simulation_results'].append(sim_record)

        print(f'  理论预期积分: {sim_result["理论积分"]}')
        print(f'  模拟期望积分: {sim_result["模拟期望积分"]} ± {sim_result["模拟标准差"]}')
        print(f'  95%置信区间: [{sim_result["95%CI下限"]}, {sim_result["95%CI上限"]}]')
        print(f'  达标概率(降至{sim_result["目标积分"]}以下): {sim_result["达标概率(%)"]}%')

        # ===== 成本-效果分析 =====
        print(f'\n>>> 成本-效果分析')
        cea_result = calculate_icer(None, best_sol)
        cea_record = {
            '样本ID': pid,
            '初始积分': best_sol['初始痰湿积分'],
            '6月后积分': best_sol['6个月后痰湿积分'],
            '下降率': best_sol['痰湿积分下降率数值'],
            '6个月总成本': best_sol['6个月总成本'],
            **cea_result
        }
        results_dict['cea_results'].append(cea_record)

        print(f'  增量成本效果比(ICER): {cea_result["ICER(元/%)"]}')
        print(f'  总成本效果比: {cea_result["成本效果比(总)"]}元/%')

        # ===== 帕累托前沿 =====
        pareto = get_pareto_solutions(all_sols, pid)
        print(f'\n>>> 帕累托最优解集（成本-效果权衡）共{len(pareto)}个方案')
        for i, p in enumerate(pareto[:3]):  # 显示前3个
            print(f'  方案{i + 1}: 成本{p["6个月总成本"]}元, 效果{p["痰湿积分下降率数值"]}%, '
                  f'强度{p["活动强度"]}级, 频率{p["训练频率(次/周)"]}次/周')

        results_dict['pareto_solutions'].extend(pareto)

        # ===== 敏感性分析 =====
        print(f'\n>>> 敏感性分析：效果参数变化')
        sens_df = sensitivity_analysis(patient, 'base_drop_rate', [0.02, 0.03, 0.04])
        print(sens_df.to_string(index=False))

        if 'sensitivity' not in results_dict:
            results_dict['sensitivity'] = {}
        results_dict['sensitivity'][f'样本{pid}_效果参数'] = sens_df

    # ===== 决策树规则提取（基于所有痰湿质患者） =====
    print(f'\n{"=" * 60}')
    print('【全局分析】基于所有痰湿质患者提取决策规则')
    print(f'{"=" * 60}')

    # 为所有痰湿质患者生成最优方案
    all_patient_solutions = []
    for _, pat in phlegm_df.iterrows():
        sol, _ = optimize_intervention(pat)
        all_patient_solutions.append(sol)

    tree_rules = extract_decision_tree_rules(all_patient_solutions, max_depth=4)
    results_dict['tree_rules'] = tree_rules

    print('\n>>> 决策树规则（活动强度预测）：')
    print(tree_rules['强度规则'])
    print('\n>>> 特征重要性：')
    print(tree_rules['特征重要性'].to_string(index=False))

    # ===== 保存完整结果到Excel =====
    output_file = save_comprehensive_results(results_dict,
                                             filename='问题3_综合分析结果.xlsx')

    # ===== 生成可视化 =====
    print(f'\n{"=" * 60}')
    print('生成可视化分析图表...')
    print(f'{"=" * 60}')

    # 创建综合分析图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 三个样本的方案对比
    ax1 = axes[0, 0]
    comp_data = results_dict['multiobj_comparison']
    if comp_data:
        comp_df = pd.DataFrame(comp_data)
        x = np.arange(len(comp_df))
        width = 0.35
        ax1.bar(x - width / 2, comp_df['单目标_成本'], width, label='单目标', color='steelblue')
        ax1.bar(x + width / 2, comp_df['多目标_成本'], width, label='多目标', color='coral')
        ax1.set_xlabel('样本ID')
        ax1.set_ylabel('总成本(元)')
        ax1.set_title('单目标 vs 多目标优化成本对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(comp_df['样本ID'])
        ax1.legend()

    # 2. 模拟验证分布（样本1）
    ax2 = axes[0, 1]
    if results_dict['simulation_results']:
        sim1 = results_dict['simulation_results'][0]
        # 生成模拟分布
        np.random.seed(42)
        # 重新生成模拟分布用于绘图
        p0 = results_dict['optimal_solutions'][0]['初始痰湿积分']
        intensity = results_dict['optimal_solutions'][0]['活动强度']
        frequency = results_dict['optimal_solutions'][0]['训练频率(次/周)']

        base_drop = 0.0
        if frequency >= 5:
            base_drop = BASE_DROP_RATE * intensity
            extra = frequency - 5
            base_drop += EXTRA_DROP_RATE * extra

        dist = []
        for _ in range(1000):
            actual_drop = base_drop * np.random.normal(1, EFFECT_NOISE)
            actual_drop = max(0, min(actual_drop, 0.5))
            p6 = p0 * ((1 - actual_drop) ** 6)
            dist.append(max(p6, 0))

        ax2.hist(dist, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(sim1['理论积分'], color='red', linestyle='--', label='理论值')
        ax2.axvline(sim1['目标积分'], color='blue', linestyle='--', label='目标值')
        ax2.set_xlabel('6个月后痰湿积分')
        ax2.set_ylabel('频数')
        ax2.set_title(f'样本1模拟验证分布(n=1000)')
        ax2.legend()

    # 3. 成本-效果散点图
    ax3 = axes[0, 2]
    cea_df = pd.DataFrame(results_dict['cea_results'])
    if not cea_df.empty:
        ax3.scatter(cea_df['下降率'], cea_df['6个月总成本'],
                    s=200, c=['red', 'blue', 'green'], alpha=0.7)
        for _, row in cea_df.iterrows():
            ax3.annotate(f"样本{int(row['样本ID'])}",
                         (row['下降率'], row['6个月总成本']),
                         xytext=(5, 5), textcoords='offset points')
        ax3.set_xlabel('痰湿积分下降率(%)')
        ax3.set_ylabel('总成本(元)')
        ax3.set_title('成本-效果分析')

    # 4. 帕累托前沿（样本1）
    ax4 = axes[1, 0]
    par1 = [p for p in results_dict['pareto_solutions'] if p['样本ID'] == 1]
    if par1:
        par_df = pd.DataFrame(par1)
        ax4.plot(par_df['6个月总成本'], par_df['痰湿积分下降率数值'],
                 'o-', color='purple', markersize=8)
        ax4.set_xlabel('总成本(元)')
        ax4.set_ylabel('下降率(%)')
        ax4.set_title('样本1帕累托前沿')

    # 5. 敏感性分析热图
    ax5 = axes[1, 1]
    if 'sensitivity' in results_dict and f'样本1_效果参数' in results_dict['sensitivity']:
        sens = results_dict['sensitivity'][f'样本1_效果参数']
        sns.heatmap(sens[['最优强度', '最优频率', '总成本', '6个月后积分']].T,
                    annot=True, fmt='.1f', cmap='RdYlGn', ax=ax5)
        ax5.set_title('样本1参数敏感性')

    # 6. 特征重要性
    ax6 = axes[1, 2]
    if 'tree_rules' in results_dict:
        imp = results_dict['tree_rules']['特征重要性']
        imp.set_index('特征').plot(kind='barh', ax=ax6)
        ax6.set_title('决策树特征重要性')

    plt.tight_layout()
    plt.savefig('问题3_综合分析图表.png', dpi=300, bbox_inches='tight')
    print('✓ 可视化图表已保存至: 问题3_综合分析图表.png')

    # 最终汇总输出
    print(f'\n{"=" * 80}')
    print('分析完成！输出文件汇总：')
    print(f'{"=" * 80}')
    print(f'1. Excel详细结果: {output_file}')
    print(f'2. 可视化图表: 问题3_综合分析图表.png')
    print(f'3. CSV格式方案: 问题3_最优干预方案.csv')

    # 同时保存简化版CSV
    if results_dict['optimal_solutions']:
        simple_df = pd.DataFrame(results_dict['optimal_solutions'])
        simple_df.to_csv('问题3_最优干预方案.csv', index=False, encoding='utf-8-sig')
