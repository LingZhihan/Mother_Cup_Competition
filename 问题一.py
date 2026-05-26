import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE  # 新增
from collections import Counter  # 新增
import warnings

import matplotlib
matplotlib.use('TkAgg')  # 或 'Agg'（无图形界面，仅保存图片时用）
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 新增：SMOTE平衡函数 ====================

def apply_smote(X, y, random_state=42):
    """
    应用SMOTE平衡数据集
    返回平衡后的X_resampled, y_resampled
    """
    print(f"\nSMOTE前类别分布: {Counter(y)}")

    # 检查样本数是否足够
    min_class_count = min(Counter(y).values())
    k_neighbors = min(5, min_class_count - 1) if min_class_count > 1 else 1

    if k_neighbors < 1:
        print(f"警告: 少数类样本过少({min_class_count})，跳过SMOTE")
        return X, y

    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    X_resampled, y_resampled = smote.fit_resample(X, y)

    print(f"SMOTE后类别分布: {Counter(y_resampled)}")
    print(f"样本数: {len(X)} → {len(X_resampled)}")

    return X_resampled, y_resampled


# ==================== 1. 数据读取与预处理 ====================

def load_and_preprocess_data(filepath):
    """读取并预处理数据"""
    df = pd.read_excel(filepath)

    # 定义指标分组
    blood_indicators = ['HDL-C（高密度脂蛋白）', 'LDL-C（低密度脂蛋白）',
                        'TG（甘油三酯）', 'TC（总胆固醇）', '空腹血糖', '血尿酸', 'BMI']

    activity_indicators = ['ADL总分', 'IADL总分', '活动量表总分（ADL总分+IADL总分）',
                           'ADL用厕', 'ADL吃饭', 'ADL步行', 'ADL穿衣', 'ADL洗澡',
                           'IADL购物', 'IADL做饭', 'IADL理财', 'IADL交通', 'IADL服药']

    constitution_indicators = ['平和质', '气虚质', '阳虚质', '阴虚质', '痰湿质',
                               '湿热质', '血瘀质', '气郁质', '特禀质']

    target_indicators = ['高血脂症二分类标签', '血脂异常分型标签（确诊病例）']

    return df, blood_indicators, activity_indicators, constitution_indicators, target_indicators


# ==================== 2. 描述性统计分析 ====================

def descriptive_analysis(df, indicators, target_col='高血脂症二分类标签'):
    """描述性统计：比较患病组与未患病组的指标差异"""

    results = []
    disease_group = df[df[target_col] == 1]
    normal_group = df[df[target_col] == 0]

    print(f"患病组样本数: {len(disease_group)}")
    print(f"正常组样本数: {len(normal_group)}")

    for indicator in indicators:
        if indicator not in df.columns:
            continue

        # 计算统计量
        disease_mean = disease_group[indicator].mean()
        normal_mean = normal_group[indicator].mean()
        disease_std = disease_group[indicator].std()
        normal_std = normal_group[indicator].std()

        # t检验
        t_stat, p_value = stats.ttest_ind(disease_group[indicator].dropna(),
                                          normal_group[indicator].dropna())

        # 效应量 (Cohen's d)
        pooled_std = np.sqrt(((len(disease_group) - 1) * disease_std ** 2 +
                              (len(normal_group) - 1) * normal_std ** 2) /
                             (len(disease_group) + len(normal_group) - 2))
        cohens_d = (disease_mean - normal_mean) / pooled_std if pooled_std > 0 else 0

        results.append({
            '指标': indicator,
            '患病组均值': round(disease_mean, 3),
            '患病组标准差': round(disease_std, 3),
            '正常组均值': round(normal_mean, 3),
            '正常组标准差': round(normal_std, 3),
            '均值差': round(disease_mean - normal_mean, 3),
            't统计量': round(t_stat, 3),
            'p值': round(p_value, 4),
            '显著性': '***' if p_value < 0.001 else ('**' if p_value < 0.01 else ('*' if p_value < 0.05 else 'NS')),
            'Cohen_d': round(cohens_d, 3),
            '效应量解释': '大' if abs(cohens_d) > 0.8 else ('小' if abs(cohens_d) < 0.2 else '中')
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values('p值')

    print("\n描述性统计结果（按p值排序）：")
    print(result_df.to_string())

    return result_df


# ==================== 3. 相关性分析 ====================

def correlation_analysis(df, indicators, target_cols):
    """相关性分析"""

    all_indicators = indicators.copy()
    all_indicators.extend(target_cols)

    # 筛选存在的列
    existing_cols = [c for c in all_indicators if c in df.columns]

    # 计算相关系数矩阵
    corr_matrix = df[existing_cols].corr()

    # 提取与目标变量的相关性
    target_corrs = {}
    for target in target_cols:
        if target in corr_matrix.columns:
            target_corrs[target] = corr_matrix[target].drop(target).sort_values(key=abs, ascending=False)

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 热力图
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
                fmt='.2f', ax=axes[0], square=True)
    axes[0].set_title('指标相关性热力图')

    # 与高血脂的相关性条形图
    if '高血脂症二分类标签' in target_corrs:
        target_corrs['高血脂症二分类标签'].plot(kind='barh', ax=axes[1], color='steelblue')
        axes[1].set_title('各指标与高血脂症的相关性')
        axes[1].set_xlabel('相关系数')

    plt.tight_layout()
    plt.savefig('问题1_相关性分析.png', dpi=300, bbox_inches='tight')
    # plt.show()

    return target_corrs


# ==================== 4. 特征重要性分析（随机森林） ====================
# 【修改】添加SMOTE平衡

def feature_importance_analysis(df, feature_cols, target_col='高血脂症二分类标签'):
    """使用随机森林评估特征重要性（SMOTE平衡后）"""

    # 准备数据
    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[target_col]

    # 【新增】应用SMOTE平衡数据集
    X_resampled, y_resampled = apply_smote(X, y, random_state=42)

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_resampled)  # 【修改】使用平衡后的数据

    # 训练随机森林
    rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                min_samples_split=5, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y_resampled)  # 【修改】使用平衡后的标签

    # 获取重要性
    importance_df = pd.DataFrame({
        '指标': feature_cols,
        '重要性': rf.feature_importances_
    }).sort_values('重要性', ascending=False)

    # 可视化
    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df.head(15), y='指标', x='重要性', palette='viridis')
    plt.title('随机森林特征重要性（Top 15）【SMOTE平衡后】')  # 【修改】标题标注
    plt.xlabel('重要性得分')
    plt.tight_layout()
    plt.savefig('问题1_特征重要性_SMOTE.png', dpi=300, bbox_inches='tight')  # 【修改】文件名
    # plt.show()

    print("\n随机森林特征重要性（Top 10）【SMOTE平衡后】：")  # 【修改】打印标注
    print(importance_df.head(10).to_string())

    return importance_df, rf


# ==================== 5. 九种体质贡献度分析 ====================
# 【修改】添加SMOTE平衡

def constitution_contribution_analysis(df, constitution_cols, target_col='高血脂症二分类标签'):
    """分析九种体质对高血脂发病的贡献度（SMOTE平衡后）"""

    results = []

    # 方法1：单体质逻辑回归（OR值）【SMOTE平衡】
    print("\n" + "=" * 60)
    print("方法1：SMOTE平衡后的单因素逻辑回归（OR值）")  # 【修改】标题标注
    print("=" * 60)

    for const in constitution_cols:
        if const not in df.columns:
            continue

        X = df[[const]].fillna(df[const].median())
        y = df[target_col]

        # 【新增】应用SMOTE
        X_resampled, y_resampled = apply_smote(X, y, random_state=42)

        # 逻辑回归
        lr = LogisticRegression(solver='lbfgs', max_iter=1000)  # 【修改】增加迭代次数
        lr.fit(X_resampled, y_resampled)  # 【修改】使用平衡后的数据

        # 计算OR值
        coef = lr.coef_[0][0]
        or_value = np.exp(coef)

        # 计算该体质的均值在患病/未患病组的差异（使用原始数据保持可解释性）
        disease_mean = df[df[target_col] == 1][const].mean()
        normal_mean = df[df[target_col] == 0][const].mean()

        results.append({
            '体质类型': const,
            '患病组平均积分': round(disease_mean, 2),
            '正常组平均积分': round(normal_mean, 2),
            '积分差异': round(disease_mean - normal_mean, 2),
            '回归系数': round(coef, 4),
            'OR值': round(or_value, 4),
            'OR解释': f'积分每+10，发病 odds {"增加" if or_value > 1 else "减少"} {abs(or_value - 1) * 100:.1f}%' if or_value != 1 else '无影响'
        })

    or_df = pd.DataFrame(results).sort_values('OR值', ascending=False)
    print(or_df.to_string())

    # 方法2：多体质联合分析【SMOTE平衡】
    print("\n" + "=" * 60)
    print("方法2：SMOTE平衡后的多体质联合随机森林重要性")  # 【修改】标题标注
    print("=" * 60)

    X = df[constitution_cols].fillna(df[constitution_cols].median())
    y = df[target_col]

    # 【新增】应用SMOTE
    X_resampled, y_resampled = apply_smote(X, y, random_state=42)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_resampled, y_resampled)  # 【修改】使用平衡后的数据

    multi_importance = pd.DataFrame({
        '体质类型': constitution_cols,
        '重要性': rf.feature_importances_
    }).sort_values('重要性', ascending=False)

    print(multi_importance.to_string())

    # 【新增】交叉验证评估
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(rf, X_resampled, y_resampled, cv=5, scoring='f1')
    print(f"\nSMOTE后5折交叉验证F1: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # OR值
    colors = ['red' if x > 1 else 'green' for x in or_df['OR值']]
    axes[0].barh(or_df['体质类型'], or_df['OR值'], color=colors)
    axes[0].axvline(x=1, color='black', linestyle='--', label='OR=1')
    axes[0].set_xlabel('OR值')
    axes[0].set_title('SMOTE后单体质OR值（>1表示风险因素）')  # 【修改】标题
    axes[0].legend()

    # 重要性
    axes[1].barh(multi_importance['体质类型'], multi_importance['重要性'], color='steelblue')
    axes[1].set_xlabel('重要性得分')
    axes[1].set_title('SMOTE后多体质联合重要性')  # 【修改】标题

    plt.tight_layout()
    plt.savefig('问题1_体质贡献度_SMOTE.png', dpi=300, bbox_inches='tight')  # 【修改】文件名
    # plt.show()

    # 综合贡献度评分
    or_df['OR排名'] = or_df['OR值'].rank(ascending=False)
    multi_importance['重要性排名'] = multi_importance['重要性'].rank(ascending=False)

    combined = or_df.merge(multi_importance, on='体质类型')
    combined['综合排名'] = (combined['OR排名'] + combined['重要性排名']) / 2
    combined['综合贡献度'] = combined['综合排名'].rank()

    print("\n" + "=" * 60)
    print("九种体质综合贡献度排名【SMOTE平衡后】")  # 【修改】标题标注
    print("=" * 60)
    print(combined[['体质类型', 'OR值', '重要性', '综合贡献度']].sort_values('综合贡献度').to_string())

    return or_df, multi_importance, combined


# ==================== 6. 痰湿质严重程度表征指标筛选 ====================
# 【修改】添加SMOTE平衡

def phlegm_severity_indicators(df, blood_indicators, activity_indicators):
    """筛选能有效表征痰湿质严重程度的指标（SMOTE平衡后）"""

    print("\n" + "=" * 60)
    print("痰湿质严重程度表征指标筛选【SMOTE平衡后】")  # 【修改】标题
    print("=" * 60)

    # 以痰湿质积分为目标，其他指标为特征
    target = '痰湿质'
    features = [c for c in blood_indicators + activity_indicators if c in df.columns]

    X = df[features].fillna(df[features].median())
    y = df[target]

    # 【新增】应用SMOTE（将回归问题转为分类：高痰湿 vs 低痰湿）
    # 将痰湿质积分二分类：>=60为高，<60为低
    y_binary = (y >= 60).astype(int)
    print(f"\n痰湿质分级: <60分共{(y_binary == 0).sum()}人, >=60分共{(y_binary == 1).sum()}人")

    X_resampled, y_resampled = apply_smote(X, y_binary, random_state=42)

    # 方法1：相关性（使用原始数据，保持可解释性）
    correlations = X.corrwith(y).abs().sort_values(ascending=False)

    # 方法2：互信息（使用SMOTE后的数据）
    mi_scores = mutual_info_classif(X_resampled, y_resampled, random_state=42)  # 【修改】使用分类版本
    mi_df = pd.DataFrame({'指标': features, '互信息': mi_scores}).sort_values('互信息', ascending=False)

    # 方法3：随机森林分类重要性（使用SMOTE后的数据）
    rf = RandomForestClassifier(n_estimators=200, random_state=42)  # 【修改】改为分类器
    rf.fit(X_resampled, y_resampled)  # 【修改】使用SMOTE后的数据
    rf_df = pd.DataFrame({'指标': features, '重要性': rf.feature_importances_}).sort_values('重要性', ascending=False)

    # 综合
    corr_df = pd.DataFrame({'指标': correlations.index, '相关系数': correlations.values})
    combined = corr_df.merge(mi_df, on='指标').merge(rf_df, on='指标')
    combined['综合得分'] = (combined['相关系数'].rank(ascending=False) +
                        combined['互信息'].rank(ascending=False) +
                        combined['重要性'].rank(ascending=False)) / 3

    combined = combined.sort_values('综合得分')

    print("\nTop 10 痰湿质严重程度表征指标【SMOTE平衡后】：")  # 【修改】标注
    print(combined.head(10).to_string())

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    combined.head(10).plot(x='指标', y='相关系数', kind='barh', ax=axes[0], color='coral')
    axes[0].set_title('与痰湿质积分的相关性')

    mi_df.head(10).plot(x='指标', y='互信息', kind='barh', ax=axes[1], color='lightgreen')
    axes[1].set_title('SMOTE后互信息得分')  # 【修改】标题

    rf_df.head(10).plot(x='指标', y='重要性', kind='barh', ax=axes[2], color='skyblue')
    axes[2].set_title('SMOTE后随机森林重要性')  # 【修改】标题

    plt.tight_layout()
    plt.savefig('问题1_痰湿质表征指标_SMOTE.png', dpi=300, bbox_inches='tight')  # 【修改】文件名
    # plt.show()

    return combined


# ==================== 主程序 ====================

if __name__ == "__main__":
    # 读取数据
    df, blood_indicators, activity_indicators, constitution_indicators, target_indicators = \
        load_and_preprocess_data('附件1：样例数据.xlsx')  # 修改为你的文件路径

    print(f"数据样本数: {len(df)}")
    print(f"血常规指标: {len(blood_indicators)}个")
    print(f"活动能力指标: {len(activity_indicators)}个")
    print(f"九种体质: {len(constitution_indicators)}个")

    # 1. 描述性统计（保持原始，不做SMOTE）
    all_indicators = blood_indicators + activity_indicators
    desc_results = descriptive_analysis(df, all_indicators)

    # 2. 相关性分析（保持原始，不做SMOTE）
    target_corrs = correlation_analysis(df, all_indicators, ['高血脂症二分类标签', '痰湿质'])

    # 3. 特征重要性（预警高血脂）【SMOTE平衡】
    feature_cols = [c for c in all_indicators + constitution_indicators if c in df.columns]
    importance_df, rf_model = feature_importance_analysis(df, feature_cols)

    # 4. 九种体质贡献度【SMOTE平衡】
    or_df, multi_imp, combined_const = constitution_contribution_analysis(df, constitution_indicators)

    # 5. 痰湿质严重程度表征指标【SMOTE平衡】
    phlegm_indicators = phlegm_severity_indicators(df, blood_indicators, activity_indicators)

    # 保存结果【修改】文件名标注SMOTE
    with pd.ExcelWriter('问题1_分析结果_SMOTE.xlsx') as writer:  # 【修改】文件名
        desc_results.to_excel(writer, sheet_name='描述性统计', index=False)
        importance_df.to_excel(writer, sheet_name='特征重要性_SMOTE', index=False)  # 【修改】
        combined_const.to_excel(writer, sheet_name='体质贡献度_SMOTE', index=False)  # 【修改】
        phlegm_indicators.to_excel(writer, sheet_name='痰湿质表征指标_SMOTE', index=False)  # 【修改】

    print("\n所有结果已保存到：问题1_分析结果_SMOTE.xlsx")  # 【修改】文件名
