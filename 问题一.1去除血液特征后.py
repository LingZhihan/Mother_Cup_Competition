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
from imblearn.over_sampling import SMOTE
from collections import Counter
import warnings

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 新增：结果记录器类 ====================

class ResultLogger:
    """
    捕获所有打印输出并保存到Excel
    """

    def __init__(self, filename='问题1_分析结果_去除血液特征版.xlsx'):
        self.filename = filename
        self.sheets = {}
        self.current_sheet = '摘要'

    def log(self, sheet_name, title, content, df=None):
        """
        记录一条结果到指定sheet
        """
        if sheet_name not in self.sheets:
            self.sheets[sheet_name] = []

        entry = {
            'title': title,
            'content': content,
            'dataframe': df
        }
        self.sheets[sheet_name].append(entry)

        # 同时打印到控制台
        print(f"\n{'=' * 60}")
        print(f"【{sheet_name}】{title}")
        print(f"{'=' * 60}")
        print(content)
        if df is not None:
            print("\n表格数据：")
            print(df.to_string())

    def save_to_excel(self):
        """
        将所有记录保存到Excel
        """
        with pd.ExcelWriter(self.filename, engine='openpyxl') as writer:
            # 目录索引
            toc_data = []
            for sheet_name in self.sheets.keys():
                toc_data.append({'分析章节': sheet_name, '内容数量': len(self.sheets[sheet_name])})
            toc_df = pd.DataFrame(toc_data)
            toc_df.to_excel(writer, sheet_name='目录索引', index=False)

            # 每个sheet的详细内容
            for sheet_name, entries in self.sheets.items():
                rows = []
                max_df_cols = 0

                for entry in entries:
                    # 标题行
                    rows.append({
                        '类型': '标题',
                        '内容': entry['title'],
                        '备注': ''
                    })

                    # 文本内容
                    if isinstance(entry['content'], str):
                        content_lines = entry['content'].strip().split('\n')
                        for line in content_lines:
                            rows.append({
                                '类型': '文本',
                                '内容': line,
                                '备注': ''
                            })

                    # DataFrame表格
                    if entry['dataframe'] is not None:
                        df = entry['dataframe']
                        max_df_cols = max(max_df_cols, len(df.columns))

                        # 列名
                        header_row = {'类型': '表格头', '内容': ' | '.join(df.columns)}
                        for i, col in enumerate(df.columns):
                            header_row[f'col_{i}'] = col
                        rows.append(header_row)

                        # 数据行
                        for idx, row in df.iterrows():
                            data_row = {
                                '类型': '表格数据',
                                '内容': ' | '.join([str(v) for v in row.values]),
                                '备注': f'行{idx}'
                            }
                            for i, (col, val) in enumerate(row.items()):
                                data_row[f'col_{i}'] = val
                            rows.append(data_row)

                    # 空行分隔
                    rows.append({'类型': '分隔', '内容': '', '备注': ''})

                # 创建DataFrame
                result_df = pd.DataFrame(rows)
                cols = ['类型', '内容', '备注'] + [f'col_{i}' for i in range(max_df_cols)]
                for col in cols:
                    if col not in result_df.columns:
                        result_df[col] = ''
                result_df = result_df[cols]

                # 写入Excel（截断sheet名31字符）
                safe_sheet_name = sheet_name[:31]
                result_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

        print(f"\n{'=' * 60}")
        print(f"所有分析结果已保存到：{self.filename}")
        print(f"包含 {len(self.sheets)} 个分析章节")
        print(f"{'=' * 60}")

        # 生成纯数据表格版
        self._save_clean_data_excel()

    def _save_clean_data_excel(self):
        """
        生成简化版Excel，只包含纯数据表格
        """
        clean_filename = self.filename.replace('.xlsx', '_纯数据表格.xlsx')

        with pd.ExcelWriter(clean_filename, engine='openpyxl') as writer:
            sheet_count = 0
            for sheet_name, entries in self.sheets.items():
                for entry in entries:
                    if entry['dataframe'] is not None:
                        df = entry['dataframe'].copy()
                        safe_name = f"{sheet_name[:20]}_{entry['title'][:10]}_{sheet_count}"
                        safe_name = safe_name[:31]
                        df.to_excel(writer, sheet_name=safe_name, index=False)
                        sheet_count += 1

            if sheet_count == 0:
                pd.DataFrame({'提示': ['没有找到可导出的数据表格']}).to_excel(
                    writer, sheet_name='无数据', index=False)

        print(f"纯数据表格已保存到：{clean_filename}")


# ==================== 全局结果记录器 ====================
result_logger = None


# ==================== SMOTE平衡函数 ====================

def apply_smote(X, y, random_state=42):
    """
    应用SMOTE平衡数据集
    """
    print(f"\nSMOTE前类别分布: {Counter(y)}")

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

    content = f"患病组样本数: {len(disease_group)}\n正常组样本数: {len(normal_group)}"
    print(content)

    for indicator in indicators:
        if indicator not in df.columns:
            continue

        disease_mean = disease_group[indicator].mean()
        normal_mean = normal_group[indicator].mean()
        disease_std = disease_group[indicator].std()
        normal_std = normal_group[indicator].std()

        t_stat, p_value = stats.ttest_ind(disease_group[indicator].dropna(),
                                          normal_group[indicator].dropna())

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

    # 记录到logger
    global result_logger
    if result_logger:
        result_logger.log('描述性统计', '患病组vs正常组差异分析', content, result_df)

    return result_df


# ==================== 3. 相关性分析 ====================

def correlation_analysis(df, indicators, target_cols):
    """相关性分析"""

    all_indicators = indicators.copy()
    all_indicators.extend(target_cols)

    existing_cols = [c for c in all_indicators if c in df.columns]
    corr_matrix = df[existing_cols].corr()

    target_corrs = {}
    for target in target_cols:
        if target in corr_matrix.columns:
            target_corrs[target] = corr_matrix[target].drop(target).sort_values(key=abs, ascending=False)

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
                fmt='.2f', ax=axes[0], square=True)
    axes[0].set_title('指标相关性热力图')

    if '高血脂症二分类标签' in target_corrs:
        target_corrs['高血脂症二分类标签'].plot(kind='barh', ax=axes[1], color='steelblue')
        axes[1].set_title('各指标与高血脂症的相关性')
        axes[1].set_xlabel('相关系数')

    plt.tight_layout()
    plt.savefig('问题1_相关性分析.png', dpi=300, bbox_inches='tight')

    # 记录相关性结果
    global result_logger
    if result_logger and '高血脂症二分类标签' in target_corrs:
        corr_df = target_corrs['高血脂症二分类标签'].reset_index()
        corr_df.columns = ['指标', '相关系数']
        corr_df['绝对值'] = corr_df['相关系数'].abs()
        corr_df = corr_df.sort_values('绝对值', ascending=False)

        result_logger.log('相关性分析', '指标与高血脂症相关性',
                          f"分析了{len(corr_df)}个指标与高血脂症的相关性",
                          corr_df)

    return target_corrs


# ==================== 4. 特征重要性分析（随机森林） ====================

def feature_importance_analysis(df, feature_cols, target_col='高血脂症二分类标签'):
    """使用随机森林评估特征重要性（SMOTE平衡后）"""

    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[target_col]

    X_resampled, y_resampled = apply_smote(X, y, random_state=42)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_resampled)

    rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                min_samples_split=5, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y_resampled)

    importance_df = pd.DataFrame({
        '指标': feature_cols,
        '重要性': rf.feature_importances_
    }).sort_values('重要性', ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df.head(15), y='指标', x='重要性', palette='viridis')
    plt.title('随机森林特征重要性（Top 15）【SMOTE平衡后】')
    plt.xlabel('重要性得分')
    plt.tight_layout()
    plt.savefig('问题1_特征重要性_SMOTE.png', dpi=300, bbox_inches='tight')

    print("\n随机森林特征重要性（Top 10）【SMOTE平衡后】：")
    print(importance_df.head(10).to_string())

    # 记录结果
    global result_logger
    if result_logger:
        result_logger.log('特征重要性', '全特征随机森林重要性（SMOTE后）',
                          f"使用{len(feature_cols)}个特征，SMOTE平衡后训练",
                          importance_df.head(15))

    return importance_df, rf


# ==================== 新增：特征重要性对比分析（全特征 vs 去除血液特征） ====================

def feature_importance_comparison(df, all_features, blood_indicators, target_col='高血脂症二分类标签'):
    """
    对比全特征 vs 去除血液特征后的特征重要性变化
    """
    print("\n" + "=" * 60)
    print("特征重要性对比分析：全特征 vs 去除血液特征")
    print("=" * 60)

    global result_logger

    # 1. 全特征分析
    print("\n【1】全特征分析（SMOTE平衡）...")
    X_full = df[all_features].fillna(df[all_features].median())
    y = df[target_col]
    X_full_res, y_res = apply_smote(X_full, y, random_state=42)

    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full_res)

    rf_full = RandomForestClassifier(n_estimators=200, max_depth=10,
                                     random_state=42, n_jobs=-1)
    rf_full.fit(X_full_scaled, y_res)

    importance_full = pd.DataFrame({
        '指标': all_features,
        '全特征重要性': rf_full.feature_importances_,
        '全特征排名': range(1, len(all_features) + 1)
    }).sort_values('全特征重要性', ascending=False)

    # 2. 去除血液特征分析
    non_blood_features = [f for f in all_features if f not in blood_indicators]
    print(f"\n【2】去除血液特征后分析（剩余{len(non_blood_features)}个特征）...")

    X_no_blood = df[non_blood_features].fillna(df[non_blood_features].median())
    X_no_blood_res, _ = apply_smote(X_no_blood, y, random_state=42)

    scaler_no_blood = StandardScaler()
    X_no_blood_scaled = scaler_no_blood.fit_transform(X_no_blood_res)

    rf_no_blood = RandomForestClassifier(n_estimators=200, max_depth=10,
                                         random_state=42, n_jobs=-1)
    rf_no_blood.fit(X_no_blood_scaled, y_res)

    importance_no_blood = pd.DataFrame({
        '指标': non_blood_features,
        '去血液重要性': rf_no_blood.feature_importances_,
        '去血液排名': range(1, len(non_blood_features) + 1)
    }).sort_values('去血液重要性', ascending=False)

    # 3. 合并对比
    # 为去血液特征表添加全特征时的排名
    comparison = importance_no_blood.merge(
        importance_full[['指标', '全特征重要性', '全特征排名']],
        on='指标',
        how='left'
    )

    # 计算排名变化
    comparison['排名变化'] = comparison['全特征排名'] - comparison['去血液排名']
    comparison['重要性变化'] = comparison['去血液重要性'] - comparison['全特征重要性']
    comparison['重要性变化率(%)'] = (comparison['重要性变化'] / comparison['全特征重要性'] * 100).round(1)

    # 按去血液后的重要性排序
    comparison = comparison.sort_values('去血液重要性', ascending=False)

    print("\n【3】对比结果（Top 15去血液后重要特征）：")
    display_cols = ['指标', '去血液重要性', '去血液排名', '全特征排名',
                    '排名变化', '重要性变化率(%)']
    print(comparison[display_cols].head(15).to_string())

    # 4. 关键发现
    print("\n【4】关键发现：")

    # 排名上升最多的特征
    top_risers = comparison.nsmallest(5, '排名变化')[['指标', '全特征排名', '去血液排名', '排名变化']]
    print("\n排名上升最多的特征（去除血液后）：")
    print(top_risers.to_string())

    # 新进入Top 10的特征
    new_top10 = comparison[comparison['全特征排名'] > 10].nsmallest(5, '去血液排名')
    if not new_top10.empty:
        print("\n去除血液后新进入Top 10的特征：")
        print(new_top10[['指标', '全特征排名', '去血液排名']].to_string())

    # 5. 可视化对比
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 左图：去血液后的Top 15特征重要性
    top15_no_blood = comparison.head(15)
    colors = ['red' if x > 0 else 'blue' for x in top15_no_blood['排名变化']]
    sns.barplot(data=top15_no_blood, y='指标', x='去血液重要性',
                palette=colors, ax=axes[0])
    axes[0].set_title('去除血液特征后的Top 15特征重要性')
    axes[0].set_xlabel('重要性得分')

    # 右图：排名变化散点图
    axes[1].scatter(comparison['全特征排名'], comparison['去血液排名'],
                    alpha=0.6, s=60)
    axes[1].plot([0, len(comparison)], [0, len(comparison)], 'k--', lw=1)
    axes[1].set_xlabel('全特征排名')
    axes[1].set_ylabel('去除血液后排名')
    axes[1].set_title('特征排名变化对比（在对角线上方表示排名上升）')

    # 标注重要特征
    for idx, row in comparison.head(5).iterrows():
        axes[1].annotate(row['指标'],
                         (row['全特征排名'], row['去血液排名']),
                         fontsize=8, alpha=0.7)

    plt.tight_layout()
    plt.savefig('问题1_特征重要性对比_去除血液特征.png', dpi=300, bbox_inches='tight')

    # 6. 记录到logger
    if result_logger:
        # 主对比表
        result_logger.log('特征重要性对比', '全特征 vs 去除血液特征对比',
                          f"全特征数: {len(all_features)}\n" +
                          f"去除血液后特征数: {len(non_blood_features)}\n" +
                          f"血液特征: {', '.join(blood_indicators)}",
                          comparison[display_cols])

        # 排名上升最多
        result_logger.log('特征重要性对比', '去除血液后排名上升最多的特征',
                          "去除血液特征后，以下特征重要性排名显著上升",
                          top_risers)

        # 模型性能对比（使用交叉验证）
        from sklearn.model_selection import cross_val_score
        f1_full = cross_val_score(rf_full, X_full_scaled, y_res, cv=5, scoring='f1').mean()
        f1_no_blood = cross_val_score(rf_no_blood, X_no_blood_scaled, y_res, cv=5, scoring='f1').mean()

        performance_df = pd.DataFrame({
            '特征集': ['全特征', '去除血液特征'],
            '特征数量': [len(all_features), len(non_blood_features)],
            '5折CV F1': [round(f1_full, 4), round(f1_no_blood, 4)],
            'F1变化': ['-', round(f1_no_blood - f1_full, 4)]
        })

        result_logger.log('特征重要性对比', '模型性能对比（CV F1）',
                          f"去除血液特征后模型性能变化:\n" +
                          f"全特征F1: {f1_full:.4f}\n" +
                          f"去血液F1: {f1_no_blood:.4f}\n" +
                          f"变化: {f1_no_blood - f1_full:+.4f}",
                          performance_df)

    return comparison, rf_full, rf_no_blood


# ==================== 5. 九种体质贡献度分析 ====================

def constitution_contribution_analysis(df, constitution_cols, target_col='高血脂症二分类标签'):
    """分析九种体质对高血脂发病的贡献度（SMOTE平衡后）"""

    results = []

    print("\n" + "=" * 60)
    print("方法1：SMOTE平衡后的单因素逻辑回归（OR值）")
    print("=" * 60)

    for const in constitution_cols:
        if const not in df.columns:
            continue

        X = df[[const]].fillna(df[const].median())
        y = df[target_col]

        X_resampled, y_resampled = apply_smote(X, y, random_state=42)

        lr = LogisticRegression(solver='lbfgs', max_iter=1000)
        lr.fit(X_resampled, y_resampled)

        coef = lr.coef_[0][0]
        or_value = np.exp(coef)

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

    print("\n" + "=" * 60)
    print("方法2：SMOTE平衡后的多体质联合随机森林重要性")
    print("=" * 60)

    X = df[constitution_cols].fillna(df[constitution_cols].median())
    y = df[target_col]

    X_resampled, y_resampled = apply_smote(X, y, random_state=42)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_resampled, y_resampled)

    multi_importance = pd.DataFrame({
        '体质类型': constitution_cols,
        '重要性': rf.feature_importances_
    }).sort_values('重要性', ascending=False)

    print(multi_importance.to_string())

    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(rf, X_resampled, y_resampled, cv=5, scoring='f1')
    print(f"\nSMOTE后5折交叉验证F1: {scores.mean():.4f} (+/- {scores.std():.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    colors = ['red' if x > 1 else 'green' for x in or_df['OR值']]
    axes[0].barh(or_df['体质类型'], or_df['OR值'], color=colors)
    axes[0].axvline(x=1, color='black', linestyle='--', label='OR=1')
    axes[0].set_xlabel('OR值')
    axes[0].set_title('SMOTE后单体质OR值（>1表示风险因素）')
    axes[0].legend()

    axes[1].barh(multi_importance['体质类型'], multi_importance['重要性'], color='steelblue')
    axes[1].set_xlabel('重要性得分')
    axes[1].set_title('SMOTE后多体质联合重要性')

    plt.tight_layout()
    plt.savefig('问题1_体质贡献度_SMOTE.png', dpi=300, bbox_inches='tight')

    or_df['OR排名'] = or_df['OR值'].rank(ascending=False)
    multi_importance['重要性排名'] = multi_importance['重要性'].rank(ascending=False)

    combined = or_df.merge(multi_importance, on='体质类型')
    combined['综合排名'] = (combined['OR排名'] + combined['重要性排名']) / 2
    combined['综合贡献度'] = combined['综合排名'].rank()

    print("\n" + "=" * 60)
    print("九种体质综合贡献度排名【SMOTE平衡后】")
    print("=" * 60)
    print(combined[['体质类型', 'OR值', '重要性', '综合贡献度']].sort_values('综合贡献度').to_string())

    # 记录结果
    global result_logger
    if result_logger:
        result_logger.log('体质贡献度', '单因素逻辑回归OR值（SMOTE后）',
                          "九种体质单独与高血脂的关联强度", or_df)
        result_logger.log('体质贡献度', '多体质联合随机森林重要性（SMOTE后）',
                          "九种体质共同预测高血脂的相对重要性", multi_importance)
        result_logger.log('体质贡献度', '综合贡献度排名',
                          "结合OR值和随机森林重要性的综合排名",
                          combined[['体质类型', 'OR值', '重要性', '综合贡献度', '综合排名']].sort_values('综合贡献度'))

    return or_df, multi_importance, combined


# ==================== 6. 痰湿质严重程度表征指标筛选 ====================

def phlegm_severity_indicators(df, blood_indicators, activity_indicators):
    """筛选能有效表征痰湿质严重程度的指标（SMOTE平衡后）"""

    print("\n" + "=" * 60)
    print("痰湿质严重程度表征指标筛选【SMOTE平衡后】")
    print("=" * 60)

    target = '痰湿质'
    features = [c for c in blood_indicators + activity_indicators if c in df.columns]

    X = df[features].fillna(df[features].median())
    y = df[target]

    y_binary = (y >= 60).astype(int)
    print(f"\n痰湿质分级: <60分共{(y_binary == 0).sum()}人, >=60分共{(y_binary == 1).sum()}人")

    X_resampled, y_resampled = apply_smote(X, y_binary, random_state=42)

    correlations = X.corrwith(y).abs().sort_values(ascending=False)

    mi_scores = mutual_info_classif(X_resampled, y_resampled, random_state=42)
    mi_df = pd.DataFrame({'指标': features, '互信息': mi_scores}).sort_values('互信息', ascending=False)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_resampled, y_resampled)
    rf_df = pd.DataFrame({'指标': features, '重要性': rf.feature_importances_}).sort_values('重要性', ascending=False)

    corr_df = pd.DataFrame({'指标': correlations.index, '相关系数': correlations.values})
    combined = corr_df.merge(mi_df, on='指标').merge(rf_df, on='指标')
    combined['综合得分'] = (combined['相关系数'].rank(ascending=False) +
                        combined['互信息'].rank(ascending=False) +
                        combined['重要性'].rank(ascending=False)) / 3

    combined = combined.sort_values('综合得分')

    print("\nTop 10 痰湿质严重程度表征指标【SMOTE平衡后】：")
    print(combined.head(10).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    combined.head(10).plot(x='指标', y='相关系数', kind='barh', ax=axes[0], color='coral')
    axes[0].set_title('与痰湿质积分的相关性')

    mi_df.head(10).plot(x='指标', y='互信息', kind='barh', ax=axes[1], color='lightgreen')
    axes[1].set_title('SMOTE后互信息得分')

    rf_df.head(10).plot(x='指标', y='重要性', kind='barh', ax=axes[2], color='skyblue')
    axes[2].set_title('SMOTE后随机森林重要性')

    plt.tight_layout()
    plt.savefig('问题1_痰湿质表征指标_SMOTE.png', dpi=300, bbox_inches='tight')

    # 记录结果
    global result_logger
    if result_logger:
        result_logger.log('痰湿质表征', '与痰湿质积分相关性',
                          "各指标与痰湿质积分的Pearson相关系数", corr_df.head(10))
        result_logger.log('痰湿质表征', '互信息得分（SMOTE后）',
                          "SMOTE平衡后各指标与痰湿质高/低分类的互信息", mi_df.head(10))
        result_logger.log('痰湿质表征', '随机森林重要性（SMOTE后）',
                          "SMOTE平衡后各指标预测痰湿质程度的重要性", rf_df.head(10))
        result_logger.log('痰湿质表征', '综合排名（Top 10）',
                          "综合三种方法的痰湿质表征指标排名", combined.head(10))

    return combined


# ==================== 主程序 ====================

if __name__ == "__main__":
    # 初始化结果记录器
    result_logger = ResultLogger('问题1_分析结果_去除血液特征版.xlsx')

    # 读取数据
    df, blood_indicators, activity_indicators, constitution_indicators, target_indicators = \
        load_and_preprocess_data('附件1：样例数据.xlsx')

    basic_info = f"""数据样本数: {len(df)}
血常规指标: {len(blood_indicators)}个 - {', '.join(blood_indicators)}
活动能力指标: {len(activity_indicators)}个
九种体质: {len(constitution_indicators)}个"""

    print(basic_info)
    result_logger.log('数据概况', '基本信息', basic_info)

    # 1. 描述性统计
    all_indicators = blood_indicators + activity_indicators
    desc_results = descriptive_analysis(df, all_indicators)

    # 2. 相关性分析
    target_corrs = correlation_analysis(df, all_indicators, ['高血脂症二分类标签', '痰湿质'])

    # 3. 特征重要性（全特征）
    feature_cols = [c for c in all_indicators + constitution_indicators if c in df.columns]
    importance_df, rf_model = feature_importance_analysis(df, feature_cols)

    # ==================== 新增：特征重要性对比分析 ====================
    comparison_df, rf_full, rf_no_blood = feature_importance_comparison(
        df, feature_cols, blood_indicators
    )

    # 4. 九种体质贡献度
    or_df, multi_imp, combined_const = constitution_contribution_analysis(df, constitution_indicators)

    # 5. 痰湿质严重程度表征指标
    phlegm_indicators = phlegm_severity_indicators(df, blood_indicators, activity_indicators)

    # 保存所有结果到Excel
    result_logger.save_to_excel()

    # 同时保存传统Excel（兼容原有代码）
    with pd.ExcelWriter('问题1_分析结果_传统格式.xlsx') as writer:
        desc_results.to_excel(writer, sheet_name='描述性统计', index=False)
        importance_df.to_excel(writer, sheet_name='特征重要性_SMOTE', index=False)
        comparison_df.to_excel(writer, sheet_name='特征重要性对比_去除血液', index=False)
        combined_const.to_excel(writer, sheet_name='体质贡献度_SMOTE', index=False)
        phlegm_indicators.to_excel(writer, sheet_name='痰湿质表征指标_SMOTE', index=False)

    print("\n所有结果已保存到：")
    print("1. 问题1_分析结果_去除血液特征版.xlsx（含所有控制台输出）")
    print("2. 问题1_分析结果_完整版_纯数据表格.xlsx（仅数据表）")
    print("3. 问题1_分析结果_传统格式.xlsx（兼容原有格式）")
