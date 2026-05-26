import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import warnings
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from collections import Counter

try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("警告：LightGBM未安装，将跳过该模型。请运行：pip install lightgbm")

try:
    from openpyxl import Workbook

    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False


# ==================== 结果记录器类 ====================

class ResultLogger:
    def __init__(self, filename='问题2_分析结果_二分类概率分级.xlsx'):
        self.filename = filename
        self.sheets = {}

    def log(self, sheet_name, title, content, df=None):
        if sheet_name not in self.sheets:
            self.sheets[sheet_name] = []

        entry = {'title': title, 'content': content, 'dataframe': df}
        self.sheets[sheet_name].append(entry)

        print(f"\n{'=' * 60}")
        print(f"【{sheet_name}】{title}")
        print(f"{'=' * 60}")
        print(content)
        if df is not None:
            print("\n表格数据：")
            print(df.to_string())

    def save_to_excel(self):
        with pd.ExcelWriter(self.filename, engine='openpyxl') as writer:
            # 目录索引
            toc_data = [{'分析章节': k, '内容数量': len(v)} for k, v in self.sheets.items()]
            pd.DataFrame(toc_data).to_excel(writer, sheet_name='目录索引', index=False)

            # 详细内容
            for sheet_name, entries in self.sheets.items():
                rows = []
                max_df_cols = 0

                for entry in entries:
                    rows.append({'类型': '标题', '内容': entry['title'], '备注': ''})

                    if isinstance(entry['content'], str):
                        for line in entry['content'].strip().split('\n'):
                            rows.append({'类型': '文本', '内容': line, '备注': ''})

                    if entry['dataframe'] is not None:
                        df = entry['dataframe']
                        max_df_cols = max(max_df_cols, len(df.columns))
                        header = {'类型': '表格头', '内容': ' | '.join(df.columns)}
                        for i, col in enumerate(df.columns):
                            header[f'col_{i}'] = col
                        rows.append(header)

                        for idx, row in df.iterrows():
                            data_row = {'类型': '表格数据', '内容': ' | '.join([str(v) for v in row.values]), '备注': f'行{idx}'}
                            for i, (col, val) in enumerate(row.items()):
                                data_row[f'col_{i}'] = val
                            rows.append(data_row)

                    rows.append({'类型': '分隔', '内容': '', '备注': ''})

                result_df = pd.DataFrame(rows)
                cols = ['类型', '内容', '备注'] + [f'col_{i}' for i in range(max_df_cols)]
                for col in cols:
                    if col not in result_df.columns:
                        result_df[col] = ''

                result_df[cols].to_excel(writer, sheet_name=sheet_name[:31], index=False)

        print(f"\n{'=' * 60}")
        print(f"所有分析结果已保存到：{self.filename}")
        print(f"包含 {len(self.sheets)} 个分析章节")
        print(f"{'=' * 60}")

        # 纯数据表格版
        clean_filename = self.filename.replace('.xlsx', '_纯数据表格.xlsx')
        with pd.ExcelWriter(clean_filename, engine='openpyxl') as writer:
            sheet_count = 0
            for sheet_name, entries in self.sheets.items():
                for entry in entries:
                    if entry['dataframe'] is not None:
                        entry['dataframe'].to_excel(writer, sheet_name=f"{sheet_name[:20]}_{sheet_count}"[:31],
                                                    index=False)
                        sheet_count += 1
        print(f"纯数据表格已保存到：{clean_filename}")


# ==================== 全局变量 ====================
result_logger = None


# ==================== 1. 特征工程（删除create_risk_labels） ====================

def feature_engineering(df):
    """构建衍生特征，保持二分类标签不变"""

    # 血脂综合指数
    df['血脂综合指数'] = (
                           df['TC（总胆固醇）'] / 6.2 +
                           df['TG（甘油三酯）'] / 1.7 +
                           df['LDL-C（低密度脂蛋白）'] / 3.1 -
                           df['HDL-C（高密度脂蛋白）'] / 1.04
                   ) / 4

    # 体质偏颇度
    constitution_cols = ['气虚质', '阳虚质', '阴虚质', '痰湿质',
                         '湿热质', '血瘀质', '气郁质', '特禀质']
    df['体质偏颇度'] = df[constitution_cols].sum(axis=1)

    # 活动能力综合评分
    df['ADL_IADL_比值'] = df['ADL总分'] / (df['IADL总分'] + 1)

    # 代谢综合征风险评分
    df['代谢风险'] = (
            (df['BMI'] > 24).astype(int) +
            (df['空腹血糖'] > 6.1).astype(int) +
            (df['TG（甘油三酯）'] > 1.7).astype(int) +
            (df['HDL-C（高密度脂蛋白）'] < 1.04).astype(int)
    )

    # 年龄-体质交互
    df['年龄_痰湿交互'] = df['年龄组'] * df['痰湿质']

    # 记录特征工程
    global result_logger
    if result_logger:
        feature_info = pd.DataFrame({
            '衍生特征': ['血脂综合指数', '体质偏颇度', 'ADL_IADL_比值', '代谢风险', '年龄_痰湿交互'],
            '计算方式': [
                '(TC/6.2 + TG/1.7 + LDL/3.1 - HDL/1.04)/4',
                'sum(8种偏颇体质)',
                'ADL总分/(IADL总分+1)',
                'I(BMI>24) + I(血糖>6.1) + I(TG>1.7) + I(HDL<1.04)',
                '年龄组 * 痰湿质'
            ]
        })
        result_logger.log('特征工程', '衍生特征构建', f"构建了5个衍生特征", feature_info)

    return df


# ==================== 2. 基于二分类概率定义三级风险 ====================

def define_risk_levels_by_probability(df, prob_col='高血脂概率', threshold_high=0.7, threshold_low=0.3):
    """
    基于二分类模型的概率定义三级风险等级

    Parameters:
        df: DataFrame
        prob_col: 概率列名
        threshold_high: 高风险阈值（默认0.7）
        threshold_low: 低风险阈值（默认0.3）
    """
    conditions = [
        df[prob_col] >= threshold_high,  # 高风险
        df[prob_col] <= threshold_low  # 低风险
    ]
    choices = [2, 0]  # 2=高风险, 0=低风险

    df['风险等级'] = np.select(conditions, choices, default=1)  # 1=中风险（默认）

    risk_map = {0: '低风险', 1: '中风险', 2: '高风险'}
    df['风险等级标签'] = df['风险等级'].map(risk_map)

    # 统计分布
    risk_counts = df['风险等级标签'].value_counts().sort_index()

    print(f"\n基于概率的三级风险分布（P≥{threshold_high}为高, P≤{threshold_low}为低）：")
    print(risk_counts)
    print(f"\n高风险占比: {(df['风险等级'] == 2).mean() * 100:.1f}%")
    print(f"中风险占比: {(df['风险等级'] == 1).mean() * 100:.1f}%")
    print(f"低风险占比: {(df['风险等级'] == 0).mean() * 100:.1f}%")

    # 记录结果
    global result_logger
    if result_logger:
        risk_dist = pd.DataFrame({
            '风险等级': risk_counts.index,
            '样本数': risk_counts.values,
            '占比(%)': (risk_counts.values / len(df) * 100).round(1)
        })
        content = f"""概率阈值定义：
- 高风险：P ≥ {threshold_high}
- 中风险：{threshold_low} < P < {threshold_high}
- 低风险：P ≤ {threshold_low}

分布统计：
{risk_dist.to_string(index=False)}"""
        result_logger.log('风险分级', '基于二分类概率的三级风险定义', content, risk_dist)

    return df


# ==================== 3. 训练二分类模型并输出三分类风险 ====================

def train_binary_models_and_define_risk(X, y_binary, feature_names):
    """
    训练二分类模型（高血脂/正常），然后用概率定义三级风险

    Parameters:
        X: 特征
        y_binary: 二分类标签（0=正常, 1=高血脂）
        feature_names: 特征名列表
    """

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    print(f"\n原始训练集分布: {Counter(y_train)}")
    print(f"原始测试集分布: {Counter(y_test)}")

    # 记录数据划分
    global result_logger
    if result_logger:
        split_info = pd.DataFrame({
            '数据集': ['训练集', '测试集'],
            '正常(0)': [sum(y_train == 0), sum(y_test == 0)],
            '高血脂(1)': [sum(y_train == 1), sum(y_test == 1)],
            '总计': [len(y_train), len(y_test)]
        })
        result_logger.log('数据划分', '二分类训练集/测试集分布',
                          f"训练集: {len(y_train)}, 测试集: {len(y_test)}", split_info)

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # SMOTE平衡（针对二分类）
    counter = Counter(y_train)
    print(f"\nSMOTE前: {counter}")

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"SMOTE后: {Counter(y_train_res)}")

    # 定义二分类模型
    models = {
        '逻辑回归': LogisticRegression(solver='lbfgs', max_iter=1000),
        '随机森林': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        '梯度提升': GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                     random_state=42, use_label_encoder=False, eval_metric='logloss')
    }

    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                                random_state=42, verbose=-1, n_jobs=-1)

    results = {}

    for name, model in models.items():
        print(f"\n训练 {name} (二分类)...")

        # 交叉验证（二分类）
        cv_scores = cross_val_score(model, X_train_res, y_train_res,
                                    cv=StratifiedKFold(5), scoring='roc_auc')

        # 训练
        model.fit(X_train_res, y_train_res)

        # 预测概率（测试集）
        y_prob = model.predict_proba(X_test_scaled)[:, 1]  # 高血脂的概率

        # 基于概率定义三级风险
        y_risk = np.where(y_prob >= 0.7, 2, np.where(y_prob <= 0.3, 0, 1))

        # 计算指标
        test_auc = roc_auc_score(y_test, y_prob)

        # 三分类F1（基于概率分级）
        # 注意：这里用概率分级后的结果 vs 真实二分类标签不完全公平
        # 但为了对比，我们计算分级后的分布
        risk_dist = pd.Series(y_risk).value_counts().sort_index()

        print(f"  CV AUC: {cv_scores.mean():.4f}")
        print(f"  Test AUC: {test_auc:.4f}")
        print(f"  概率分级分布: {dict(risk_dist)}")

        results[name] = {
            'model': model,
            'cv_auc': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_auc': test_auc,
            'y_prob': y_prob,
            'y_risk': y_risk,
            'scaler': scaler,
            'X_test': X_test_scaled,
            'y_test': y_test
        }

    # 选择最佳模型（按AUC）
    best_model_name = max(results, key=lambda x: results[x]['cv_auc'])

    # 构建对比表
    comparison_df = pd.DataFrame([
        {
            '模型': name,
            'CV AUC': f"{res['cv_auc']:.4f}",
            'CV Std': f"{res['cv_std']:.4f}",
            'Test AUC': f"{res['test_auc']:.4f}",
            '高风险数': sum(res['y_risk'] == 2),
            '中风险数': sum(res['y_risk'] == 1),
            '低风险数': sum(res['y_risk'] == 0)
        }
        for name, res in results.items()
    ])

    print(f"\n{'=' * 60}")
    print("二分类模型性能对比（基于AUC）：")
    print(comparison_df.to_string(index=False))
    print(f"\n最佳模型: {best_model_name}, CV AUC: {results[best_model_name]['cv_auc']:.4f}")
    print(f"{'=' * 60}")

    # 记录结果
    if result_logger:
        result_logger.log('模型对比', '二分类模型性能对比（概率分级）',
                          f"最佳模型: {best_model_name}\n基于概率P≥0.7为高, P≤0.3为低",
                          comparison_df)

    return results, best_model_name


# ==================== 4. 分析三级风险特征（基于概率分级） ====================

def analyze_risk_groups_by_probability(df, prob_col='高血脂概率'):
    """
    分析基于概率分级的三类风险人群特征
    """
    # 确保已定义风险等级
    if '风险等级' not in df.columns:
        df = define_risk_levels_by_probability(df, prob_col)

    print(f"\n{'=' * 60}")
    print("基于概率分级的三类风险人群特征分析")
    print(f"{'=' * 60}")

    groups = {
        '高风险(P≥0.7)': df[df['风险等级'] == 2],
        '中风险(0.3<P<0.7)': df[df['风险等级'] == 1],
        '低风险(P≤0.3)': df[df['风险等级'] == 0]
    }

    analysis_results = []

    for group_name, group_df in groups.items():
        print(f"\n{group_name}: {len(group_df)}人 ({len(group_df) / len(df) * 100:.1f}%)")

        # 关键指标统计
        key_metrics = {
            '痰湿质': group_df['痰湿质'].mean(),
            'TC': group_df['TC（总胆固醇）'].mean(),
            'TG': group_df['TG（甘油三酯）'].mean(),
            'LDL-C': group_df['LDL-C（低密度脂蛋白）'].mean(),
            'HDL-C': group_df['HDL-C（高密度脂蛋白）'].mean(),
            'BMI': group_df['BMI'].mean(),
            '年龄': group_df['年龄组'].mean(),
            '活动量表': group_df['活动量表总分（ADL总分+IADL总分）'].mean()
        }

        for metric, value in key_metrics.items():
            print(f"  {metric}: {value:.2f}")

        analysis_results.append({
            '风险组': group_name,
            '样本数': len(group_df),
            '占比(%)': round(len(group_df) / len(df) * 100, 1),
            **{k: round(v, 2) for k, v in key_metrics.items()}
        })

    # 记录结果
    global result_logger
    if result_logger:
        analysis_df = pd.DataFrame(analysis_results)
        result_logger.log('风险特征', '三类风险人群特征对比（基于概率）',
                          "基于二分类概率分级的三类人群关键指标均值对比", analysis_df)

    return pd.DataFrame(analysis_results)


# ==================== 5. 可视化 ====================

def visualize_binary_results(df, results, best_model_name, feature_names):
    """
    可视化二分类模型结果和概率分级
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    best_result = results[best_model_name]

    # 1. 概率分布直方图
    axes[0, 0].hist(best_result['y_prob'], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0, 0].axvline(x=0.7, color='red', linestyle='--', label='高风险阈值(0.7)')
    axes[0, 0].axvline(x=0.3, color='green', linestyle='--', label='低风险阈值(0.3)')
    axes[0, 0].set_xlabel('高血脂概率')
    axes[0, 0].set_ylabel('样本数')
    axes[0, 0].set_title(f'{best_model_name} 预测概率分布')
    axes[0, 0].legend()

    # 记录数据
    global result_logger
    if result_logger:
        prob_bins = pd.cut(best_result['y_prob'], bins=10)
        prob_dist = prob_bins.value_counts().sort_index()
        result_logger.log('图表数据', '概率分布直方图数据',
                          "预测概率分布区间统计",
                          pd.DataFrame({'概率区间': prob_dist.index.astype(str), '样本数': prob_dist.values}))

    # 2. 风险等级分布（基于概率）
    risk_counts = df['风险等级标签'].value_counts()
    colors = ['green', 'orange', 'red']
    risk_counts.plot(kind='pie', ax=axes[0, 1], autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0, 1].set_title('三级风险分布（基于概率）')
    axes[0, 1].set_ylabel('')

    # 3. 模型ROC曲线
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(best_result['y_test'], best_result['y_prob'])
    roc_auc = auc(fpr, tpr)

    axes[0, 2].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0, 2].plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    axes[0, 2].set_xlim([0.0, 1.0])
    axes[0, 2].set_ylim([0.0, 1.05])
    axes[0, 2].set_xlabel('False Positive Rate')
    axes[0, 2].set_ylabel('True Positive Rate')
    axes[0, 2].set_title(f'{best_model_name} ROC曲线')
    axes[0, 2].legend(loc='lower right')

    # 4. 特征重要性
    model = best_result['model']
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])

    importance_df = pd.DataFrame({
        '特征': feature_names,
        '重要性': importances
    }).sort_values('重要性', ascending=True).tail(15)

    importance_df.plot(x='特征', y='重要性', kind='barh', ax=axes[1, 0], color='steelblue')
    axes[1, 0].set_title('特征重要性（Top 15）')

    # 记录特征重要性
    if result_logger:
        result_logger.log('图表数据', '特征重要性数据',
                          f"{best_model_name} 特征重要性排名",
                          importance_df.sort_values('重要性', ascending=False))

    # 5. 混淆矩阵（二分类）
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    y_pred_binary = (best_result['y_prob'] >= 0.5).astype(int)
    cm = confusion_matrix(best_result['y_test'], y_pred_binary)
    ConfusionMatrixDisplay(cm, display_labels=['正常', '高血脂']).plot(ax=axes[1, 1], cmap='Blues')
    axes[1, 1].set_title('二分类混淆矩阵（阈值0.5）')

    # 6. 概率分级后的混淆矩阵（三分类视角）
    # 构建三分类的"伪标签"用于可视化
    y_risk = best_result['y_risk']
    # 简化为：高风险=预测为高血脂且概率高，低风险=预测为正常且概率低
    risk_cm = np.array([
        [sum((y_risk == 0) & (best_result['y_test'] == 0)), sum((y_risk == 1) & (best_result['y_test'] == 0)),
         sum((y_risk == 2) & (best_result['y_test'] == 0))],
        [sum((y_risk == 0) & (best_result['y_test'] == 1)), sum((y_risk == 1) & (best_result['y_test'] == 1)),
         sum((y_risk == 2) & (best_result['y_test'] == 1))]
    ])

    im = axes[1, 2].imshow(risk_cm, cmap='Blues')
    axes[1, 2].set_xticks([0, 1, 2])
    axes[1, 2].set_yticks([0, 1])
    axes[1, 2].set_xticklabels(['低风险', '中风险', '高风险'])
    axes[1, 2].set_yticklabels(['实际正常', '实际高血脂'])
    axes[1, 2].set_title('概率分级 vs 实际标签')

    # 添加数值标注
    for i in range(2):
        for j in range(3):
            text = axes[1, 2].text(j, i, risk_cm[i, j], ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig('问题2_二分类概率分级模型.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==================== 主程序 ====================

if __name__ == "__main__":
    # 初始化结果记录器
    result_logger = ResultLogger('问题2_分析结果_二分类概率分级.xlsx')

    # 读取数据
    df = pd.read_excel('附件1：样例数据.xlsx')

    # 1. 特征工程（不再创建主观风险标签）
    df = feature_engineering(df)

    # 2. 准备特征和二分类标签
    feature_cols = [
        '平和质', '气虚质', '阳虚质', '阴虚质', '痰湿质',
        '湿热质', '血瘀质', '气郁质', '特禀质',
        'ADL总分', 'IADL总分', '活动量表总分（ADL总分+IADL总分）',
        'HDL-C（高密度脂蛋白）', 'LDL-C（低密度脂蛋白）',
        'TG（甘油三酯）', 'TC（总胆固醇）',
        '空腹血糖', '血尿酸', 'BMI',
        '年龄组', '性别', '吸烟史', '饮酒史',
        '血脂综合指数', '体质偏颇度', 'ADL_IADL_比值',
        '代谢风险', '年龄_痰湿交互'
    ]

    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols].fillna(df[feature_cols].median())

    # 使用原始的二分类标签
    y_binary = df['高血脂症二分类标签']

    print(f"\n特征数量: {len(feature_cols)}")
    print(f"样本数量: {len(X)}")
    print(f"二分类分布: {Counter(y_binary)}")

    # 记录特征信息
    if result_logger:
        feature_info = pd.DataFrame({
            '序号': range(1, len(feature_cols) + 1),
            '特征名称': feature_cols
        })
        result_logger.log('特征列表', f'共{len(feature_cols)}个特征',
                          f"二分类任务：高血脂={sum(y_binary == 1)}, 正常={sum(y_binary == 0)}", feature_info)

    # 3. 训练二分类模型并基于概率定义三级风险
    results, best_model_name = train_binary_models_and_define_risk(X, y_binary, feature_cols)

    # 4. 为整个数据集预测概率并定义风险等级
    best_model = results[best_model_name]['model']
    scaler = results[best_model_name]['scaler']

    X_scaled = scaler.transform(X)
    df['高血脂概率'] = best_model.predict_proba(X_scaled)[:, 1]

    # 基于概率定义三级风险
    df = define_risk_levels_by_probability(df, prob_col='高血脂概率', threshold_high=0.7, threshold_low=0.3)

    # 5. 分析三类风险人群特征
    risk_analysis = analyze_risk_groups_by_probability(df)

    # 6. 可视化
    visualize_binary_results(df, results, best_model_name, feature_cols)

    # 7. 保存结果
    output_cols = ['样本ID', '高血脂症二分类标签', '高血脂概率', '风险等级', '风险等级标签']
    output_df = df[output_cols]
    output_df.to_csv('问题2_风险预警结果_二分类概率分级.csv', index=False, encoding='utf-8-sig')

    if result_logger:
        result_logger.log('最终输出', '样本预测结果（概率+分级）',
                          f"共预测{len(output_df)}个样本\n包含：二分类标签、高血脂概率、三级风险等级",
                          output_df.head(20))

        result_logger.save_to_excel()

    print("\n结果已保存到：问题2_风险预警结果_二分类概率分级.csv")
    print(f"最佳模型: {best_model_name}")
    print(f"三级风险分布:\n{df['风险等级标签'].value_counts()}")
