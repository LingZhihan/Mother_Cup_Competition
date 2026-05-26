import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import auc
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.mixture import GaussianMixture  # <-- 新增 GMM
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
    def __init__(self, filename='问题2_分析结果_GMM聚类风险分级.xlsx'):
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
            toc_data = [{'分析章节': k, '内容数量': len(v)} for k, v in self.sheets.items()]
            pd.DataFrame(toc_data).to_excel(writer, sheet_name='目录索引', index=False)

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


# ==================== 1. 特征工程 ====================

def feature_engineering(df):
    df['血脂综合指数'] = (
                           df['TC（总胆固醇）'] / 6.2 +
                           df['TG（甘油三酯）'] / 1.7 +
                           df['LDL-C（低密度脂蛋白）'] / 3.1 -
                           df['HDL-C（高密度脂蛋白）'] / 1.04
                   ) / 4

    constitution_cols = ['气虚质', '阳虚质', '阴虚质', '痰湿质',
                         '湿热质', '血瘀质', '气郁质', '特禀质']
    df['体质偏颇度'] = df[constitution_cols].sum(axis=1)
    df['ADL_IADL_比值'] = df['ADL总分'] / (df['IADL总分'] + 1)

    df['代谢风险'] = (
            (df['BMI'] > 24).astype(int) +
            (df['空腹血糖'] > 6.1).astype(int) +
            (df['TG（甘油三酯）'] > 1.7).astype(int) +
            (df['HDL-C（高密度脂蛋白）'] < 1.04).astype(int)
    )
    df['年龄_痰湿交互'] = df['年龄组'] * df['痰湿质']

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


# ==================== 2. 【核心修改】GMM聚类自动划分三级风险 ====================
def define_risk_levels_by_gmm(df, prob_col='高血脂概率'):
    """
    完全客观：用GMM高斯混合模型对患病概率自动聚3类 = 高/中/低风险
    无任何人工阈值！
    """
    # 取出预测概率（二维格式要求）
    prob_values = df[prob_col].values.reshape(-1, 1)

    # GMM 聚 3 类
    gmm = GaussianMixture(n_components=3, random_state=42)
    df['风险聚类'] = gmm.fit_predict(prob_values)

    # 按聚类中心的概率均值自动排序 → 对应低、中、高
    cluster_means = df.groupby('风险聚类')[prob_col].mean().sort_values()
    risk_map = {
        cluster_means.index[0]: 0,  # 最低概率 = 低风险
        cluster_means.index[1]: 1,  # 中间概率 = 中风险
        cluster_means.index[2]: 2   # 最高概率 = 高风险
    }

    df['风险等级'] = df['风险聚类'].map(risk_map)
    df['风险等级标签'] = df['风险等级'].map({0: '低风险', 1: '中风险', 2: '高风险'})

    # 统计
    risk_counts = df['风险等级标签'].value_counts().sort_index()
    print("\n===== GMM聚类自动划分风险等级（完全客观）=====")
    print(risk_counts)
    print(f"\n高风险占比: {(df['风险等级'] == 2).mean() * 100:.1f}%")
    print(f"中风险占比: {(df['风险等级'] == 1).mean() * 100:.1f}%")
    print(f"低风险占比: {(df['风险等级'] == 0).mean() * 100:.1f}%")

    # 聚类阈值（自动算出）
    thresholds = sorted(df.groupby('风险等级')[prob_col].agg(['min', 'max']).values.tolist())
    print(f"\nGMM自动确定的概率区间：")
    print(f"低风险：≤ {thresholds[0][1]:.3f}")
    print(f"中风险：{thresholds[0][1]:.3f} ~ {thresholds[1][1]:.3f}")
    print(f"高风险：≥ {thresholds[1][1]:.3f}")

    global result_logger
    if result_logger:
        risk_dist = pd.DataFrame({
            '风险等级': risk_counts.index,
            '样本数': risk_counts.values,
            '占比(%)': (risk_counts.values / len(df) * 100).round(1)
        })
        content = f"""
【GMM高斯混合模型自动聚类分级】
无人工设定阈值，完全数据驱动
自动将患病概率聚为3类，对应：低、中、高风险

自动确定概率区间：
低风险：≤ {thresholds[0][1]:.3f}
中风险：{thresholds[0][1]:.3f} ~ {thresholds[1][1]:.3f}
高风险：≥ {thresholds[1][1]:.3f}

分布统计：
{risk_dist.to_string(index=False)}"""
        result_logger.log('风险分级', 'GMM聚类客观三级风险定义', content, risk_dist)

    return df


# ==================== 3. 训练二分类模型 ====================
def train_binary_models_and_define_risk(X, y_binary, feature_names):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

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

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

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
        cv_scores = cross_val_score(model, X_train_res, y_train_res,
                                    cv=StratifiedKFold(5), scoring='roc_auc')
        model.fit(X_train_res, y_train_res)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        test_auc = roc_auc_score(y_test, y_prob)
        print(f"  CV AUC: {cv_scores.mean():.4f}")
        print(f"  Test AUC: {test_auc:.4f}")

        results[name] = {
            'model': model,
            'cv_auc': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_auc': test_auc,
            'y_prob': y_prob,
            'scaler': scaler,
            'X_test': X_test_scaled,
            'y_test': y_test
        }

    best_model_name = max(results, key=lambda x: results[x]['cv_auc'])
    comparison_df = pd.DataFrame([
        {
            '模型': name,
            'CV AUC': f"{res['cv_auc']:.4f}",
            'CV Std': f"{res['cv_std']:.4f}",
            'Test AUC': f"{res['test_auc']:.4f}"
        }
        for name, res in results.items()
    ])

    print(f"\n{'=' * 60}")
    print("模型性能对比：")
    print(comparison_df.to_string(index=False))
    print(f"\n最佳模型: {best_model_name}")
    print(f"{'=' * 60}")

    if result_logger:
        result_logger.log('模型对比', '二分类模型性能对比',
                          f"最佳模型: {best_model_name}", comparison_df)

    return results, best_model_name


# ==================== 4. 风险人群分析 ====================
def analyze_risk_groups_by_gmm(df, prob_col='高血脂概率'):
    if '风险等级' not in df.columns:
        df = define_risk_levels_by_gmm(df, prob_col)

    print(f"\n{'=' * 60}")
    print("GMM聚类三类风险人群特征分析")
    print(f"{'=' * 60}")

    groups = {
        '高风险': df[df['风险等级'] == 2],
        '中风险': df[df['风险等级'] == 1],
        '低风险': df[df['风险等级'] == 0]
    }

    analysis_results = []
    for group_name, group_df in groups.items():
        print(f"\n{group_name}: {len(group_df)}人 ({len(group_df)/len(df)*100:.1f}%)")
        key_metrics = {
            '痰湿质': group_df['痰湿质'].mean(),
            'TC': group_df['TC（总胆固醇）'].mean(),
            'TG': group_df['TG（甘油三酯）'].mean(),
            'LDL-C': group_df['LDL-C（低密度脂蛋白）'].mean(),
            'HDL-C': group_df['HDL-C（高密度脂蛋白）'].mean(),
            'BMI': group_df['BMI'].mean(),
            '年龄组': group_df['年龄组'].mean(),
            '活动总分': group_df['活动量表总分（ADL总分+IADL总分）'].mean()
        }
        for k, v in key_metrics.items():
            print(f"  {k}: {v:.2f}")

        analysis_results.append({
            '风险组': group_name, '样本数': len(group_df), '占比(%)': round(len(group_df)/len(df)*100,1),
            **{k: round(v,2) for k,v in key_metrics.items()}
        })

    global result_logger
    if result_logger:
        analysis_df = pd.DataFrame(analysis_results)
        result_logger.log('风险特征', 'GMM聚类人群特征对比', "数据驱动分层，无主观干预", analysis_df)

    return pd.DataFrame(analysis_results)


# ==================== 5. 可视化 ====================
def visualize_binary_results(df, results, best_model_name, feature_names):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    best_result = results[best_model_name]

    # 概率分布
    axes[0,0].hist(best_result['y_prob'], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0,0].set_xlabel('高血脂概率')
    axes[0,0].set_ylabel('样本数')
    axes[0,0].set_title(f'{best_model_name} 预测概率分布（GMM自动分级）')

    # 风险分布饼图
    risk_counts = df['风险等级标签'].value_counts()
    colors = ['green','orange','red']
    risk_counts.plot(kind='pie', ax=axes[0,1], autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0,1].set_title('GMM聚类三级风险分布')
    axes[0,1].set_ylabel('')

    # ROC
    fpr, tpr, _ = roc_curve(best_result['y_test'], best_result['y_prob'])
    roc_auc = auc(fpr, tpr)
    axes[0,2].plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
    axes[0,2].plot([0,1],[0,1],'--',color='navy')
    axes[0,2].set_title(f'{best_model_name} ROC')
    axes[0,2].legend()

    # 特征重要性
    model = best_result['model']
    if hasattr(model, 'feature_importances_'):
        imp = model.feature_importances_
    else:
        imp = np.abs(model.coef_[0])

    imp_df = pd.DataFrame({'特征': feature_names, '重要性': imp}).sort_values('重要性').tail(15)
    imp_df.plot(kind='barh', x='特征', y='重要性', ax=axes[1,0])
    axes[1,0].set_title('特征重要性 Top15')

    # 混淆矩阵
    y_pred = (best_result['y_prob']>=0.5).astype(int)
    cm = confusion_matrix(best_result['y_test'], y_pred)
    ConfusionMatrixDisplay(cm, display_labels=['正常','高血脂']).plot(ax=axes[1,1], cmap='Blues')
    axes[1,1].set_title('二分类混淆矩阵')

    # 风险 vs 真实标签
    y_risk = df.loc[best_result['y_test'].index, '风险等级'].values
    risk_cm = np.array([
        [sum((y_risk==0)&(best_result['y_test']==0)), sum((y_risk==1)&(best_result['y_test']==0)), sum((y_risk==2)&(best_result['y_test']==0))],
        [sum((y_risk==0)&(best_result['y_test']==1)), sum((y_risk==1)&(best_result['y_test']==1)), sum((y_risk==2)&(best_result['y_test']==1))]
    ])
    axes[1,2].imshow(risk_cm, cmap='Blues')
    axes[1,2].set_xticks([0,1,2])
    axes[1,2].set_yticks([0,1])
    axes[1,2].set_xticklabels(['低','中','高'])
    axes[1,2].set_yticklabels(['实际正常','实际患病'])
    axes[1,2].set_title('GMM风险分级 vs 真实标签')

    for i in range(2):
        for j in range(3):
            axes[1,2].text(j,i,risk_cm[i,j],ha='center',va='center')

    plt.tight_layout()
    plt.savefig('问题2_GMM风险分级结果.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==================== 主程序 ====================
if __name__ == "__main__":
    result_logger = ResultLogger('问题2_分析结果_GMM聚类风险分级.xlsx')
    df = pd.read_excel('附件1：样例数据.xlsx')
    df = feature_engineering(df)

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
    y_binary = df['高血脂症二分类标签']

    results, best_model_name = train_binary_models_and_define_risk(X, y_binary, feature_cols)

    # 全数据集预测概率
    best_model = results[best_model_name]['model']
    scaler = results[best_model_name]['scaler']
    X_scaled = scaler.transform(X)
    df['高血脂概率'] = best_model.predict_proba(X_scaled)[:,1]

    # ========== 关键：GMM自动分3类风险 ==========
    df = define_risk_levels_by_gmm(df, prob_col='高血脂概率')

    # 分析
    analyze_risk_groups_by_gmm(df)
    visualize_binary_results(df, results, best_model_name, feature_cols)

    # 输出
    output_cols = ['样本ID', '高血脂症二分类标签', '高血脂概率', '风险等级', '风险等级标签']
    output_df = df[output_cols]
    output_df.to_csv('问题2_风险预警结果_GMM聚类.csv', index=False, encoding='utf-8-sig')

    if result_logger:
        result_logger.log('最终输出', 'GMM聚类风险预测结果',
                          f"共{len(output_df)}样本，无主观阈值，完全数据驱动",
                          output_df.head(20))
        result_logger.save_to_excel()

    print("\n最终结果已保存！")
    print(f"最佳模型：{best_model_name}")
    print(f"风险分布：\n{df['风险等级标签'].value_counts()}")