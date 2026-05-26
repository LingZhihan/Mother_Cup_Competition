import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import warnings
import matplotlib

matplotlib.use('TkAgg')  # 或 'Agg'（无图形界面，仅保存图片时用）
import matplotlib.pyplot as plt

# 解决 plt.show() 字体不显示、方框乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
warnings.filterwarnings('ignore')

# ==================== 新增：导入SMOTE和高级采样方法 ====================
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTETomek
from collections import Counter

# ==================== 新增：导入LightGBM ====================
try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("警告：LightGBM未安装，将跳过该模型。请运行：pip install lightgbm")

# ==================== 新增：导入openpyxl用于Excel操作 ====================
try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils.dataframe import dataframe_to_rows

    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    print("警告：openpyxl未安装，Excel美化功能受限。请运行：pip install openpyxl")


# ==================== 新增：结果记录器类 ====================

class ResultLogger:
    """
    捕获所有打印输出并保存到Excel，方便论文使用
    """

    def __init__(self, filename='问题2_分析结果.xlsx'):
        self.filename = filename
        self.sheets = {}  # 存储各个sheet的数据
        self.current_sheet = '摘要'
        self.text_buffer = []  # 临时文本缓冲区

    def log(self, sheet_name, title, content, df=None):
        """
        记录一条结果

        Parameters:
            sheet_name: Excel sheet名称
            title: 小标题
            content: 文本内容（字符串或多行字符串）
            df: 可选的DataFrame表格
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
        将所有记录保存到Excel文件
        """
        with pd.ExcelWriter(self.filename, engine='openpyxl') as writer:
            # 第一个sheet：目录索引
            toc_data = []
            for sheet_name in self.sheets.keys():
                toc_data.append({'分析章节': sheet_name, '内容数量': len(self.sheets[sheet_name])})
            toc_df = pd.DataFrame(toc_data)
            toc_df.to_excel(writer, sheet_name='目录索引', index=False)

            # 为每个sheet创建详细内容
            for sheet_name, entries in self.sheets.items():
                # 准备数据
                rows = []
                max_df_cols = 0

                for entry in entries:
                    # 添加标题行
                    rows.append({
                        '类型': '标题',
                        '内容': entry['title'],
                        '备注': ''
                    })

                    # 添加文本内容
                    if isinstance(entry['content'], str):
                        content_lines = entry['content'].strip().split('\n')
                        for line in content_lines:
                            rows.append({
                                '类型': '文本',
                                '内容': line,
                                '备注': ''
                            })

                    # 添加DataFrame
                    if entry['dataframe'] is not None:
                        df = entry['dataframe']
                        max_df_cols = max(max_df_cols, len(df.columns))

                        # 添加列名
                        header_row = {'类型': '表格头', '内容': ' | '.join(df.columns)}
                        for i, col in enumerate(df.columns):
                            header_row[f'col_{i}'] = col
                        rows.append(header_row)

                        # 添加数据行
                        for idx, row in df.iterrows():
                            data_row = {
                                '类型': '表格数据',
                                '内容': ' | '.join([str(v) for v in row.values]),
                                '备注': f'行{idx}'
                            }
                            for i, (col, val) in enumerate(row.items()):
                                data_row[f'col_{i}'] = val
                            rows.append(data_row)

                    # 添加空行分隔
                    rows.append({'类型': '分隔', '内容': '', '备注': ''})

                # 创建DataFrame并保存
                result_df = pd.DataFrame(rows)
                # 确保列顺序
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

        # 生成简化版纯数据Excel（方便直接复制图表）
        self._save_clean_data_excel()

    def _save_clean_data_excel(self):
        """
        生成简化版Excel，只包含纯数据表格，方便论文直接使用
        """
        clean_filename = self.filename.replace('.xlsx', '_纯数据表格.xlsx')

        with pd.ExcelWriter(clean_filename, engine='openpyxl') as writer:
            sheet_count = 0
            for sheet_name, entries in self.sheets.items():
                for entry in entries:
                    if entry['dataframe'] is not None:
                        df = entry['dataframe'].copy()
                        safe_name = f"{sheet_name[:20]}_{entry['title'][:10]}_{sheet_count}"
                        safe_name = safe_name[:31]  # Excel限制
                        df.to_excel(writer, sheet_name=safe_name, index=False)
                        sheet_count += 1

            # 如果没有数据表，创建一个提示sheet
            if sheet_count == 0:
                pd.DataFrame({'提示': ['没有找到可导出的数据表格']}).to_excel(
                    writer, sheet_name='无数据', index=False)

        print(f"纯数据表格已保存到：{clean_filename}")


# ==================== 全局结果记录器（模块级别变量） ====================
result_logger = None


# ==================== 1. 构建三级风险标签 ====================

def create_risk_labels(df):
    """
    根据题目提示构建三级风险标签：
    - 高风险：血脂异常且痰湿积分≥60，或血脂正常但痰湿积分≥80且活动量表<40
    - 中风险：其他中间状态
    - 低风险：血脂正常且痰湿积分<40且活动量表≥60
    """

    # 血脂异常判断（根据临床标准）
    df['血脂异常'] = (
            (df['TC（总胆固醇）'] > 6.2) |
            (df['TG（甘油三酯）'] > 1.7) |
            (df['LDL-C（低密度脂蛋白）'] > 3.1) |
            (df['HDL-C（高密度脂蛋白）'] < 1.04)
    ).astype(int)

    # 三级风险判定
    conditions = [
        # 高风险
        ((df['血脂异常'] == 1) & (df['痰湿质'] >= 60)) |
        ((df['血脂异常'] == 0) & (df['痰湿质'] >= 80) &
         (df['活动量表总分（ADL总分+IADL总分）'] < 40)),

        # 低风险
        (df['血脂异常'] == 0) & (df['痰湿质'] < 40) &
        (df['活动量表总分（ADL总分+IADL总分）'] >= 60)
    ]

    choices = [2, 0]  # 2=高风险, 0=低风险

    df['风险等级'] = np.select(conditions, choices, default=1)  # 1=中风险

    # 标签映射
    risk_map = {0: '低风险', 1: '中风险', 2: '高风险'}
    df['风险等级标签'] = df['风险等级'].map(risk_map)

    # 统计信息
    risk_counts = df['风险等级标签'].value_counts()
    class_dist = Counter(df['风险等级'])

    content = f"""风险等级分布：
{risk_counts.to_string()}

类别编码分布：
{class_dist}

判定规则：
- 高风险（2）：血脂异常且痰湿积分≥60，或血脂正常但痰湿积分≥80且活动量表<40
- 中风险（1）：其他中间状态
- 低风险（0）：血脂正常且痰湿积分<40且活动量表≥60"""

    # 记录到logger
    global result_logger
    if result_logger:
        result_logger.log('风险标签构建', '三级风险等级分布', content,
                          pd.DataFrame({
                              '风险等级': risk_counts.index,
                              '样本数': risk_counts.values,
                              '占比(%)': (risk_counts.values / len(df) * 100).round(2)
                          }))

    print("风险等级分布：")
    print(risk_counts)
    print(f"类别分布: {class_dist}")

    return df


# ==================== 2. 特征工程 ====================

def feature_engineering(df):
    """构建衍生特征"""

    # 血脂综合指数
    df['血脂综合指数'] = (
                           df['TC（总胆固醇）'] / 6.2 +
                           df['TG（甘油三酯）'] / 1.7 +
                           df['LDL-C（低密度脂蛋白）'] / 3.1 -
                           df['HDL-C（高密度脂蛋白）'] / 1.04
                   ) / 4

    # 体质偏颇度（非平和质的体质积分之和）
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

    # 记录特征工程结果
    global result_logger
    if result_logger:
        feature_info = pd.DataFrame({
            '衍生特征': ['血脂综合指数', '体质偏颇度', 'ADL_IADL_比值', '代谢风险', '年龄_痰湿交互'],
            '计算方式': [
                '(TC/6.2 + TG/1.7 + LDL/3.1 - HDL/1.04)/4',
                'sum(气虚+阳虚+阴虚+痰湿+湿热+血瘀+气郁+特禀)',
                'ADL总分/(IADL总分+1)',
                'I(BMI>24) + I(血糖>6.1) + I(TG>1.7) + I(HDL<1.04)',
                '年龄组 * 痰湿质'
            ],
            '用途': ['综合血脂评估', '体质偏颇程度', '活动能力结构', '代谢综合征筛查', '年龄体质交互效应']
        })
        result_logger.log('特征工程', '衍生特征构建',
                          f"构建了5个衍生特征，详见表格", feature_info)

    return df


# ==================== 3. 多模型对比（修改SMOTE策略处理中风险过大） ====================

def train_and_compare_models(X, y):
    """
    训练并对比多个模型
    修改：针对中风险样本占比过大，使用自定义SMOTE策略
    """

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 打印原始分布
    print(f"\n原始训练集分布: {Counter(y_train)}")
    print(f"原始测试集分布: {Counter(y_test)}")

    # 记录数据划分
    global result_logger
    if result_logger:
        split_info = pd.DataFrame({
            '数据集': ['训练集', '测试集'],
            '低风险': [sum(y_train == 0), sum(y_test == 0)],
            '中风险': [sum(y_train == 1), sum(y_test == 1)],
            '高风险': [sum(y_train == 2), sum(y_test == 2)],
            '总计': [len(y_train), len(y_test)]
        })
        result_logger.log('数据划分', '训练集/测试集分布',
                          f"训练集样本数: {len(y_train)}\n测试集样本数: {len(y_test)}\n划分比例: 80%/20%",
                          split_info)

    # 标准化（先标准化，再SMOTE）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ==================== 修改：自定义SMOTE采样策略 ====================
    # 分析原始分布
    counter = Counter(y_train)
    print(f"\n原始训练集类别分布: {counter}")

    # 策略：不过度采样中风险，适当提升低风险和高风险
    # 目标：中风险保持最多，但低风险和高风险提升到中风险的60-80%
    max_count = max(counter.values())  # 中风险数量
    target_count_low = int(max_count * 0.7)  # 低风险目标：中风险的70%
    target_count_high = int(max_count * 0.7)  # 高风险目标：中风险的70%
    target_count_mid = max_count  # 中风险保持不变

    # 确保不低于原始数量
    target_count_low = max(target_count_low, counter[0])
    target_count_high = max(target_count_high, counter[2])

    sampling_strategy = {
        0: target_count_low,  # 低风险
        1: target_count_mid,  # 中风险（不变化）
        2: target_count_high  # 高风险
    }

    print(f"SMOTE目标分布: {sampling_strategy}")

    # 应用SMOTE
    smote = SMOTE(random_state=42, k_neighbors=5, sampling_strategy=sampling_strategy)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

    print(f"\nSMOTE后训练集分布: {Counter(y_train_resampled)}")
    print(f"生成样本数: {len(X_train_resampled) - len(X_train_scaled)}")

    # 记录SMOTE结果
    if result_logger:
        smote_info = pd.DataFrame({
            '类别': ['低风险(0)', '中风险(1)', '高风险(2)'],
            'SMOTE前': [counter[0], counter[1], counter[2]],
            'SMOTE后': [sum(y_train_resampled == 0), sum(y_train_resampled == 1), sum(y_train_resampled == 2)],
            '生成样本': [sum(y_train_resampled == 0) - counter[0],
                     sum(y_train_resampled == 1) - counter[1],
                     sum(y_train_resampled == 2) - counter[2]],
            '目标策略': [f"中风险的70%", f"保持不变", f"中风险的70%"]
        })
        result_logger.log('数据平衡', '自定义SMOTE采样结果',
                          f"针对中风险占比过大的自定义采样策略\n" +
                          f"低风险和高风险提升至中风险的70%\n" +
                          f"SMOTE后训练集总样本数: {len(y_train_resampled)}",
                          smote_info)

    # ==================== 新增：对比不同采样策略 ====================
    print(f"\n{'=' * 60}")
    print("对比不同采样策略的效果...")
    print(f"{'=' * 60}")

    sampling_methods = {
        '无采样': (X_train_scaled, y_train),
        '自定义SMOTE': (X_train_resampled, y_train_resampled),
    }

    # 尝试BorderlineSMOTE
    try:
        bl_smote = BorderlineSMOTE(random_state=42, k_neighbors=5, sampling_strategy=sampling_strategy)
        X_train_bl, y_train_bl = bl_smote.fit_resample(X_train_scaled, y_train)
        sampling_methods['BorderlineSMOTE'] = (X_train_bl, y_train_bl)
        print(f"BorderlineSMOTE后分布: {Counter(y_train_bl)}")
    except Exception as e:
        print(f"BorderlineSMOTE失败: {e}")

    # 定义模型
    models = {
        '逻辑回归': LogisticRegression(multi_class='multinomial',
                                   solver='lbfgs', max_iter=1000),
        '随机森林': RandomForestClassifier(n_estimators=200, max_depth=10,
                                       random_state=42),
        '梯度提升': GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                           random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=5,
                                     learning_rate=0.1, random_state=42,
                                     use_label_encoder=False, eval_metric='mlogloss')
    }

    # 添加LightGBM（如果可用）
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            verbose=-1,
            n_jobs=-1
        )

    # ==================== 新增：对比采样策略 × 模型 ====================
    all_results = {}

    for sample_name, (X_sample, y_sample) in sampling_methods.items():
        print(f"\n{'=' * 60}")
        print(f"采样策略: {sample_name}")
        print(f"分布: {Counter(y_sample)}")
        print(f"{'=' * 60}")

        sample_results = {}

        for model_name, model in models.items():
            print(f"\n  训练 {model_name}...")

            # 交叉验证
            cv_scores = cross_val_score(model, X_sample, y_sample,
                                        cv=StratifiedKFold(5), scoring='f1_macro')

            # 训练
            model.fit(X_sample, y_sample)

            # 在原始测试集上评估
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)

            # 计算指标
            test_f1_macro = f1_score(y_test, y_pred, average='macro')
            test_f1_weighted = f1_score(y_test, y_pred, average='weighted')

            print(f"    CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            print(f"    Test F1 Macro: {test_f1_macro:.4f}")

            sample_results[model_name] = {
                'model': model,
                'cv_score': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_f1_macro': test_f1_macro,
                'test_f1_weighted': test_f1_weighted,
                'test_pred': y_pred,
                'test_prob': y_prob,
            }

        all_results[sample_name] = sample_results

    # 选择最佳组合（使用自定义SMOTE的结果）
    best_sampling = '自定义SMOTE' if '自定义SMOTE' in all_results else '无采样'
    results = all_results[best_sampling]

    # 选择最佳模型
    best_model_name = max(results, key=lambda x: results[x]['cv_score'] - 0.5 * results[x]['cv_std'])

    # 构建对比表格
    comparison_data = []
    for sample_name, sample_results in all_results.items():
        for model_name, res in sample_results.items():
            comparison_data.append({
                '采样策略': sample_name,
                '模型': model_name,
                'CV F1': f"{res['cv_score']:.4f}",
                'CV Std': f"{res['cv_std']:.4f}",
                'Test F1 Macro': f"{res['test_f1_macro']:.4f}",
                'Test F1 Weighted': f"{res['test_f1_weighted']:.4f}",
                '综合得分': f"{res['cv_score'] - 0.5 * res['cv_std']:.4f}"
            })
    comparison_df = pd.DataFrame(comparison_data)

    # 记录对比结果
    if result_logger:
        result_logger.log('采样策略对比', '不同采样策略 × 模型性能对比',
                          f"最佳组合: {best_sampling} + {best_model_name}\n" +
                          f"对比了 {len(sampling_methods)} 种采样策略 × {len(models)} 种模型",
                          comparison_df)

        # 最佳模型详细报告
        best_report = classification_report(y_test, results[best_model_name]['test_pred'],
                                            target_names=['低风险', '中风险', '高风险'],
                                            output_dict=True)
        report_df = pd.DataFrame(best_report).transpose()
        result_logger.log('最佳模型', f'{best_sampling}+{best_model_name}详细评估',
                          f"最佳采样策略: {best_sampling}\n最佳模型: {best_model_name}\n" +
                          f"CV F1: {results[best_model_name]['cv_score']:.4f}\n" +
                          f"Test F1 Macro: {results[best_model_name]['test_f1_macro']:.4f}",
                          report_df)

    print(f"\n{'=' * 60}")
    print("最佳组合:")
    print(f"  采样策略: {best_sampling}")
    print(f"  模型: {best_model_name}")
    print(f"  CV F1: {results[best_model_name]['cv_score']:.4f}")
    print(f"  Test F1 Macro: {results[best_model_name]['test_f1_macro']:.4f}")
    print(f"{'=' * 60}")

    # 打印所有对比
    print(f"\n所有采样策略 × 模型对比：")
    print(comparison_df.to_string(index=False))

    # 准备返回结果（保持原有格式）
    final_results = {}
    for name, res in results.items():
        final_results[name] = {
            'model': res['model'],
            'scaler': scaler,
            'cv_score': res['cv_score'],
            'cv_std': res['cv_std'],
            'test_f1_macro': res['test_f1_macro'],
            'test_f1_weighted': res['test_f1_weighted'],
            'test_pred': res['test_pred'],
            'test_prob': res['test_prob'],
            'X_test': X_test_scaled,
            'y_test': y_test,
            'X_train_resampled': X_train_resampled,
            'y_train_resampled': y_train_resampled,
            'sampling_strategy': best_sampling
        }

    return final_results, best_model_name


# ==================== 4. 阈值优化与规则提取 ====================

def optimize_thresholds_and_extract_rules(df, model, scaler, feature_names):
    """优化风险分层阈值，提取高风险人群特征组合"""

    X = df[feature_names].fillna(df[feature_names].median())
    X_scaled = scaler.transform(X)

    # 预测概率
    probas = model.predict_proba(X_scaled)

    # 分析各风险等级的特征分布
    df['预测风险'] = model.predict(X_scaled)
    df['高风险概率'] = probas[:, 2]
    df['中风险概率'] = probas[:, 1]
    df['低风险概率'] = probas[:, 0]

    # 高风险人群特征分析
    high_risk = df[df['预测风险'] == 2]
    mid_risk = df[df['预测风险'] == 1]
    low_risk = df[df['预测风险'] == 0]

    print(f"\n高风险人群数量: {len(high_risk)}")
    print(f"高风险人群占比: {len(high_risk) / len(df) * 100:.2f}%")

    # 记录风险分层结果
    global result_logger
    if result_logger:
        risk_dist = pd.DataFrame({
            '风险等级': ['低风险', '中风险', '高风险'],
            '样本数': [len(low_risk), len(mid_risk), len(high_risk)],
            '占比(%)': [len(low_risk) / len(df) * 100, len(mid_risk) / len(df) * 100, len(high_risk) / len(df) * 100]
        })
        result_logger.log('风险分层', '模型预测风险分布',
                          f"高风险人群: {len(high_risk)}人 ({len(high_risk) / len(df) * 100:.2f}%)\n" +
                          f"中风险人群: {len(mid_risk)}人 ({len(mid_risk) / len(df) * 100:.2f}%)\n" +
                          f"低风险人群: {len(low_risk)}人 ({len(low_risk) / len(df) * 100:.2f}%)",
                          risk_dist)

    # 核心特征组合（使用决策树规则提取）
    from sklearn.tree import DecisionTreeClassifier, export_text

    # 用决策树提取规则
    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20)
    dt.fit(X, df['预测风险'] == 2)  # 二分类：是否高风险

    # 提取规则
    tree_rules = export_text(dt, feature_names=feature_names)
    print("\n高风险人群决策规则：")
    print(tree_rules[:2000])  # 打印前2000字符

    # 记录决策规则
    if result_logger:
        result_logger.log('规则提取', '高风险人群决策规则',
                          f"决策树深度: 4\n最小叶节点样本: 20\n\n规则文本:\n{tree_rules[:2000]}")

    # 手动统计高频特征组合
    print("\n高风险人群典型特征：")
    key_features = ['痰湿质', '活动量表总分（ADL总分+IADL总分）',
                    'TC（总胆固醇）', 'TG（甘油三酯）', 'LDL-C（低密度脂蛋白）',
                    'BMI', '年龄组']

    high_risk_features = []
    for feat in key_features:
        if feat in high_risk.columns:
            mean_val = high_risk[feat].mean()
            median_val = high_risk[feat].median()
            print(f"{feat}: 均值={mean_val:.2f}, 中位数={median_val:.2f}")
            high_risk_features.append({
                '特征': feat,
                '高风险组均值': round(mean_val, 2),
                '高风险组中位数': round(median_val, 2),
                '全样本均值': round(df[feat].mean(), 2)
            })

    if result_logger and high_risk_features:
        result_logger.log('特征分析', '高风险人群典型特征',
                          "高风险人群关键指标统计，与全样本对比",
                          pd.DataFrame(high_risk_features))

    # 特征组合识别
    print("\n核心特征组合识别：")

    # 组合1：痰湿+低活动量
    combo1 = (df['痰湿质'] >= 60) & (df['活动量表总分（ADL总分+IADL总分）'] < 40)
    combo1_high_risk_rate = (df[combo1]['预测风险'] == 2).mean() * 100 if combo1.sum() > 0 else 0
    print(f"痰湿≥60 + 活动量<40: {combo1.sum()}人, 高风险率={combo1_high_risk_rate:.1f}%")

    # 组合2：血脂异常+痰湿
    combo2 = (df['血脂异常'] == 1) & (df['痰湿质'] >= 60)
    combo2_high_risk_rate = (df[combo2]['预测风险'] == 2).mean() * 100 if combo2.sum() > 0 else 0
    print(f"血脂异常 + 痰湿≥60: {combo2.sum()}人, 高风险率={combo2_high_risk_rate:.1f}%")

    # 组合3：高BMI+高年龄+痰湿
    combo3 = (df['BMI'] >= 28) & (df['年龄组'] >= 3) & (df['痰湿质'] >= 50)
    combo3_high_risk_rate = (df[combo3]['预测风险'] == 2).mean() * 100 if combo3.sum() > 0 else 0
    print(f"BMI≥28 + 年龄≥60 + 痰湿≥50: {combo3.sum()}人, 高风险率={combo3_high_risk_rate:.1f}%")

    # 记录特征组合
    if result_logger:
        combo_df = pd.DataFrame({
            '特征组合': ['痰湿≥60 + 活动量<40', '血脂异常 + 痰湿≥60', 'BMI≥28 + 年龄≥60 + 痰湿≥50'],
            '满足人数': [combo1.sum(), combo2.sum(), combo3.sum()],
            '高风险率(%)': [round(combo1_high_risk_rate, 1),
                        round(combo2_high_risk_rate, 1),
                        round(combo3_high_risk_rate, 1)]
        })
        result_logger.log('特征组合', '核心高风险特征组合识别',
                          "三种关键特征组合的高风险识别率统计",
                          combo_df)

    return df, tree_rules


# ==================== 5. 可视化 ====================

def visualize_results(df, results, best_model_name):
    """可视化分析结果"""

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))  # 2行3列

    # 1. 风险等级分布
    risk_counts = df['风险等级标签'].value_counts()
    risk_counts.plot(kind='pie', ax=axes[0, 0],
                     autopct='%1.1f%%', startangle=90)
    axes[0, 0].set_title('风险等级分布')
    axes[0, 0].set_ylabel('')

    # 记录图表数据
    global result_logger
    if result_logger:
        result_logger.log('图表数据', '风险等级分布饼图数据',
                          "用于论文饼图的数据",
                          pd.DataFrame({
                              '风险等级': risk_counts.index,
                              '样本数': risk_counts.values,
                              '占比': (risk_counts.values / len(df) * 100).round(1)
                          }))

    # 2. 预测概率分布
    best_result = results[best_model_name]
    prob_df = pd.DataFrame(best_result['test_prob'],
                           columns=['低风险概率', '中风险概率', '高风险概率'])
    prob_df.plot(kind='hist', bins=30, alpha=0.5, ax=axes[0, 1])
    axes[0, 1].set_title(f"{best_model_name} 预测概率分布\n(采样策略: {best_result.get('sampling_strategy', 'N/A')})")
    axes[0, 1].set_xlabel('概率')

    # 3. 所有模型性能对比条形图
    model_names = list(results.keys())
    cv_scores = [results[name]['cv_score'] for name in model_names]
    test_scores = [results[name]['test_f1_macro'] for name in model_names]

    x_pos = np.arange(len(model_names))
    width = 0.35

    axes[0, 2].bar(x_pos - width / 2, cv_scores, width, label='CV F1', alpha=0.8)
    axes[0, 2].bar(x_pos + width / 2, test_scores, width, label='Test F1 Macro', alpha=0.8)
    axes[0, 2].set_xlabel('模型')
    axes[0, 2].set_ylabel('F1 Score')
    axes[0, 2].set_title('模型性能对比\n(使用自定义SMOTE)')
    axes[0, 2].set_xticks(x_pos)
    axes[0, 2].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 2].legend()
    axes[0, 2].set_ylim([0, 1])

    # 记录模型对比数据
    if result_logger:
        result_logger.log('图表数据', '模型性能对比条形图数据',
                          "用于论文条形图的数据",
                          pd.DataFrame({
                              '模型': model_names,
                              'CV F1': cv_scores,
                              'Test F1 Macro': test_scores
                          }))

    # 4. 特征重要性（最佳模型）
    model = best_result['model']
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_count = len(importances)
        feature_names_list = [f"feature_{i}" for i in range(feature_count)]
        importance = pd.Series(importances, index=feature_names_list)
    else:
        importance = pd.Series(np.abs(model.coef_[0]),
                               index=best_result['X_test'].shape[1])

    # 获取特征名
    feature_names = df.drop(['风险等级', '风险等级标签', '预测风险',
                             '高风险概率', '中风险概率', '低风险概率'],
                            axis=1, errors='ignore').columns

    importance.index = feature_names[:len(importance)]
    top15_importance = importance.sort_values(ascending=True).tail(15)
    top15_importance.plot(kind='barh', ax=axes[1, 0])
    axes[1, 0].set_title(f'{best_model_name} 特征重要性（Top 15）')

    # 记录特征重要性
    if result_logger:
        result_logger.log('图表数据', '特征重要性条形图数据',
                          f"{best_model_name} 特征重要性Top 15",
                          pd.DataFrame({
                              '特征': top15_importance.index,
                              '重要性得分': top15_importance.values
                          }))

    # 5. 混淆矩阵
    from sklearn.metrics import ConfusionMatrixDisplay
    cm = confusion_matrix(best_result['y_test'], best_result['test_pred'])
    ConfusionMatrixDisplay.from_predictions(
        best_result['y_test'], best_result['test_pred'],
        display_labels=['低风险', '中风险', '高风险'],
        ax=axes[1, 1], cmap='Blues'
    )
    axes[1, 1].set_title(f'{best_model_name} 混淆矩阵')

    # 记录混淆矩阵数据
    if result_logger:
        result_logger.log('图表数据', '混淆矩阵数据',
                          "混淆矩阵数值",
                          pd.DataFrame(cm,
                                       index=['实际低风险', '实际中风险', '实际高风险'],
                                       columns=['预测低风险', '预测中风险', '预测高风险']))

    # 6. ROC曲线（多分类One-vs-Rest）
    from sklearn.preprocessing import label_binarize

    y_test_bin = label_binarize(best_result['y_test'], classes=[0, 1, 2])
    y_prob = best_result['test_prob']

    colors = ['green', 'orange', 'red']
    class_names = ['低风险', '中风险', '高风险']
    roc_data = []

    for i, color, cls_name in zip(range(3), colors, class_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_test_bin[:, i], y_prob[:, i])
        axes[1, 2].plot(fpr, tpr, color=color, lw=2,
                        label=f'{cls_name} (AUC = {auc:.3f})')
        roc_data.append({'类别': cls_name, 'AUC': round(auc, 3)})

    axes[1, 2].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[1, 2].set_xlim([0.0, 1.0])
    axes[1, 2].set_ylim([0.0, 1.05])
    axes[1, 2].set_xlabel('False Positive Rate')
    axes[1, 2].set_ylabel('True Positive Rate')
    axes[1, 2].set_title(f'{best_model_name} ROC曲线')
    axes[1, 2].legend(loc='lower right')

    # 记录ROC数据
    if result_logger:
        result_logger.log('图表数据', 'ROC曲线AUC数据',
                          "各类别AUC值",
                          pd.DataFrame(roc_data))

    plt.tight_layout()
    plt.savefig('问题2_风险预警模型_自定义SMOTE.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==================== 主程序 ====================

if __name__ == "__main__":
    # 初始化结果记录器
    result_logger = ResultLogger('问题2_分析结果_自定义SMOTE.xlsx')

    # 读取数据
    df = pd.read_excel('附件1：样例数据.xlsx')

    # 1. 构建三级风险标签
    df = create_risk_labels(df)

    # 2. 特征工程
    df = feature_engineering(df)

    # 3. 准备特征
    feature_cols = [
        '平和质', '气虚质', '阳虚质', '阴虚质', '痰湿质',
        '湿热质', '血瘀质', '气郁质', '特禀质',
        'ADL总分', 'IADL总分', '活动量表总分（ADL总分+IADL总分）',
        'HDL-C（高密度脂蛋白）', 'LDL-C（低密度脂蛋白）',
        'TG（甘油三酯）', 'TC（总胆固醇）',
        '空腹血糖', '血尿酸', 'BMI',
        '年龄组', '性别', '吸烟史', '饮酒史',
        # 衍生特征
        '血脂综合指数', '体质偏颇度', 'ADL_IADL_比值',
        '代谢风险', '年龄_痰湿交互'
    ]

    # 筛选存在的列
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df['风险等级']

    # 记录特征信息
    feature_info_df = pd.DataFrame({
        '序号': range(1, len(feature_cols) + 1),
        '特征名称': feature_cols,
        '类型': ['体质指标'] * 9 + ['活动能力'] * 3 + ['血常规'] * 7 + ['基础信息'] * 4 + ['衍生特征'] * 5
    })
    result_logger.log('特征列表', f'共{len(feature_cols)}个特征',
                      f"最终用于建模的特征数量: {len(feature_cols)}",
                      feature_info_df)

    print(f"\n特征数量: {len(feature_cols)}")
    print(f"样本数量: {len(X)}")

    # 4. 训练对比模型（使用自定义SMOTE处理中风险过大）
    results, best_model_name = train_and_compare_models(X, y)

    # 5. 阈值优化与规则提取
    best_model = results[best_model_name]['model']
    best_scaler = results[best_model_name]['scaler']

    df, tree_rules = optimize_thresholds_and_extract_rules(
        df, best_model, best_scaler, feature_cols
    )

    # 6. 可视化
    visualize_results(df, results, best_model_name)

    # 7. 保存结果
    output_cols = ['样本ID', '风险等级标签', '预测风险',
                   '低风险概率', '中风险概率', '高风险概率']
    output_df = df[output_cols]
    output_df.to_csv('问题2_风险预警结果_自定义SMOTE.csv', index=False, encoding='utf-8-sig')

    # 记录最终输出
    result_logger.log('最终输出', '样本预测结果',
                      f"共预测{len(output_df)}个样本，包含风险等级和概率\n" +
                      f"使用采样策略: {results[best_model_name].get('sampling_strategy', 'N/A')}",
                      output_df.head(20))  # 只记录前20行示例

    # 保存所有结果到Excel
    result_logger.save_to_excel()

    print("\n结果已保存到：问题2_风险预警结果_自定义SMOTE.csv")
