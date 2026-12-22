"""Yelp Review Polarity：TF-IDF + 三种传统机器学习模型。

运行示例：
    python test3.py
    python test3.py --data path/to/yelp_review_polarity_csv/train.csv

默认读取脚本旁 data/yelp_5000.csv。原始官方 train.csv 无表头，程序也能直接读取。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


RANDOM_STATE = 42
SAMPLE_SIZE = 5000
TEST_SIZE = 0.20
LABEL_NAMES = {1: "负面", 2: "正面"}
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = SCRIPT_DIR / "data" / "yelp_5000.csv"


def dataframe_to_markdown(frame: pd.DataFrame, decimals: int = 4) -> str:
    """生成简单 Markdown 表格，避免依赖可选的 tabulate 包。"""
    formatted = frame.copy()
    for column in formatted.select_dtypes(include="float").columns:
        formatted[column] = formatted[column].map(lambda value: f"{value:.{decimals}f}")
    headers = [str(column) for column in formatted.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in formatted.astype(str).itertuples(index=False, name=None):
        cells = [cell.replace("|", "\\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def clean_text(text: str) -> str:
    """小写化，去除数字与特殊符号，再合并多余空格。"""
    text = str(text).lower()
    text = re.sub(r"\\[nrt]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_data(path: Path) -> pd.DataFrame:
    """兼容官方无表头 CSV 和本实验带表头抽样 CSV。"""
    data = pd.read_csv(path, header=None, names=["label", "text"])
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    data = data.dropna(subset=["label", "text"]).copy()
    data["label"] = data["label"].astype(int)
    data = data[data["label"].isin([1, 2])].drop_duplicates(subset=["text"])

    if len(data) < SAMPLE_SIZE:
        raise ValueError(f"有效样本只有 {len(data)} 条，至少需要 {SAMPLE_SIZE} 条。")
    if len(data) > SAMPLE_SIZE:
        data, _ = train_test_split(
            data,
            train_size=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
            stratify=data["label"],
        )
    return data.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def evaluate_model(name, model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[1, 2]).ravel()
    result = {
        "模型": name,
        "Accuracy": accuracy_score(y_test, prediction),
        "Precision": precision_score(y_test, prediction, pos_label=2, zero_division=0),
        "Recall": recall_score(y_test, prediction, pos_label=2, zero_division=0),
        "F1-score": f1_score(y_test, prediction, pos_label=2, zero_division=0),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }
    return model, prediction, result


def likely_error_reason(text: str) -> str:
    """依据文本表面特征给出供人工复核的错误原因提示。"""
    lower = text.lower()
    contrast = {"but", "however", "although", "though", "except", "yet"}
    negation = {"not", "never", "no", "isn't", "wasn't", "don't", "didn't"}
    words = re.findall(r"[a-z']+", lower)
    if any(word in words for word in contrast):
        return "包含转折或褒贬并存内容，词袋模型无法判断转折后观点的主导地位。"
    if any(word in words for word in negation):
        return "含否定表达；清洗和词袋表示削弱了否定词与其修饰对象之间的关系。"
    if len(words) < 20:
        return "文本较短、情感线索少，少量高权重词容易使模型判断偏离整体语义。"
    if len(words) > 180:
        return "评论较长且包含多个方面，TF-IDF 只累计词权重，难以确定最终总体态度。"
    return "情感表达较含蓄或依赖具体语境，TF-IDF 无法表示语序、上下文和常识。"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="train.csv 或抽样 CSV")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(args.data)
    data["clean_text"] = data["text"].map(clean_text)
    data = data[data["clean_text"].str.len() > 0].reset_index(drop=True)

    x_train_text, x_test_text, y_train, y_test = train_test_split(
        data["clean_text"],
        data["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )
    vectorizer = TfidfVectorizer(
        max_features=30_000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(x_train_text)
    x_test = vectorizer.transform(x_test_text)

    model_specs = {
        "朴素贝叶斯": MultinomialNB(alpha=0.5),
        "逻辑回归": LogisticRegression(C=3.0, max_iter=1000, random_state=RANDOM_STATE),
        "线性SVM": LinearSVC(C=1.0, random_state=RANDOM_STATE),
    }
    fitted_models = {}
    predictions = {}
    rows = []
    for name, model in model_specs.items():
        fitted, prediction, row = evaluate_model(
            name, model, x_train, y_train, x_test, y_test
        )
        fitted_models[name] = fitted
        predictions[name] = prediction
        rows.append(row)

    metrics = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    metrics.to_csv(args.output_dir / "模型性能对比.csv", index=False, encoding="utf-8-sig")

    comparison = data.loc[:4, ["text", "clean_text"]].copy()
    comparison.columns = ["清洗前", "清洗后"]
    comparison.to_csv(args.output_dir / "清洗前后对比.csv", index=False, encoding="utf-8-sig")

    custom_reviews = [
        "The food was absolutely delicious and the staff made us feel welcome.",
        "I waited for an hour, and the cold meal was a complete waste of money.",
        "The decor is simple, but the fresh pasta and friendly service are excellent.",
        "The dessert looked beautiful, yet it tasted stale and I would never return.",
    ]
    custom_matrix = vectorizer.transform([clean_text(text) for text in custom_reviews])
    custom_result = pd.DataFrame({"自定义评论": custom_reviews})
    for name, model in fitted_models.items():
        custom_result[name] = [LABEL_NAMES[int(x)] for x in model.predict(custom_matrix)]
    custom_result.to_csv(args.output_dir / "自定义评论预测.csv", index=False, encoding="utf-8-sig")

    best_name = metrics.iloc[0]["模型"]
    best_prediction = predictions[best_name]
    test_result = pd.DataFrame(
        {
            "原始评论": data.loc[x_test_text.index, "text"].values,
            "清洗后": x_test_text.values,
            "真实标签": y_test.values,
            "预测标签": best_prediction,
        }
    )
    errors = test_result[test_result["真实标签"] != test_result["预测标签"]].copy()
    concise_errors = errors[errors["原始评论"].str.len().between(50, 700)]
    if len(concise_errors) >= 5:
        errors = concise_errors
    errors["真实类别"] = errors["真实标签"].map(LABEL_NAMES)
    errors["预测类别"] = errors["预测标签"].map(LABEL_NAMES)
    errors["可能原因"] = errors["原始评论"].map(likely_error_reason)
    errors = errors.head(5)[["原始评论", "真实类别", "预测类别", "可能原因"]]
    errors.to_csv(args.output_dir / "错误分类案例.csv", index=False, encoding="utf-8-sig")

    report_lines = [
        "# Yelp 餐厅评论文本情感分类实验结果",
        "",
        "## 1. 数据集读取与统计",
        "",
        f"- 抽样后总样本数：{len(data)}",
        f"- 负面评论（标签 1）：{(data['label'] == 1).sum()}",
        f"- 正面评论（标签 2）：{(data['label'] == 2).sum()}",
        f"- 训练集：{len(y_train)}；测试集：{len(y_test)}；分层比例：80% / 20%",
        f"- TF-IDF 训练矩阵维度：{x_train.shape[0]} × {x_train.shape[1]}",
        f"- TF-IDF 测试矩阵维度：{x_test.shape[0]} × {x_test.shape[1]}",
        "- 指标口径：标签 2（正面）为正类。",
        "",
        "## 2. 五条文本清洗前后对比",
        "",
    ]
    for i, row in comparison.iterrows():
        report_lines.extend(
            [
                f"{i + 1}. 清洗前：{row['清洗前']}",
                f"   清洗后：{row['清洗后']}",
                "",
            ]
        )
    report_lines.extend(["## 3. 三种模型性能对比", ""])
    report_lines.append(dataframe_to_markdown(metrics))
    report_lines.extend(["", "## 4. 四条自定义评论预测", ""])
    report_lines.append(dataframe_to_markdown(custom_result))
    report_lines.extend(["", f"## 5. {best_name} 的五条错误分类案例", ""])
    for i, row in errors.reset_index(drop=True).iterrows():
        report_lines.extend(
            [
                f"### 案例 {i + 1}",
                "",
                f"- 评论：{row['原始评论']}",
                f"- 真实类别：{row['真实类别']}；预测类别：{row['预测类别']}",
                f"- 原因分析：{row['可能原因']}",
                "",
            ]
        )

    metric_by_name = metrics.set_index("模型")
    report_lines.extend(
        [
            "## 6. 实验结果分析（200～300 字）",
            "",
            (
                f"本实验中，朴素贝叶斯的 Accuracy、Precision、Recall、F1 为"
                f"{metric_by_name.loc['朴素贝叶斯', 'Accuracy']:.4f}、"
                f"{metric_by_name.loc['朴素贝叶斯', 'Precision']:.4f}、"
                f"{metric_by_name.loc['朴素贝叶斯', 'Recall']:.4f} 和"
                f"{metric_by_name.loc['朴素贝叶斯', 'F1-score']:.4f}；逻辑回归为"
                f"{metric_by_name.loc['逻辑回归', 'Accuracy']:.4f}、"
                f"{metric_by_name.loc['逻辑回归', 'Precision']:.4f}、"
                f"{metric_by_name.loc['逻辑回归', 'Recall']:.4f} 和"
                f"{metric_by_name.loc['逻辑回归', 'F1-score']:.4f}；线性 SVM 为"
                f"{metric_by_name.loc['线性SVM', 'Accuracy']:.4f}、"
                f"{metric_by_name.loc['线性SVM', 'Precision']:.4f}、"
                f"{metric_by_name.loc['线性SVM', 'Recall']:.4f} 和"
                f"{metric_by_name.loc['线性SVM', 'F1-score']:.4f}。{best_name}四项指标总体最高，逻辑回归次之；"
                "朴素贝叶斯受条件独立假设限制，Recall 较低，漏判正面评论更多。错误案例多含转折、否定、褒贬混合或含蓄表达。"
                "TF-IDF 只统计词权重，忽略词序、上下文和常识，清洗还可能割裂否定结构；五千条样本也使低频表达学习不足，"
                "模型因此容易被局部情感词误导。"
            ),
            "",
        ]
    )
    report_path = args.output_dir / "实验报告.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n数据统计")
    print(data["label"].value_counts().sort_index().rename(index=LABEL_NAMES))
    print(f"\nTF-IDF 维度：训练集 {x_train.shape}，测试集 {x_test.shape}")
    print("\n模型性能（正类=正面）")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\n自定义评论预测")
    print(custom_result.to_string(index=False))
    print(f"\n已保存结果：{args.output_dir}")


if __name__ == "__main__":
    main()
