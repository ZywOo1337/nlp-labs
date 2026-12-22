"""
基于 PyTorch 神经网络的 Yelp 评论情感分类

运行方法（本机 Conda base 环境）：
    conda run -n base python test4.py

程序会在当前目录的 outputs 文件夹中生成：
    training_history.csv       每个 Epoch 的训练/验证指标
    loss_curve.png             Training / Validation Loss 曲线
    val_accuracy_curve.png     Validation Accuracy 曲线
    model_comparison.csv       神经网络与传统模型对比
    custom_predictions.csv     4 条自定义评论的预测结果
    experiment_results.json    完整的结构化实验结果
    experiment_output.txt      可直接查看的文本结果
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import tarfile
from pathlib import Path

# 部分 Windows Conda 环境同时含有多个 OpenMP 运行库。
# 在导入 numpy / sklearn / torch 前设置，避免本机实验环境中的重复加载报错。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------- 实验参数 ----------------------------
RANDOM_SEED = 42
SAMPLE_SIZE = 5_000
MAX_FEATURES = 5_000
HIDDEN_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 12
LEARNING_RATE = 1e-3

BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_PATH = BASE_DIR / "yelp_review_polarity_csv.tar"
OUTPUT_DIR = BASE_DIR / "outputs"


def set_random_seed(seed: int) -> None:
    """固定所有随机种子，保证实验可重复。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def clean_text(text: str) -> str:
    """转小写、去数字、去特殊符号并合并多余空格。"""
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def reservoir_sample_from_tar(
    archive_path: Path, sample_size: int, seed: int
) -> pd.DataFrame:
    """
    直接从 tar 压缩包中使用蓄水池抽样，无需解压全部数据。
    Yelp CSV 原始标签：1=负面，2=正面；程序转换为 0/1。
    """
    if not archive_path.exists():
        raise FileNotFoundError(f"未找到数据集压缩包：{archive_path}")

    rng = random.Random(seed)
    reservoir: list[tuple[int, str]] = []
    member_name = "yelp_review_polarity_csv/train.csv"

    with tarfile.open(archive_path, "r:*") as tar:
        member = tar.getmember(member_name)
        raw_file = tar.extractfile(member)
        if raw_file is None:
            raise FileNotFoundError(f"压缩包中未找到 {member_name}")

        # Yelp 数据为 UTF-8 CSV，csv 模块可正确处理评论中的逗号和引号。
        import io

        text_file = io.TextIOWrapper(raw_file, encoding="utf-8", newline="")
        reader = csv.reader(text_file)
        for index, row in enumerate(reader):
            if len(row) < 2:
                continue
            label = int(row[0]) - 1
            comment = row[1]
            item = (label, comment)
            if len(reservoir) < sample_size:
                reservoir.append(item)
            else:
                replace_at = rng.randint(0, index)
                if replace_at < sample_size:
                    reservoir[replace_at] = item

    rng.shuffle(reservoir)
    return pd.DataFrame(reservoir, columns=["label", "text"])


class SentimentNetwork(nn.Module):
    """TF-IDF 输入 -> 全连接隐藏层 -> 二分类概率。"""

    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """计算二分类 Accuracy、Precision、Recall 和 F1。"""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
    }


@torch.no_grad()
def evaluate_network(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """计算数据集平均损失，并返回真实标签和预测概率。"""
    model.eval()
    loss_sum = 0.0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        probs = model(features)
        loss = criterion(probs, labels)
        loss_sum += loss.item() * labels.size(0)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        loss_sum / len(loader.dataset),
        np.concatenate(all_labels),
        np.concatenate(all_probs),
    )


def train_network(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> list[dict[str, float]]:
    """完成前向传播、损失计算、反向传播和参数更新。"""
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history: list[dict[str, float]] = []

    print("\n开始训练神经网络：")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            probs = model(features)
            loss = criterion(probs, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss, val_labels, val_probs = evaluate_network(
            model, val_loader, criterion, device
        )
        val_pred = (val_probs >= 0.5).astype(np.int64)
        val_accuracy = accuracy_score(val_labels, val_pred)
        row = {
            "Epoch": epoch,
            "Training Loss": train_loss,
            "Validation Loss": val_loss,
            "Validation Accuracy": val_accuracy,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Training Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

    return history


def save_training_curves(history_df: pd.DataFrame) -> None:
    """绘制并保存 Loss 和验证集 Accuracy 曲线。"""
    epochs = history_df["Epoch"]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_df["Training Loss"], marker="o", label="Training Loss")
    plt.plot(epochs, history_df["Validation Loss"], marker="s", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.xticks(epochs)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        epochs,
        history_df["Validation Accuracy"],
        color="tab:green",
        marker="o",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.xticks(epochs)
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "val_accuracy_curve.png", dpi=180)
    plt.close()


def main() -> None:
    set_random_seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 70)
    print("基于 PyTorch 神经网络的 Yelp 评论情感分类")
    print("=" * 70)

    # 任务1：读取数据并随机抽样
    print(f"\n正在从压缩包随机抽取 {SAMPLE_SIZE} 条评论……")
    data = reservoir_sample_from_tar(ARCHIVE_PATH, SAMPLE_SIZE, RANDOM_SEED)
    label_counts = data["label"].value_counts().sort_index()
    print(f"负面评论（0）：{label_counts.get(0, 0)} 条")
    print(f"正面评论（1）：{label_counts.get(1, 0)} 条")
    print("\n前 5 条原始评论及标签：")
    first_five_records = []
    for index, row in data.head(5).iterrows():
        text_preview = row["text"].replace("\n", " ")[:220]
        first_five_records.append(
            {"label": int(row["label"]), "text": row["text"]}
        )
        print(f"{index + 1}. 标签={row['label']} | {text_preview}")

    # 任务2：文本清洗
    data["clean_text"] = data["text"].map(clean_text)
    empty_count = int((data["clean_text"].str.len() == 0).sum())
    if empty_count:
        data = data[data["clean_text"].str.len() > 0].reset_index(drop=True)
        print(f"清洗后删除空文本 {empty_count} 条。")

    # 任务3：70% 训练、15% 验证、15% 测试，全部分层抽样
    x_train, x_temp, y_train, y_temp = train_test_split(
        data["clean_text"],
        data["label"],
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=data["label"],
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=y_temp,
    )
    split_info = {
        "train": {
            "total": len(x_train),
            "negative": int((y_train == 0).sum()),
            "positive": int((y_train == 1).sum()),
        },
        "validation": {
            "total": len(x_val),
            "negative": int((y_val == 0).sum()),
            "positive": int((y_val == 1).sum()),
        },
        "test": {
            "total": len(x_test),
            "negative": int((y_test == 0).sum()),
            "positive": int((y_test == 1).sum()),
        },
    }
    print("\n数据集划分：")
    for name, info in split_info.items():
        print(
            f"{name:10s}: {info['total']:4d} 条 "
            f"(负面 {info['negative']:4d}, 正面 {info['positive']:4d})"
        )

    # 任务4：TF-IDF 只在训练集上 fit，防止数据泄漏
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_val_tfidf = vectorizer.transform(x_val)
    x_test_tfidf = vectorizer.transform(x_test)
    feature_dim = x_train_tfidf.shape[1]
    print(f"\nTF-IDF 特征维度：{feature_dim}")

    # 任务5：转换为 PyTorch Tensor
    x_train_tensor = torch.tensor(x_train_tfidf.toarray(), dtype=torch.float32)
    x_val_tensor = torch.tensor(x_val_tfidf.toarray(), dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test_tfidf.toarray(), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val.to_numpy(), dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.to_numpy(), dtype=torch.float32)

    train_generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        TensorDataset(x_train_tensor, y_train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(
        TensorDataset(x_val_tensor, y_val_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(x_test_tensor, y_test_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # 任务6-8：构建并训练神经网络
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentimentNetwork(feature_dim).to(device)
    print(f"训练设备：{device}")
    print("\n神经网络结构：")
    print(model)
    history = train_network(model, train_loader, val_loader, device)
    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False, encoding="utf-8-sig")

    # 任务9：绘制训练曲线
    save_training_curves(history_df)

    # 任务10：测试集评价
    criterion = nn.BCELoss()
    test_loss, test_labels, test_probs = evaluate_network(
        model, test_loader, criterion, device
    )
    test_pred = (test_probs >= 0.5).astype(np.int64)
    neural_metrics = binary_metrics(test_labels.astype(np.int64), test_pred)
    neural_metrics["Test Loss"] = float(test_loss)
    print("\n神经网络测试集结果：")
    for metric in ["Accuracy", "Precision", "Recall", "F1", "Test Loss"]:
        print(f"{metric:10s}: {neural_metrics[metric]:.4f}")

    # 任务11：预测 4 条自定义评论
    custom_comments = [
        "The food was delicious and the staff were friendly. I will definitely come back!",
        "Terrible service, cold food, and a complete waste of money.",
        "The restaurant was clean, but the meal was only average and rather expensive.",
        "Absolutely amazing experience! Everything was fresh, quick, and perfect.",
    ]
    custom_clean = [clean_text(text) for text in custom_comments]
    custom_tfidf = vectorizer.transform(custom_clean)
    custom_tensor = torch.tensor(custom_tfidf.toarray(), dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        custom_probs = model(custom_tensor).cpu().numpy()
    custom_pred = (custom_probs >= 0.5).astype(np.int64)
    custom_df = pd.DataFrame(
        {
            "Comment": custom_comments,
            "Positive Probability": custom_probs,
            "Predicted Label": custom_pred,
            "Predicted Sentiment": np.where(custom_pred == 1, "Positive", "Negative"),
        }
    )
    custom_df.to_csv(
        OUTPUT_DIR / "custom_predictions.csv", index=False, encoding="utf-8-sig"
    )
    print("\n4 条自定义评论预测：")
    for i, row in custom_df.iterrows():
        print(
            f"{i + 1}. 正面概率={row['Positive Probability']:.4f} | "
            f"预测={row['Predicted Sentiment']} | {row['Comment']}"
        )

    # 任务12：与传统机器学习模型在同一数据/特征上公平对比
    traditional_models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Logistic Regression": LogisticRegression(
            max_iter=1_000, random_state=RANDOM_SEED
        ),
        "Linear SVM": LinearSVC(random_state=RANDOM_SEED),
    }
    comparison_rows = [{"Model": "PyTorch Neural Network", **neural_metrics}]
    print("\n训练传统机器学习模型并对比：")
    for model_name, traditional_model in traditional_models.items():
        traditional_model.fit(x_train_tfidf, y_train)
        prediction = traditional_model.predict(x_test_tfidf)
        metrics = binary_metrics(y_test.to_numpy(), prediction)
        comparison_rows.append({"Model": model_name, **metrics, "Test Loss": np.nan})
        print(
            f"{model_name:26s} | Accuracy={metrics['Accuracy']:.4f} | "
            f"Precision={metrics['Precision']:.4f} | Recall={metrics['Recall']:.4f} | "
            f"F1={metrics['F1']:.4f}"
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig"
    )

    # 保存模型参数，便于后续复现预测。
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": feature_dim,
            "hidden_size": HIDDEN_SIZE,
        },
        OUTPUT_DIR / "sentiment_network.pt",
    )

    results = {
        "random_seed": RANDOM_SEED,
        "sample_size": len(data),
        "sample_label_counts": {
            "negative": int((data["label"] == 0).sum()),
            "positive": int((data["label"] == 1).sum()),
        },
        "first_five_records": first_five_records,
        "split": split_info,
        "tfidf_feature_dimension": feature_dim,
        "network": {
            "input": feature_dim,
            "hidden": HIDDEN_SIZE,
            "output": 1,
            "activation": "ReLU + Sigmoid",
            "dropout": 0.30,
            "loss": "BCELoss",
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "device": str(device),
        },
        "training_history": history,
        "neural_network_test_metrics": neural_metrics,
        "custom_predictions": custom_df.to_dict(orient="records"),
        "model_comparison": comparison_df.where(pd.notnull(comparison_df), None).to_dict(
            orient="records"
        ),
    }
    with open(OUTPUT_DIR / "experiment_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    # 汇总文本方便直接粘贴到实验报告。
    with open(OUTPUT_DIR / "experiment_output.txt", "w", encoding="utf-8") as file:
        file.write("【样本类别分布】\n")
        file.write(f"负面：{int((data['label'] == 0).sum())}\n")
        file.write(f"正面：{int((data['label'] == 1).sum())}\n\n")
        file.write("【数据集划分】\n")
        file.write(pd.DataFrame(split_info).T.to_string())
        file.write(f"\n\n【TF-IDF 特征维度】\n{feature_dim}\n\n")
        file.write("【神经网络结构】\n")
        file.write(str(model) + "\n\n")
        file.write("【每个 Epoch 的训练记录】\n")
        file.write(history_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        file.write("\n\n【测试集指标】\n")
        file.write(pd.Series(neural_metrics).to_string(float_format=lambda x: f"{x:.4f}"))
        file.write("\n\n【4 条自定义评论预测】\n")
        file.write(custom_df.to_string(index=False))
        file.write("\n\n【模型性能对比】\n")
        file.write(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        file.write("\n")

    print(f"\n实验完成，所有结果已保存到：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
