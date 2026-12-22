# 运行说明

本目录已包含程序、5000 条抽样数据和一次完整运行的实验结果。

## 环境

- Python 3.10 或更高版本
- pandas
- scikit-learn

安装依赖：

```bash
pip install -r requirements.txt
```

## 直接复现实验

在本目录打开终端并运行：

```bash
python test3.py
```

程序默认读取 `data/yelp_5000.csv`，并把表格与报告写入 `results` 目录。

若已按课程链接下载并解压完整数据集，可直接指定官方无表头文件：

```bash
python test3.py --data path/to/yelp_review_polarity_csv/train.csv
```

程序会从完整训练集分层抽取 5000 条，再按 80%/20% 分层划分训练集和测试集。随机种子固定为 42。TF-IDF 仅在训练集上拟合，避免测试集信息泄漏。

