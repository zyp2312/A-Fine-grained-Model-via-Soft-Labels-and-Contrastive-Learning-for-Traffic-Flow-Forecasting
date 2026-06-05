# KDSelector 使用说明

基于知识增强和数据高效的选择器学习框架，用于时间序列异常检测模型选择。

---

## 目录结构

```
KDSelector/
│
├── train.py                          # 训练脚本
├── evaluate.py                       # 评估脚本  
├── text_process.py                   # BERT文本特征提取
├── requirements.txt                  # Python依赖
│
├── data_segmenter.py                 # [数据准备] 原始数据→小时段
├── feature_extractor.py              # [特征提取] 基础特征提取器
├── feature_extractor_pca_v4.py       # [特征提取] PCA特征提取(536维)
├── create_training_data_pca.py       # [数据制作] 特征+分数→训练数据
│
├── models/                           # 模型代码
│   ├── model/resnet.py               # 主模型 ResNetBaseline
│   ├── model/convnet.py              # 备用模型
│   ├── model/inception_time.py       # 备用模型
│   ├── model/resnet_legacy.py        # 备用模型
│   ├── model/sit.py                  # 备用模型
│   ├── blocks/                       # 网络组件(ResNet块/Conv块/MLP)
│   ├── layers/                       # 网络层(Attention/Conv1d)
│   ├── embedding/                    # Patch Embedding
│   ├── configuration/resnet_536.json # 模型配置文件
│   └── blocks/bert-base-uncased/     # BERT预训练模型(420MB)
│
├── utils/                            # 工具代码
│   ├── config.py                     # 模型注册、路径配置
│   ├── timeseries_dataset.py         # 数据加载器
│   ├── train_deep_model_utils.py     # 训练循环(含对比学习/多样性损失)
│   └── evaluator.py                  # 评估工具
│
├── InfoBatch/                        # 数据效率剪枝
│   └── infobatch/infobatch.py        # InfoBatch实现
│
├── data/                             # 数据目录
│   ├── pems_512_pca_v2/              # [核心] 时序分割训练数据
│   │   ├── PEMS03/
│   │   │   ├── PEMS03_train.out.csv  # 训练集(15599样本)
│   │   │   ├── PEMS03_val.out.csv    # 验证集(5200样本)
│   │   │   └── PEMS03_test.out.csv   # 测试集(5200样本)
│   │   ├── PEMS04/  (9600/3200/3200)
│   │   ├── PEMS07/  (16800/5600/5600)
│   │   └── PEMS08/  (9600/3200/3200)
│   │
│   ├── pems/                         # 辅助数据
│   │   ├── {PEMS03..PEMS08}/         # 原始CSV + 特征 + 性能分数
│   │   │   ├── {dataset}.csv         # 原始数据文件
│   │   │   ├── features_512/         # 中间PCA特征文件
│   │   │   └── {dataset}_score_8model/ # 8模型MAE性能分数
│   │   └── feature_pca_models/       # PCA模型(.pkl)
│   │
│   └── MSAD_Text/                    # 天气文本描述(对比学习用)
│       └── description/TSB_128/
│           ├── pems03/..._with_filenames.txt
│           ├── pems04/..._with_filenames.txt
│           ├── pems07/..._with_filenames.txt
│           └── pems08/..._with_filenames.txt
│
└── results/                          # 输出目录(训练时自动创建)
    └── weights/                      # 模型权重
        └── model_30052026_133327_epoch_27  # 最佳模型(12MB)
```

---

## 数据说明

### 数据格式

`pems_512_pca_v2/{dataset}/{dataset}_{split}.out.csv`:

| 列 | 内容 |
|----|------|
| `file_name` | 样本文件名 |
| `label` | 硬标签(0-7, 最优模型索引) |
| `performance_score` | 性能分数 |
| `soft_label_0..7` | 软标签(8维概率分布) |
| `feature_0..535` | 536维特征(512 PCA + 24 统计) |

### 8个候选模型

| 索引 | 模型名 | 说明 |
|------|--------|------|
| 0 | AGCRN | 自适应图卷积循环网络 |
| 1 | D2STGNN | 动态时空图神经网络 |
| 2 | DCRNN | 扩散卷积循环神经网络 |
| 3 | GraphWaveNet | 图波网络 |
| 4 | GWNetRAFTFusion | GWNet+RAFT融合 |
| 5 | STMetaRAFTFusion | STMeta+RAFT融合 |
| 6 | STMetaRAFTFuRelV3 | 可靠性增强版 |
| 7 | STMetaRAFTFuResV2 | 残差增强版 |

### 数据划分

```
时间顺序分割 (无泄露):
train: 前60%时间段 → val: 中间20%时间段 → test: 后20%时间段

总样本: 训练51,597 / 验证17,200 / 测试17,200 = 85,997
```

---

## 全流程操作

### 流程图

```
原始数据(PEMS.csv)
    │
    ▼ [data_segmenter.py]
小时段CSV (segments_new/)
    │
    ▼ [feature_extractor_pca_v4.py]
PCA特征 (features_512/) + PCA模型 (feature_pca_models/)
    │
    ▼ [create_training_data_pca.py]
训练数据 (pems_512_pca_v2/)  ← 当前已在此步
    │
    ├────► [train.py] ────► 模型权重 (results/weights/)
    │
    └────► [evaluate.py] ◄── 模型权重
              │
              ▼
         评估报告 (MAE/分布/Top-k)
```

### Step 1: 数据分段

```bash
# 将原始PEMS数据分割为每小时段
# 输入: data/pems/{dataset}/{dataset}.csv
# 输出: data/pems/{dataset}/segments_new/
python data_segmenter.py
```

### Step 2: PCA特征提取

```bash
# 从小时段提取536维特征(512 PCA + 24 统计)
# 输入: data/pems/{dataset}/segments_new/
# 输出: data/pems/{dataset}/features_512/
#       data/pems/feature_pca_models/
python feature_extractor_pca_v4.py
```

### Step 3: 制作训练数据

```bash
# 将特征与性能分数结合，生成训练/验证/测试数据
# 输入: features_512/ + {dataset}_score_8model/
# 输出: pems_512_pca_v2/ (当前已存在)
python create_training_data_pca.py
```

### Step 4: 训练模型

```bash
# 基础训练 (推荐参数)
python train.py \
    --epochs 50 \
    --lr 1e-4 \
    --lambda_div 0.1 \
    --tau_rank 0.5 \
    --alpha 0.3 \
    --lambda_CL 0.3 \
    --temperature 0.22

# 快速测试 (10轮)
python train.py --epochs 10

# 完整参数说明:
#   --epochs        训练轮数 (默认50)
#   --lr            学习率 (默认1e-4)
#   --batch         批次大小 (默认128)
#   --lambda_div    多样性损失权重 (默认0.1, 防止塌陷)
#   --tau_rank      Rank软标签温度 (默认0.5, 越小越锐利)
#   --alpha         软标签权重 (默认0.3, 0=只用硬标签)
#   --lambda_CL     对比学习权重 (默认0.3)
#   --temperature   软标签温度缩放 (默认0.22)
#   --prune         InfoBatch剪枝比例 (默认0.8)
#   --seed          随机种子 (默认42)
```

**训练输出**:
- 模型权重: `results/weights/KDSelector/model_{timestamp}_epoch_N`
- 每个epoch保存一次
- 自动选择验证集准确率最高的模型

### Step 5: 评估模型

```bash
# 评估指定权重
python evaluate.py --weight results/weights/model_30052026_133327_epoch_27

# 评估其他epoch
python evaluate.py --weight results/weights/KDSelector/model_{timestamp}_epoch_XX
```

**评估输出**:
- 各数据集 MAE vs Oracle 差距
- 各数据集 MAE vs 单一最优模型差距
- Top-1/Top-2/Top-3 命中率
- 8个模型的选择分布
- 最佳单一模型在各样本上的排名分布

---

## 核心改进说明

本项目在原KDSelector基础上进行了以下修复（详见 `KDSelector_修改日志.md`）:

| 修复 | 问题 | 解决方案 |
|------|------|---------|
| P0 | 模型塌陷到只选1-2个模型 | 多样性损失(lambda_div) |
| P1 | Conv1d stride=20过度压缩 | stride改为2 |
| P2 | 温度缩放放大均匀分布噪声 | 熵保护机制 |
| P3 | CL梯度污染分类特征 | SimCLR投影头 |
| P4 | Final层bias导致默认类偏置 | bias=False |
| P5 | 统计特征未归一化(量级差12个数量级) | BatchNorm1d逐特征归一化 |
| P6 | Soft labels接近均匀无区分度 | Rank-based软标签(tau_rank) |
| P10c | 数据集嵌入未激活 | Embedding(4,32)激活 |

---

## 当前最佳结果

**模型**: epoch 27 | **数据**: pems_512_pca_v2 (时序分割, 无泄露)

| 数据集 | Selector | BestSingle | Oracle | vsSingle | vsOracle | Top-3 |
|--------|----------|------------|--------|----------|----------|-------|
| PEMS03 | 12.859 | D2STGNN 13.173 | 12.505 | -2.38% | +2.83% | 78.3% |
| PEMS04 | 16.192 | AGCRN 17.380 | 15.842 | -6.84% | +2.21% | 87.2% |
| PEMS07 | 18.328 | D2STGNN 18.794 | 17.995 | -2.48% | +1.85% | 95.0% |
| PEMS08 | 13.485 | D2STGNN 13.603 | 13.134 | -0.87% | +2.67% | 72.1% |

- **4/4 数据集全部超越单一最优模型**
- 平均优于单一模型 3.14%
- 与Oracle(完美选择)平均差距 2.39%
- Top-3命中率 72-95%

---

## 依赖环境

```
Python >= 3.8
torch >= 1.10
transformers >= 4.0
numpy, pandas, scipy, scikit-learn
faiss-cpu (LSH哈希)
tqdm
```

安装:
```bash
pip install -r requirements.txt
```
