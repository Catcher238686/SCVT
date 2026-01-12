# S-CVT Attention Fusion 代码库

一个专业的深度学习框架，用于无人机-卫星多视角图像融合与建筑物实例分割。

## 1. 项目概述

**S-CVT Attention Fusion** 是一个基于原始 CVT（Cross-View Transformers）改进的逐层注意力融合模型，专门设计用于无人机(Drone)和卫星(Satellite)图像的联合处理与分析。该项目实现了一个生产级的计算机视觉应用，支持多种先进特性。

### 项目统计

| 指标 | 数值 |
|------|------|
| 代码行数 | 2,794 行 Python |
| 源文件数 | 14 个 |
| 核心模块 | 5 个 |
| 当前分支 | restructure |
| 项目阶段 | 测试和完善阶段 |

### 主要特点

- **稀疏多视角注意力**：自定义CUDA优化实现，只保留Top-K注意力权重，显著降低计算复杂度
- **多模态融合**：逐层卫星图像和无人机图像的特征融合
- **实例分割**：集成Mask2Former架构进行高精度建筑物实例分割
- **内存优化**：梯度累积、混合精度训练、稀疏计算支持
- **分布式训练**：完整支持DDP和FSDP分布式训练
- **灵活配置**：基于YAML的集中式参数管理
- **模块化设计**：清晰的职责分离，易于维护和扩展

## 2. 项目架构

### 2.1 系统流程图

```
输入数据 (多视角无人机图像 + 卫星图像)
    ↓
[数据处理模块] - 图像加载、预处理、数据增强
    ↓
[无人机编码器] - 多视角特征提取 → BEV特征生成
    ↓
[跨视角注意力] - 几何约束 + 稀疏注意力机制
    ↓
[卫星编码器] - 卫星图像特征提取
    ↓
[融合模块] - BEV与卫星特征融合
    ↓
[Mask2Former分割头] - 50个查询，实例级别预测
    ↓
输出：建筑物实例分割掩码和分类结果
```

### 2.2 目录结构

```
SCVT/
├── README.md                          # 项目文档
├── train.log                          # 训练日志
├── configs/                           # 配置文件目录
│   └── default.yaml                   # 默认训练配置
├── scripts/                           # 脚本目录
│   ├── train_scvt_attention_fusion.py # 训练入口脚本 (84行)
│   └── infer_scvt_attention_fusion.py # 推理脚本 (80+行)
├── src/                               # 核心源代码 (2794行)
│   ├── data/                          # 数据处理模块
│   │   ├── scvt_attention_fusion_dataset.py # 数据集实现
│   │   └── dataloader_utils.py               # 数据加载工具
│   ├── models/                        # 模型模块 (6个文件)
│   │   ├── scvt_attention_fusion_sparse.py  # 核心模型
│   │   ├── cross_view_attention.py          # 跨视角注意力
│   │   ├── sparse_attention.py              # 稀疏注意力CUDA实现
│   │   ├── bev_embedding.py                 # BEV嵌入模块
│   │   ├── fusion_modules.py                # 融合模块
│   │   └── model_factory.py                 # 模型工厂类
│   ├── losses/                        # 损失函数模块
│   │   └── mask2former_loss.py        # Mask2Former损失
│   ├── trainers/                      # 训练器模块
│   │   └── scvt_trainer.py            # 核心训练器 (400+行)
│   └── utils/                         # 工具模块
│       ├── config.py                  # YAML配置管理
│       └── distributed.py             # 分布式训练工具
├── logs/                              # 训练日志目录
├── test_infer_results/                # 推理结果存储
└── .git/                              # 版本控制
```

## 3. 技术栈

| 类别 | 技术 | 版本 |
|------|------|------|
| **深度学习框架** | PyTorch | ≥1.12.0 |
| **计算机视觉** | torchvision | ≥0.13.0 |
| **图像处理** | OpenCV, PIL | 最新 |
| **数据增强** | albumentations | ≥1.1.0 |
| **配置管理** | PyYAML | ≥6.0 |
| **张量操作** | einops | 最新 |
| **评价指标** | torchmetrics | 最新 |
| **进度显示** | tqdm | 最新 |
| **数值计算** | numpy | ≥1.21.0 |

## 4. 核心模块说明

### 4.1 配置管理 (`src/utils/config.py`)

**功能**：负责加载和解析YAML配置文件，提供统一的配置访问接口。

**主要组件**：
- `Config` 类：配置数据容器，支持字典式访问
- `load_config(config_file)`：从YAML文件加载配置
- `save_config(config, output_path)`：将配置保存到YAML文件

**使用示例**：
```python
from src.utils.config import load_config

# 加载配置文件
config = load_config('default.yaml')

# 访问配置项
batch_size = config['training']['batch_size']
num_epochs = config['training']['num_epochs']
```

### 4.2 数据处理 (`src/data/scvt_attention_fusion_dataset.py`)

**功能**：实现数据集加载、预处理和数据增强，支持无人机和卫星图像的联合加载。

**主要组件**：
- `SCVTAttentionFusionDataset` 类：数据集核心实现
- `custom_collate_fn`：自定义数据收集函数，处理不同大小的掩码和标注
- `create_dataloaders`：创建训练和验证数据加载器

**核心功能**：
- 多视角无人机图像加载（可配置采样数量）
- 卫星图像加载和对齐
- 相机内外参处理
- 建筑物掩码和实例分割标签生成
- 数据增强：随机翻转、颜色抖动、高斯模糊等
- 场景自动划分为训练/验证集（8:2比例）
- ImageNet标准化支持

### 4.3 模型设计 (`src/models/`)

**功能**：包含模型定义和创建工厂，支持灵活的模型配置。

#### 4.3.1 核心模型 (`scvt_attention_fusion_sparse.py`)

**主要架构组件**：

1. **SCVTAttentionFusion** - 整体模型框架
   - 无人机编码器：多视角图像 → BEV特征
   - 卫星编码器：卫星图像 → 空间特征
   - 融合模块：特征维度对齐和融合
   - Mask2Former分割头：50个查询，9层Transformer解码器

2. **CrossViewAttention** - 跨视角注意力模块
   - 几何约束与注意力机制结合
   - 可配置的4个注意力头
   - 稀疏注意力选项支持
   - Skip连接设计

3. **SparseAttentionFunction** - 自定义CUDA优化稀疏注意力
   - 双重分块策略（Query块 × Key块）
   - 只保存Top-K注意力权重
   - 内存高效的反向传播
   - 可配置的稀疏比例（默认0.05）

4. **BEVEmbedding** - 学习的BEV先验
   - 可学习的BEV特征图初始化
   - 高斯核编码
   - 齐次坐标变换

5. **SatelliteFusion** - 特征融合模块
   - 卫星和BEV特征维度对齐
   - 拼接+卷积融合策略
   - 分辨率自适应插值

6. **Mask2FormerHead** - 实例分割头
   - 50个可学习的查询（queries）
   - 9层Transformer解码器
   - 多尺度特征融合
   - 支持可配置输出分辨率

#### 4.3.2 模型工厂 (`model_factory.py`)

**主要功能**：
- `create_scvt_model()`：创建完整的S-CVT模型
- `create_resnet_backbone()`：创建ResNet50无人机编码器
- `create_satellite_encoder()`：创建卫星图像编码器

### 4.4 损失函数 (`src/losses/mask2former_loss.py`)

**功能**：实现Mask2Former的损失函数，支持实例感知的损失计算。

**主要损失函数**：
- `compute_instance_aware_loss()`：实例感知的掩码损失
- `compute_dice_loss()`：Dice系数损失（处理类别不均衡）
- `compute_ce_loss()`：交叉熵损失
- `compute_combined_loss()`：组合损失（默认Dice:CE=50:50）
- `compute_mask_loss()`：针对多查询的掩码损失

**设计特点**：
- 实例级别的损失计算
- 贪心匹配算法将预测掩码分配到真实实例
- 未匹配查询的背景损失计算

### 4.5 训练器 (`src/trainers/scvt_trainer.py`)

**功能**：整合数据加载、模型训练、验证和检查点管理，实现完整的训练流程。

**核心类**：`SCVTTrainer` （约400行代码）

**主要功能**：
1. **数据处理**：初始化训练/验证数据加载器
2. **模型配置**：创建模型并配置参数
3. **优化器设置**：Adam优化器、学习率调度器配置
4. **混合精度**：支持自动混合精度(AMP)训练
5. **分布式支持**：DDP和FSDP分布式训练
6. **梯度累积**：可配置梯度累积步数（默认8步）
7. **检查点管理**：自动保存最优模型和最新模型
8. **日志记录**：详细的训练日志和指标跟踪

**训练工作流**：
```
初始化配置 → 创建数据加载器 → 创建模型 → 设置优化器
  → 学习率预热 → 训练循环 → 验证 → 检查点保存 → 学习率调度
```

### 4.6 分布式训练工具 (`src/utils/distributed.py`)

**功能**：提供分布式训练的初始化和辅助功能。

**主要接口**：
- `init_distributed_mode()`：初始化分布式环境
- `is_main_process()`：判断当前进程是否为主进程
- `get_rank()`：获取当前进程的rank编号
- `get_world_size()`：获取分布式总进程数
- `cleanup_distributed()`：清理分布式资源

## 5. 配置说明

## 5. 配置说明

### 5.1 配置文件结构

配置文件采用YAML格式，主要分为以下几个部分：

```yaml
# 数据配置
data:
  drone_data_root: "/data/wangcheng/dataset/university-test/D"
  satellite_data_root: "/data/wangcheng/dataset/university-test/S"
  drone_image_size: [384, 384]
  satellite_image_size: [384, 384]
  num_sample_images: 10          # 每场景采样的无人机图像数
  num_workers: 2                 # 数据加载线程数

# 模型配置
model:
  num_classes: 2                 # 分类数（建筑/非建筑）
  model_dim: 128                 # 特征维度
  bev:
    bev_height: 80               # BEV空间高度
    bev_width: 80                # BEV空间宽度
    h_meters: 100.0              # 实际覆盖高度
    w_meters: 100.0              # 实际覆盖宽度
  cross_view:
    heads: 4                      # 注意力头数
    dim_head: 32                  # 每个头的维度
  fusion:
    sat_dim: 2048                 # 卫星编码器输出维度
    fusion_dim: 256               # 融合后维度
  sparse:
    use_sparse: true
    sparse_ratio: 0.05            # 只保留5%的注意力权重

# 训练配置
training:
  batch_size: 1
  num_epochs: 50
  learning_rate: 0.001
  weight_decay: 0.0001
  warmup_epochs: 5               # 学习率预热
  gradient_accumulation_steps: 8 # 梯度累积步数
  gradient_clip_norm: 1.0        # 梯度裁剪
  use_ddp: true                  # DDP分布式训练
  use_mixed_precision: false     # 混合精度（可选）

# 路径配置
paths:
  checkpoint_dir: "/data/wangcheng/cvt-checkpoints/scvt_attention_fusion"
  log_dir: "logs/scvt_attention_fusion"
```

### 5.2 配置项详解

#### 数据配置 (`data`)

| 配置项 | 说明 | 默认值 | 类型 |
|-------|------|--------|------|
| `drone_data_root` | 无人机数据根目录 | `/data/wangcheng/dataset/university-test/D` | str |
| `satellite_data_root` | 卫星数据根目录 | `/data/wangcheng/dataset/university-test/S` | str |
| `drone_image_size` | 无人机图像尺寸 | `[384, 384]` | list |
| `satellite_image_size` | 卫星图像尺寸 | `[384, 384]` | list |
| `num_sample_images` | 每个场景采样的无人机图像数量 | `10` | int |
| `num_workers` | 数据加载工作线程数 | `2` | int |

#### 模型配置 (`model`)

| 配置项 | 说明 | 默认值 | 影响 |
|-------|------|--------|------|
| `num_classes` | 分割类别数 | `2` | 输出通道数 |
| `model_dim` | 模型基础特征维度 | `128` | 内存占用、计算量 |
| `bev.bev_height` | BEV特征图高度 | `80` | 空间分辨率 |
| `bev.bev_width` | BEV特征图宽度 | `80` | 空间分辨率 |
| `cross_view.heads` | 注意力头数 | `4` | 计算复杂度 |
| `cross_view.dim_head` | 每个头的维度 | `32` | 表示能力 |
| `fusion.sat_dim` | 卫星特征维度 | `2048` | 特征提取能力 |
| `sparse.sparse_ratio` | 稀疏比例 | `0.05` | 内存/精度权衡 |

#### 训练配置 (`training`)

| 配置项 | 说明 | 默认值 | 调优建议 |
|-------|------|--------|----------|
| `batch_size` | 批大小 | `1` | 根据显存调整，通常8-32 |
| `num_epochs` | 训练轮数 | `50` | 数据集大小决定 |
| `learning_rate` | 学习率 | `0.001` | 监控损失曲线调整 |
| `weight_decay` | L2正则化 | `0.0001` | 防止过拟合 |
| `warmup_epochs` | 预热轮数 | `5` | 通常为总轮数的10% |
| `gradient_accumulation_steps` | 梯度累积 | `8` | 模拟更大批量 |
| `sparse_ratio` | 稀疏比例 | `0.05` | 降低显存占用 |
| `use_mixed_precision` | 混合精度 | `false` | 加速训练，降低显存 |

### 5.3 性能优化配置

**针对显存不足**：
```yaml
training:
  batch_size: 1                    # 减小批大小
  gradient_accumulation_steps: 16  # 增加梯度累积
  use_mixed_precision: true        # 启用混合精度
model:
  model_dim: 64                    # 减小特征维度
  sparse:
    sparse_ratio: 0.1              # 增加稀疏比例
```

**针对精度不足**：
```yaml
training:
  batch_size: 4                    # 增加批大小
  gradient_accumulation_steps: 4   # 减少梯度累积
  learning_rate: 0.0005            # 降低学习率
  warmup_epochs: 10                # 增加预热阶段
model:
  model_dim: 256                   # 增加特征维度
  sparse:
    sparse_ratio: 0.01             # 减少稀疏比例
```

## 6. 训练流程

### 5.1 基本训练命令

要启动训练，只需运行以下命令：

```bash
python scripts/train_scvt_attention_fusion.py
```

### 5.2 分布式训练

要使用分布式训练，使用 `torchrun` 命令：

```bash
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py
```

### 5.3 调整稀疏注意力参数

要调整稀疏注意力参数，可以使用命令行参数：

```bash
python scripts/train_scvt_attention_fusion.py --sparse-ratio 0.1
```

或者禁用稀疏注意力：

```bash
python scripts/train_scvt_attention_fusion.py --no-sparse
```

### 5.4 从检查点恢复训练

要从检查点恢复训练，使用 `--resume` 参数：

```bash
python scripts/train_scvt_attention_fusion.py --resume checkpoints/scvt_attention_fusion/best_model.pth
```

## 6. 训练和推理详解

### 6.1 训练入口脚本 (`scripts/train_scvt_attention_fusion.py`)

**文件大小**：84行代码

**功能**：
- 命令行参数解析
- 分布式训练初始化
- 配置加载与命令行覆盖
- 输出目录创建
- 训练器启动

**支持的命令行参数**：

```bash
python scripts/train_scvt_attention_fusion.py \
  --config default.yaml           # 配置文件名（相对于configs目录）
  --resume checkpoint.pth          # 从检查点恢复
  --use-sparse                    # 启用稀疏注意力（默认）
  --no-sparse                     # 禁用稀疏注意力
  --sparse-ratio 0.1              # 设置稀疏比例
  --dist-url 'tcp://127.0.0.1:29500'  # 分布式初始化URL
```

**典型用法**：

```bash
# 基本训练
python scripts/train_scvt_attention_fusion.py

# 分布式训练（4个GPU）
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py

# 自定义稀疏比例
python scripts/train_scvt_attention_fusion.py --sparse-ratio 0.1

# 从检查点恢复
python scripts/train_scvt_attention_fusion.py --resume logs/scvt_attention_fusion/best_model.pth
```

### 6.2 推理脚本 (`scripts/infer_scvt_attention_fusion.py`)

**文件大小**：80+行代码

**核心功能**：
1. **模型加载**：支持加载分布式训练的模型
2. **数据加载**：创建测试数据加载器
3. **推理执行**：逐批次前向传播
4. **评价指标**：计算mIoU、AP等指标
5. **结果保存**：可视化并保存推理结果

**推理流程**：

```
加载检查点 → 创建模型 → 模型设置为评估模式
  → 加载测试数据 → 执行前向传播 → 计算评价指标
  → 生成可视化结果 → 保存到文件
```

**使用示例**：

```bash
# 基本推理
python scripts/infer_scvt_attention_fusion.py \
  --checkpoint logs/scvt_attention_fusion/best_model.pth

# 指定输出目录
python scripts/infer_scvt_attention_fusion.py \
  --checkpoint logs/scvt_attention_fusion/best_model.pth \
  --output-dir test_infer_results
```

**输出内容**：
- 实例分割掩码
- 分类置信度图
- 评价指标（mIoU、AP、F1-Score）
- 可视化结果图像

## 7. 代码重构与改进

### 7.1 重构演变

**重构前**：单一脚本模式，代码混乱，难以维护

**重构后**：模块化结构，代码清晰，易于扩展

### 7.2 重构带来的改进

| 改进方面 | 具体表现 |
|---------|---------|
| **模块化设计** | 5个独立模块，职责清晰 |
| **配置管理** | YAML集中式配置，易于版本控制 |
| **代码复用** | 各模块独立使用，便于测试 |
| **分布式支持** | 完整的DDP/FSDP支持 |
| **可维护性** | 代码行数：2794行，清晰的职责分离 |
| **扩展性** | 易于添加新的损失函数、模型、数据增强 |

## 8. 核心 API 说明

### 7.1 配置加载

```python
from src.utils.config import load_config

# 加载配置文件
config = load_config('default.yaml')
```

### 7.2 数据集创建

```python
from src.data.scvt_attention_fusion_dataset import SCVTAttentionFusionDataset

# 创建数据集
dataset = SCVTAttentionFusionDataset(
    drone_data_root=config['data']['drone_data_root'],
    satellite_data_root=config['data']['satellite_data_root'],
    num_sample_images=config['data']['num_sample_images'],
    drone_image_size=config['data']['drone_image_size'],
    satellite_image_size=config['data']['satellite_image_size'],
    augment=True,
    normalize=True
)
```

### 7.3 模型创建

```python
from src.models.model_factory import create_scvt_model

# 创建模型
model = create_scvt_model(
    config,
    use_sparse=config['training']['use_sparse'],
    sparse_ratio=config['training']['sparse_ratio']
)
```

### 7.4 训练器创建与训练

```python
from src.trainers.scvt_trainer import SCVTTrainer

# 创建训练器
trainer = SCVTTrainer(config)

# 开始训练
trainer.train()
```

## 8. 代码示例

### 8.1 基本训练示例

```python
# 导入必要的模块
from src.utils.config import load_config
from src.trainers.scvt_trainer import SCVTTrainer

# 加载配置
config = load_config('default.yaml')

# 创建训练器
trainer = SCVTTrainer(config)

# 开始训练
trainer.train()
```

### 8.2 分布式训练示例

```bash
# 使用4个GPU进行分布式训练
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py
```

### 8.3 调整稀疏注意力参数示例

```bash
# 使用0.1的稀疏比例进行训练
python scripts/train_scvt_attention_fusion.py --sparse-ratio 0.1

# 禁用稀疏注意力
python scripts/train_scvt_attention_fusion.py --no-sparse
```

### 8.4 从检查点恢复训练示例

```bash
# 从指定检查点恢复训练
python scripts/train_scvt_attention_fusion.py --resume checkpoints/scvt_attention_fusion/best_model.pth
```

## 9. 项目依赖

项目依赖已记录在 `requirements.txt` 文件中，可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

### 9.1 核心依赖

| 依赖 | 版本要求 | 用途 |
|------|----------|------|
| numpy | >=1.21.0 | 数值计算 |
| pandas | >=1.3.0 | 数据处理 |
| opencv-python | >=4.5.5.64 | 图像处理 |
| torch | >=1.12.0 | 深度学习框架 |
| torchvision | >=0.13.0 | 计算机视觉工具库 |
| pyyaml | >=6.0 | YAML配置文件解析 |
| albumentations | >=1.1.0 | 数据增强 |
| tqdm | >=4.64.0 | 进度条显示 |

## 10. 模型评估与推理

### 10.1 模型评估

模型评估功能已集成在训练器中，会在每个训练epoch结束后自动执行。评估指标包括：

- 实例分割mIoU（Mean Intersection over Union）
- 实例分割AP（Average Precision）
- 损失值（总损失、掩码损失、分类损失等）

评估结果会保存到日志文件和检查点中。

### 10.2 模型推理

目前模型推理功能需要通过修改训练脚本实现。未来将添加独立的推理脚本，支持：

- 单张图像推理
- 批量图像推理
- 推理结果可视化
- 结果保存到文件

## 11. 常见问题与解决方案

### 11.1 配置文件路径错误

**问题**：`FileNotFoundError: 配置文件不存在: /path/to/config.yaml`

**解决方案**：确保配置文件路径正确，默认配置文件应放在 `configs/` 目录下。

### 11.2 命令行参数不被识别

**问题**：`train_scvt_attention_fusion.py: error: unrecognized arguments: --epochs 50 --batch_size 1`

**解决方案**：重构后的脚本不再支持直接通过命令行设置所有参数，这些参数已迁移到YAML配置文件中。请编辑 `configs/default.yaml` 文件调整这些参数。

### 11.3 CUDA内存不足

**解决方案**：
1. 减小批大小（`batch_size`）
2. 增加梯度累积步数（`gradient_accumulation_steps`）
3. 启用混合精度训练（`use_mixed_precision: true`）
4. 减少每个场景采样的无人机图像数量（`num_sample_images`）
5. 增加稀疏比例（`sparse_ratio`）

### 11.4 分布式训练失败

**解决方案**：
1. 确保所有GPU都可用
2. 检查CUDA版本和PyTorch版本是否兼容
3. 尝试使用不同的分布式后端
4. 检查网络连接是否正常

### 11.5 模型加载失败

**问题**：`RuntimeError: Error(s) in loading state_dict for SCVTAttentionFusion:`

**解决方案**：
1. 确保检查点文件路径正确
2. 检查模型架构和检查点是否匹配
3. 尝试使用 `strict=False` 加载模型

## 12. 贡献指南

欢迎对本项目进行贡献！贡献方式包括：

1. **提交Bug报告**：在GitHub Issues中提交详细的Bug报告，包括复现步骤、预期结果和实际结果
2. **提出新功能建议**：在GitHub Issues中提出新功能建议，说明功能的用途和实现思路
3. **提交代码**：
   - Fork本项目
   - 创建新分支
   - 提交代码修改
   - 创建Pull Request
4. **改进文档**：修正文档中的错误，添加新的示例和说明

### 12.1 代码风格要求

- 遵循PEP8代码风格
- 使用类型提示
- 编写清晰的文档字符串
- 提交前运行代码检查工具

## 13. 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 14. 总结

S-CVT Attention Fusion 代码库采用模块化设计，实现了清晰的职责分离，便于维护和扩展。通过YAML配置文件可以灵活调整训练参数，支持多种训练模式和配置。该代码库支持稀疏多视角注意力、卫星图像融合和实例分割等功能，适用于无人机和卫星图像的联合处理与分析。

重构后的代码结构更加清晰，模块化程度更高，提高了代码的可维护性和可扩展性，为后续的功能扩展和优化奠定了良好的基础。
