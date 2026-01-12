# S-CVT Attention Fusion 代码库说明

## 1. 项目概述

S-CVT Attention Fusion 是一个基于原始 CVT（Cross-View Transformers）的逐层注意力融合模型，用于无人机和卫星图像的联合处理与分析。该模型支持稀疏多视角注意力、卫星图像融合和实例分割等功能。

### 主要特点

- 支持**稀疏多视角注意力**，降低计算复杂度
- 实现**卫星图像和无人机图像的融合**
- 集成**Mask2Former**进行实例分割
- 支持**梯度累积**和**混合精度训练**
- 支持**分布式训练**（DDP 和 FSDP）
- 提供**灵活的配置管理**和**检查点管理**

## 2. 目录结构

```
SCVT/
├── configs/                  # 配置文件目录
│   └── default.yaml         # 默认训练配置文件
├── scripts/                  # 训练脚本目录
│   └── train_scvt_attention_fusion.py # 主训练脚本
└── src/                      # 核心源代码目录
    ├── data/               # 数据处理模块
    │   └── scvt_attention_fusion_dataset.py # 数据集实现
    ├── models/             # 模型模块
    │   ├── scvt_attention_fusion_sparse.py # 核心模型实现
    │   └── model_factory.py # 模型创建工厂
    ├── losses/             # 损失函数模块
    │   └── mask2former_loss.py # Mask2Former损失实现
    ├── trainers/           # 训练器模块
    │   └── scvt_trainer.py # 核心训练器
    └── utils/              # 工具函数模块
        ├── config.py       # 配置管理
        └── distributed.py  # 分布式训练工具
```

## 3. 核心模块说明

### 3.1 配置管理 (`src/utils/config.py`)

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

### 3.2 数据处理 (`src/data/scvt_attention_fusion_dataset.py`)

**功能**：实现数据集加载、预处理和数据增强，支持无人机和卫星图像的联合加载。

**主要组件**：
- `SCVTAttentionFusionDataset` 类：数据集核心实现
- `custom_collate_fn`：自定义数据收集函数，处理不同大小的掩码和标注
- `create_dataloaders`：创建训练和验证数据加载器

**主要功能**：
- 多视角无人机图像加载
- 卫星图像加载
- 相机内外参处理
- 建筑物掩码生成
- 实例分割掩码生成
- 数据增强支持

### 3.3 模型设计 (`src/models/`)

**功能**：包含模型定义和创建工厂，支持灵活的模型配置。

#### 3.3.1 核心模型 (`scvt_attention_fusion_sparse.py`)

**主要组件**：
- `SCVTAttentionFusion` 类：核心模型实现
- `SparseAttentionFunction`：自定义稀疏注意力实现
- `CrossViewAttention`：跨视角注意力模块
- `SatelliteEncoder`：卫星图像编码器
- `FusionModule`：特征融合模块

**主要功能**：
- 稀疏多视角注意力计算
- 逐层特征融合
- 卫星图像和无人机图像融合
- Mask2Former实例分割头

#### 3.3.2 模型工厂 (`model_factory.py`)

**主要组件**：
- `create_scvt_model`：创建S-CVT Attention Fusion模型
- `create_resnet_backbone`：创建ResNet50骨干网络
- `create_satellite_encoder`：创建卫星图像编码器

**功能**：根据配置动态创建和配置模型，处理模型的不同组件和参数。

### 3.4 损失函数 (`src/losses/mask2former_loss.py`)

**功能**：实现Mask2Former的损失函数，支持实例感知的损失计算。

**主要组件**：
- `compute_instance_aware_loss`：实例感知的掩码损失
- `compute_dice_loss`：Dice损失
- `compute_ce_loss`：交叉熵损失
- `compute_combined_loss`：组合损失
- `compute_mask_loss`：掩码损失

**设计特点**：
- 支持实例级别的损失计算
- 实现贪心匹配算法，将预测掩码分配到真实实例
- 支持未匹配查询的背景损失计算

### 3.5 训练器 (`src/trainers/scvt_trainer.py`)

**功能**：整合数据加载、模型训练、验证和检查点管理等功能，实现完整的训练流程。

**主要组件**：
- `SCVTTrainer` 类：训练器核心实现
- 训练循环：实现完整的训练流程
- 验证流程：在每个epoch后执行验证
- 检查点管理：保存和恢复训练状态

**主要功能**：
- 数据加载器初始化
- 模型创建与配置
- 分布式训练支持
- 梯度累积和混合精度训练
- 学习率调度
- 检查点保存和恢复
- 日志记录

### 3.6 分布式训练工具 (`src/utils/distributed.py`)

**功能**：提供分布式训练的初始化和辅助功能。

**主要组件**：
- `init_distributed_mode`：初始化分布式训练环境
- `setup_for_distributed`：设置分布式训练的打印行为
- `is_main_process`：检查是否为主进程
- `get_rank`：获取当前进程的rank
- `get_world_size`：获取分布式世界大小
- `cleanup_distributed`：清理分布式训练资源

## 4. 配置说明

### 4.1 配置文件结构

配置文件采用YAML格式，主要分为以下几个部分：

```yaml
# 数据配置
data:
  drone_data_root: "/data/wangcheng/dataset/university-test/D"
  satellite_data_root: "/data/wangcheng/dataset/university-test/S"
  # 其他数据参数...

# 模型配置
model:
  num_classes: 2
  model_dim: 128
  # 其他模型参数...

# 训练配置
training:
  batch_size: 1
  num_epochs: 50
  # 其他训练参数...

# 路径配置
paths:
  checkpoint_dir: "checkpoints/scvt_attention_fusion"
  log_dir: "logs/scvt_attention_fusion"
  # 其他路径参数...
```

### 4.2 主要配置项说明

#### 数据配置 (`data`)

| 配置项 | 说明 | 默认值 |
|-------|------|--------|
| `drone_data_root` | 无人机数据根目录 | `/data/wangcheng/dataset/university-test/D` |
| `satellite_data_root` | 卫星数据根目录 | `/data/wangcheng/dataset/university-test/S` |
| `drone_image_size` | 无人机图像尺寸 | `[384, 384]` |
| `satellite_image_size` | 卫星图像尺寸 | `[384, 384]` |
| `num_sample_images` | 每个场景采样的无人机图像数量 | `10` |
| `num_workers` | 数据加载工作线程数 | `2` |

#### 模型配置 (`model`)

| 配置项 | 说明 | 默认值 |
|-------|------|--------|
| `num_classes` | 类别数量 | `2` |
| `model_dim` | 模型特征维度 | `128` |
| `bev.bev_height` | BEV高度 | `80` |
| `bev.bev_width` | BEV宽度 | `80` |
| `cross_view.heads` | 注意力头数 | `4` |
| `cross_view.dim_head` | 每个注意力头的维度 | `32` |
| `fusion.sat_dim` | 卫星图像编码器输出维度 | `2048` |
| `fusion.fusion_dim` | 融合后的特征维度 | `256` |

#### 训练配置 (`training`)

| 配置项 | 说明 | 默认值 |
|-------|------|--------|
| `batch_size` | 批大小 | `1` |
| `num_epochs` | 训练轮数 | `50` |
| `learning_rate` | 学习率 | `0.001` |
| `weight_decay` | 权重衰减 | `0.0001` |
| `warmup_epochs` | 学习率预热轮数 | `5` |
| `gradient_accumulation_steps` | 梯度累积步数 | `8` |
| `use_sparse` | 是否使用稀疏注意力 | `true` |
| `sparse_ratio` | 稀疏比例 | `0.05` |
| `use_mixed_precision` | 是否使用混合精度训练 | `false` |

### 4.3 配置调整方法

要调整训练参数，只需编辑 `configs/default.yaml` 文件，修改相应的配置项即可。例如，要调整训练轮数和学习率：

```yaml
training:
  num_epochs: 100  # 将训练轮数从50改为100
  learning_rate: 0.0005  # 将学习率从0.001改为0.0005
```

## 5. 训练流程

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

## 6. 代码重构说明

### 6.1 重构前的代码结构

重构前，所有代码都集中在单个脚本 `train_scvt_attention_fusion.py` 中，代码结构混乱，难以维护和扩展。

### 6.2 重构后的代码结构

重构后，代码被组织成清晰的模块化结构，每个模块负责特定的功能，实现了良好的职责分离。

### 6.3 重构带来的改进

1. **模块化设计**：将代码分解为多个模块，每个模块职责明确，易于维护和扩展
2. **集中化配置**：使用YAML配置文件管理所有训练参数，便于版本控制和参数调整
3. **清晰的职责分离**：
   - 配置管理：负责配置加载和解析
   - 数据处理：负责数据加载和预处理
   - 模型设计：负责模型定义和创建
   - 损失函数：负责损失计算
   - 训练器：负责训练流程实现
4. **提高了代码的可复用性**：各个模块可以独立复用，便于测试和调试
5. **支持分布式训练**：实现了完整的分布式训练支持
6. **降低了代码的复杂度**：将复杂的训练逻辑分解为多个简单的模块

## 7. 核心 API 说明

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
