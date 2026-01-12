# FSDP 显存优化指南

## 概述

本文档详细说明如何在 S-CVT Attention Fusion 项目中启用 FSDP（Fully Sharded Data Parallel）来解决单张 GPU 显存不足的问题。

---

## 当前 FSDP 启用情况

### 默认配置状态

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `use_ddp` | `true` ✅ | **DDP 已启用（默认）** |
| `use_fsdp` | `false` ❌ | **FSDP 已禁用（默认）** |
| 当前分布式策略 | DDP | 使用数据并行而非参数分片 |

**配置文件位置**：`configs/default.yaml` (第93-96行)

```yaml
# 分布式训练
distributed:
  use_ddp: true          # ✅ 启用DDP
  use_fsdp: false        # ❌ FSDP未启用
  sharding_strategy: "SHARD_GRAD_OP"
```

### 答案总结

**当前脚本在训练模型时默认没有启用 FSDP** ❌

- 仅使用 DDP（Data Distributed Parallel）
- DDP 会在每个 GPU 上复制完整模型
- 不利于显存不足的情况

---

## DDP vs FSDP 对比

### 工作原理对比

#### DDP（当前方案）
```
数据 A      数据 B      数据 C      数据 D
  ↓          ↓          ↓          ↓
GPU0       GPU1       GPU2       GPU3
  ↓          ↓          ↓          ↓
模型副本1   模型副本1   模型副本1   模型副本1
  ↓          ↓          ↓          ↓
梯度汇总 → 参数更新
```

**特点**：每个GPU都存储完整模型

#### FSDP（优化方案）
```
数据 A      数据 B      数据 C      数据 D
  ↓          ↓          ↓          ↓
GPU0       GPU1       GPU2       GPU3
  ↓          ↓          ↓          ↓
模型分片1   模型分片2   模型分片3   模型分片4
  ↓          ↓          ↓          ↓
分片梯度汇总 → 分片参数更新
```

**特点**：模型参数分散在各 GPU 上

### 详细对比表

| 特性 | DDP（当前） | FSDP（推荐） |
|------|-----------|-----------|
| **内存模式** | 复制模型 | 分片模型参数 |
| **显存占用** | 高（每GPU需完整模型） | 低（参数分散） |
| **单GPU显存** | 需要完整模型大小 | 仅需 1/N 模型大小（N=GPU数） |
| **通信开销** | 中等 | 较高（频繁同步） |
| **适用场景** | 多GPU显存充足 | **显存不足** |
| **启用难度** | 简单 | 中等（需配置） |
| **实现复杂度** | 低 | 高 |
| **显存节省** | 无 | **70-90%** |
| **训练速度** | 基准速度 | 速度下降 5-15% |

---

## GPU 显存不足问题分析

### DDP 的显存占用

```
总显存占用 = 模型参数 + 优化器状态 + 梯度 + 批数据 + 中间激活

具体：
- 模型参数：~5GB（完整模型）
- 优化器状态（Adam）：~10GB（2× 参数）
- 梯度：~5GB
- 批数据：~2GB
- 中间激活：~3GB
━━━━━━━━━━━━━━━━━━
总计：~25GB（单GPU）
```

**问题**：每个 GPU 都需要这个量的显存，无法充分利用多GPU。

### FSDP 的显存占用

```
总显存占用 = (模型参数/N) + (优化器状态/N) + (梯度/N) + 批数据 + 中间激活

具体（以4个GPU为例）：
- 模型参数：~1.25GB（分片到4个GPU）
- 优化器状态：~2.5GB（分片）
- 梯度：~1.25GB（分片）
- 批数据：~2GB（在该GPU上的批量）
- 中间激活：~1GB
━━━━━━━━━━━━━━━━━━
总计：~8GB（单GPU）× 4 = 32GB（总）
相比DDP节省：25GB × 4 = 100GB → 32GB，节省68GB
```

**优势**：显存使用率提高到 70-90%。

---

## 启用 FSDP 的完整步骤

### 方案 1：修改默认配置（推荐）

#### 步骤 1：编辑配置文件

编辑 `configs/default.yaml`：

```yaml
# 训练配置
training:
  batch_size: 1
  num_epochs: 50
  learning_rate: 0.001
  weight_decay: 0.0001
  warmup_epochs: 5
  gradient_accumulation_steps: 8
  gradient_clip_norm: 1.0
  cuda_empty_cache_interval: 10
  save_interval: 5
  resume: null

  # 分布式训练 ← 修改这里
  distributed:
    use_ddp: false         # ✅ 改为 false
    use_fsdp: true         # ✅ 改为 true
    sharding_strategy: "SHARD_GRAD_OP"  # 推荐策略

  # 混合精度 ← 建议也启用
  mixed_precision:
    enabled: true          # ✅ 改为 true（与FSDP配合）
    use_cpu_offload: false # 保持 false（除非必要）
```

#### 步骤 2：运行训练

**单 GPU 测试**：
```bash
python scripts/train_scvt_attention_fusion.py
```

**多 GPU 分布式训练**（4个GPU）：
```bash
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py
```

**自定义配置**：
```bash
python scripts/train_scvt_attention_fusion.py --config default.yaml
```

### 方案 2：创建 FSDP 专用配置文件

如果不想修改默认配置，可以创建专用配置文件进行对比实验。

#### 步骤 1：复制配置文件

```bash
cp configs/default.yaml configs/default_fsdp.yaml
```

#### 步骤 2：编辑新配置文件

编辑 `configs/default_fsdp.yaml`，修改分布式设置：

```yaml
distributed:
  use_ddp: false
  use_fsdp: true
  sharding_strategy: "SHARD_GRAD_OP"

mixed_precision:
  enabled: true
  use_cpu_offload: false
```

#### 步骤 3：运行训练

```bash
# 使用 FSDP 配置
python scripts/train_scvt_attention_fusion.py --config default_fsdp.yaml
```

#### 步骤 4：对比实验

```bash
# 运行 DDP 版本（原始配置）
python scripts/train_scvt_attention_fusion.py --config default.yaml

# 运行 FSDP 版本（新配置）
python scripts/train_scvt_attention_fusion.py --config default_fsdp.yaml

# 比较日志和性能指标
```

### 方案 3：命令行覆盖（快速测试）

虽然脚本当前不支持命令行直接控制 FSDP，但可以先编辑配置文件后运行：

```bash
# 编辑配置后运行
python scripts/train_scvt_attention_fusion.py
```

---

## FSDP 分片策略详解

### 三种分片策略

#### 1. FULL_SHARD（完全分片）

```yaml
sharding_strategy: "FULL_SHARD"
```

**分片内容**：
- ✅ 模型参数
- ✅ 梯度
- ✅ 优化器状态

**内存节省**：**最高** (~90%)

**通信开销**：**最高**

**适用场景**：显存严重不足，网络延迟不敏感

**配置示例**：
```yaml
distributed:
  use_fsdp: true
  sharding_strategy: "FULL_SHARD"

mixed_precision:
  enabled: true
  use_cpu_offload: false  # 保持GPU-GPU通信速度
```

#### 2. SHARD_GRAD_OP（梯度和优化器分片）⭐ **推荐**

```yaml
sharding_strategy: "SHARD_GRAD_OP"
```

**分片内容**：
- ❌ 模型参数（不分片，全复制）
- ✅ 梯度（分片）
- ✅ 优化器状态（分片）

**内存节省**：**中等** (~50-70%)

**通信开销**：**中等**

**适用场景**：**大多数情况下的最佳选择**

**优点**：
- 内存节省显著
- 通信开销可接受
- 易于调试和配置
- 大模型上效果好

**配置示例**：
```yaml
distributed:
  use_fsdp: true
  sharding_strategy: "SHARD_GRAD_OP"  # ⭐ 推荐

mixed_precision:
  enabled: true
  use_cpu_offload: false
```

#### 3. NO_SHARD（无分片）

```yaml
sharding_strategy: "NO_SHARD"
```

**分片内容**：无

**内存节省**：无（等同于 DDP）

**通信开销**：无

**说明**：设置此项等同于不使用 FSDP，仅用于参数测试

### 分片策略决策流程

```
显存充足（>30GB per GPU）
    ↓ 是
使用 DDP （use_fsdp: false）

    ↓ 否
显存中等（10-30GB per GPU）
    ↓ 是
使用 SHARD_GRAD_OP ⭐ 推荐

    ↓ 否
显存严重不足（<10GB per GPU）
    ↓ 是
使用 FULL_SHARD + 混合精度

    ↓ 否（极端情况）
使用 FULL_SHARD + CPU 卸载 ⚠️ 性能会严重下降
```

---

## 混合精度训练（与 FSDP 配合）

### 为什么要启用混合精度？

混合精度训练可进一步降低显存占用，同时保持精度。

| 配置 | 显存占用 | 精度损失 | 速度提升 |
|------|---------|---------|---------|
| FP32 | 1x | 0 | 1x |
| 混合精度 | 0.5x | <1% | 1.2-1.5x |
| FP16 | 0.5x | 1-2% | 1.5-2x |

### 启用混合精度

编辑 `configs/default.yaml`：

```yaml
mixed_precision:
  enabled: true          # ✅ 启用混合精度
  use_cpu_offload: false # 参数卸载到CPU（可选，会降速）
```

### 显存节省效果

```
FP32 + DDP：
  Per GPU: 25GB

FP32 + FSDP (SHARD_GRAD_OP)：
  Per GPU: ~8GB

混合精度 + FSDP (SHARD_GRAD_OP)：
  Per GPU: ~4-5GB ⭐ 显存节省最多
```

---

## 显存优化完整方案

### 方案 A：保守方案（推荐首选）

**适用**：显存 8-16GB

```yaml
# configs/default.yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 8

  distributed:
    use_ddp: false
    use_fsdp: true
    sharding_strategy: "SHARD_GRAD_OP"

  mixed_precision:
    enabled: false        # 不启用混合精度，优先精度
    use_cpu_offload: false

data:
  num_sample_images: 10   # 减少采样图像
```

### 方案 B：平衡方案（推荐）⭐

**适用**：显存 6-12GB

```yaml
# configs/default_balanced.yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 8

  distributed:
    use_ddp: false
    use_fsdp: true
    sharding_strategy: "SHARD_GRAD_OP"  # ⭐ 推荐

  mixed_precision:
    enabled: true         # 启用混合精度
    use_cpu_offload: false

data:
  num_sample_images: 10
```

### 方案 C：激进方案（显存严重不足）

**适用**：显存 < 6GB

```yaml
# configs/default_aggressive.yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 16  # 增加到16步

  distributed:
    use_ddp: false
    use_fsdp: true
    sharding_strategy: "FULL_SHARD"  # 完全分片

  mixed_precision:
    enabled: true
    use_cpu_offload: true  # ⚠️ 启用CPU卸载（会降速30-50%）

model:
  model_dim: 64  # 减小模型维度

data:
  num_sample_images: 8   # 进一步减少采样
```

### 方案 D：只调配置（最简单）

**不启用 FSDP，仅通过配置优化**

```yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 16  # 增加梯度累积

  distributed:
    use_ddp: true
    use_fsdp: false

  mixed_precision:
    enabled: true  # 启用混合精度

model:
  model_dim: 64  # 减小模型维度

data:
  num_sample_images: 8
```

---

## 实际运行示例

### 示例 1：启用 FSDP 基本配置

**编辑配置**：

```bash
# 直接编辑或使用以下命令
cat > /tmp/fsdp_patch.txt << 'EOF'
  distributed:
    use_ddp: false
    use_fsdp: true
    sharding_strategy: "SHARD_GRAD_OP"

  mixed_precision:
    enabled: true
    use_cpu_offload: false
EOF
```

**运行训练**：

```bash
# 4个GPU
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py

# 单GPU测试
python scripts/train_scvt_attention_fusion.py
```

### 示例 2：保存不同配置进行对比

```bash
# 保存当前配置作为备份
cp configs/default.yaml configs/default_ddp.yaml

# 创建 FSDP 版本
cp configs/default.yaml configs/default_fsdp.yaml

# 编辑 default_fsdp.yaml，启用FSDP和混合精度
vim configs/default_fsdp.yaml

# 对比训练
echo "Training with DDP..."
python scripts/train_scvt_attention_fusion.py --config default_ddp.yaml > ddp_train.log 2>&1

echo "Training with FSDP..."
python scripts/train_scvt_attention_fusion.py --config default_fsdp.yaml > fsdp_train.log 2>&1

# 对比日志
diff <(grep "loss" ddp_train.log) <(grep "loss" fsdp_train.log)
```

### 示例 3：监控显存使用

**运行训练时监控显存**：

```bash
# 终端 1：启动分布式训练
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py

# 终端 2：实时监控显存
watch -n 1 nvidia-smi
```

**预期输出**：

```
DDP 模式：
  GPU 0: 23GB / 24GB (95%)
  GPU 1: 23GB / 24GB (95%)
  GPU 2: 23GB / 24GB (95%)
  GPU 3: 23GB / 24GB (95%)
  总占用：92GB / 96GB

FSDP 模式（SHARD_GRAD_OP）：
  GPU 0: 8GB / 24GB (33%)
  GPU 1: 8GB / 24GB (33%)
  GPU 2: 8GB / 24GB (33%)
  GPU 3: 8GB / 24GB (33%)
  总占用：32GB / 96GB（节省60GB）
```

---

## 性能影响分析

### 速度对比

```
DDP：          1.0x（基准）
FSDP + GPU：   0.85-0.95x（减速 5-15%）
FSDP + 混合：  0.95-1.1x（无显著变化或加速）
FSDP + CPU：   0.5-0.7x（减速 30-50%）⚠️
```

### 精度对比

```
FP32 + DDP：        1.0（基准）
FP32 + FSDP：       1.0（相同）
混合精度 + FSDP：   0.99-0.995（损失 <1%）
```

### 应该选择什么？

| 显存大小 | GPU 数 | 推荐方案 | 预期效果 |
|---------|--------|---------|---------|
| > 30GB | 多个 | DDP | 速度快，精度高 |
| 10-30GB | 多个 | FSDP + 混合精度 | 显存节省 50-70%，速度 -10% |
| 6-10GB | 多个 | FSDP + 混合精度 | 显存节省 70-90%，速度 -10% |
| < 6GB | 多个 | FSDP + 混合精度 + CPU卸载 | 显存节省 90%+，**速度 -30% ⚠️** |

---

## 常见问题解答

### Q1: FSDP 会显著降低训练速度吗？

**A**：取决于网络和配置。

- **最坏情况**（完整分片 + CPU卸载）：速度下降 30-50%
- **典型情况**（SHARD_GRAD_OP）：速度下降 5-15%
- **最好情况**（混合精度加速）：可能无显著变化或加速

**建议**：
- 不要启用 CPU 卸载，除非显存极度不足
- 启用混合精度可以抵消通信开销
- 高速网络（NVLink、InfiniBand）开销最小

### Q2: 可以同时启用 DDP 和 FSDP 吗？

**A**：不推荐，两者互斥。

```yaml
# ❌ 错误配置
distributed:
  use_ddp: true
  use_fsdp: true  # 矛盾

# ✅ 正确配置
distributed:
  use_ddp: false   # 选择其中之一
  use_fsdp: true
```

### Q3: FSDP 对小数据集有帮助吗？

**A**：有。FSDP 主要解决显存问题，与数据集大小无关。

- 小数据集 + 大模型 = 显存压力大 → FSDP 有帮助
- 小数据集 + 小模型 = 显存压力小 → FSDP 不必要

### Q4: CPU 卸载会有多大性能影响？

**A**：显著影响。

```
正常FSDP：        1.0x
FSDP + CPU卸载：  0.5-0.7x（减速 30-50%）
```

**何时使用**：
- ❌ 显存还有余地时，勿用
- ⚠️ 显存仅剩 1-2GB 时，考虑
- ✅ 无其他办法时，才用（会非常慢）

### Q5: 如何验证 FSDP 是否生效？

**A**：查看日志输出。

启用 FSDP 后，训练日志应显示：

```
2026-01-12 20:42:XX,XXX - INFO - 使用Fully Sharded Data Parallel (FSDP) 进行多GPU训练
```

若显示以下则未生效：

```
2026-01-12 20:42:XX,XXX - INFO - 使用DistributedDataParallel (DDP) 进行多GPU训练
```

### Q6: FSDP 与混合精度一起用会有问题吗？

**A**：不会，反而推荐一起使用。

```yaml
mixed_precision:
  enabled: true      # ✅ 推荐与FSDP配合
  use_cpu_offload: false
```

**优势**：
- 显存进一步节省
- 训练速度可能加快
- 精度损失 < 1%

### Q7: 如何选择最合适的分片策略？

**A**：根据显存和性能需求：

```
显存充足（>20GB per GPU）
  → NO_SHARD 或 DDP

显存充足（10-20GB per GPU）
  → SHARD_GRAD_OP ⭐ 推荐

显存不足（5-10GB per GPU）
  → SHARD_GRAD_OP + 混合精度

显存严重不足（<5GB per GPU）
  → FULL_SHARD + 混合精度（可能还需CPU卸载）
```

### Q8: 启用 FSDP 后如何调试问题？

**A**：

1. **检查配置**：
```bash
python -c "
from src.utils.config import load_config
config = load_config('default.yaml')
print('FSDP enabled:', config['training']['distributed']['use_fsdp'])
print('Strategy:', config['training']['distributed']['sharding_strategy'])
"
```

2. **查看日志**：
```bash
grep -i "fsdp\|ddp" train.log
```

3. **监控显存**：
```bash
nvidia-smi -l 1  # 每秒刷新一次
```

4. **测试小规模**：
```bash
# 用小数据集测试是否出错
python scripts/train_scvt_attention_fusion.py --config test_fsdp.yaml
```

### Q9: 从 DDP 切换到 FSDP 需要重新训练吗？

**A**：建议重新开始训练。

**原因**：
- 显存分配方式完全不同
- 检查点格式可能不兼容
- 梯度同步方式不同

**操作**：
```yaml
training:
  resume: null  # 清除恢复检查点
```

### Q10: 如何监控 FSDP 的分片效果？

**A**：通过显存占用比例。

```bash
# FSDP 显存占用应约为 DDP 的 1/N（N=GPU数）
# 4个GPU示例：
# DDP: 每个GPU 24GB
# FSDP: 每个GPU 6GB（约 25% 的DDP占用）
```

---

## 最佳实践总结

### 应该做（✅ DO）

✅ **启用FSDP**处理大模型和显存不足的场景
```yaml
use_fsdp: true
sharding_strategy: "SHARD_GRAD_OP"
```

✅ **配合混合精度**使用，进一步节省显存
```yaml
mixed_precision:
  enabled: true
```

✅ **创建多个配置文件**进行对比实验
```bash
configs/default_ddp.yaml      # DDP版本
configs/default_fsdp.yaml     # FSDP版本
```

✅ **监控显存使用**，验证FSDP效果
```bash
watch -n 1 nvidia-smi
```

✅ **逐步调整参数**，找到最优配置
```yaml
# 从保守开始
SHARD_GRAD_OP → 可工作
+ 混合精度 → 进一步优化
+ 减小模型 → 极限优化
```

### 不应该做（❌ DON'T）

❌ **同时启用DDP和FSDP**
```yaml
use_ddp: true
use_fsdp: true  # ❌ 矛盾配置
```

❌ **在显存充足时使用CPU卸载**
```yaml
use_cpu_offload: true  # ❌ 会严重降速
```

❌ **盲目使用FULL_SHARD**
```yaml
sharding_strategy: "FULL_SHARD"  # ❌ 通信开销大
```

❌ **不做任何验证就部署**
```bash
# ❌ 配置后直接跑完整训练
# ✅ 应该先跑少数几个epoch验证
```

❌ **忽视精度影响**
```yaml
# ❌ 盲目降低精度
mixed_precision: true
batch_size: 128  # 过大的批量

# ✅ 监控精度，循序渐进
```

---

## 快速开始（5分钟）

### 步骤1：编辑配置（30秒）

```bash
# 编辑 configs/default.yaml
# 找到第93-96行，修改为：
distributed:
  use_ddp: false
  use_fsdp: true
  sharding_strategy: "SHARD_GRAD_OP"

# 找到第98-100行，修改为：
mixed_precision:
  enabled: true
  use_cpu_offload: false
```

### 步骤2：运行训练（立即）

```bash
# 4个GPU
torchrun --nproc_per_node=4 scripts/train_scvt_attention_fusion.py

# 或单GPU测试
python scripts/train_scvt_attention_fusion.py
```

### 步骤3：监控显存（可选）

```bash
# 新开终端
nvidia-smi -l 1
```

### 完成！

观察日志中的显存占用，应该显著降低。

---

## 故障排除

### 问题1：出现 CUDA OOM 错误

**症状**：
```
RuntimeError: CUDA out of memory
```

**解决**：
1. 确认FSDP已启用（查看日志中的"Using Fully Sharded"）
2. 启用混合精度（`enabled: true`）
3. 减小`num_sample_images`
4. 增加`gradient_accumulation_steps`
5. 考虑使用FULL_SHARD策略

### 问题2：FSDP未生效

**症状**：
```
显存占用仍然很高（>20GB per GPU）
日志显示"Using DistributedDataParallel"
```

**解决**：
1. 检查配置文件格式（YAML缩进）
2. 确认`use_fsdp: true`，`use_ddp: false`
3. 重启Python进程（清除旧配置缓存）
4. 检查是否有多个配置文件被加载

### 问题3：训练速度显著下降

**症状**：
```
总训练时间翻倍
```

**原因**：
- CPU卸载启用（关闭它）
- FULL_SHARD策略（改为SHARD_GRAD_OP）
- 网络延迟过高（无法解决）

**解决**：
```yaml
mixed_precision:
  use_cpu_offload: false  # ← 禁用CPU卸载

distributed:
  sharding_strategy: "SHARD_GRAD_OP"  # ← 改为此策略
```

### 问题4：精度显著下降

**症状**：
```
验证集精度突然下降5%以上
```

**原因**：
- 混合精度配置不当
- 学习率需要调整
- 批量大小变化

**解决**：
1. 确认混合精度未过度（损失应<1%）
2. 降低学习率（乘以0.5）
3. 检查批量大小是否变化

---

## 总结对比表

### 三种训练模式对比

| 指标 | DDP | FSDP(推荐) | FSDP+CPU |
|------|-----|-----------|----------|
| **显存占用** | 100% | 30-50% | 10-20% |
| **训练速度** | 100% | 85-95% | 50-70% |
| **精度** | 100% | ~100% | 99-100% |
| **显存充足** | 推荐 | 可用 | 不推荐 |
| **显存不足** | 无法运行 | **推荐** | 最后手段 |
| **配置难度** | 简单 | 中等 | 复杂 |

### 何时使用什么

```
显存充足（>25GB per GPU）
    └─ 使用 DDP（当前）

显存中等（10-25GB per GPU）
    └─ 使用 FSDP + 混合精度 ⭐

显存不足（5-10GB per GPU）
    └─ 使用 FSDP + 混合精度 + 减模型

显存严重不足（<5GB per GPU）
    └─ 使用 FSDP + 混合精度 + CPU卸载
       ⚠️ 但训练会很慢
```

---

## 相关文件

| 文件 | 说明 |
|------|------|
| `configs/default.yaml` | 主配置文件 |
| `src/trainers/scvt_trainer.py` | FSDP实现代码 |
| `scripts/train_scvt_attention_fusion.py` | 训练脚本 |
| `FSDP显存优化指南.md` | 本文档 |

---

## 参考资源

### PyTorch 官方文档

- [FSDP 官方教程](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [混合精度训练](https://pytorch.org/docs/stable/amp.html)
- [分布式训练](https://pytorch.org/docs/stable/distributed.html)

### 相关论文

- ZeRO: 高效的GPU显存优化方案（微软）
- FSDP 的技术基础

---

## 更新日志

| 日期 | 内容 |
|------|------|
| 2026-01-12 | 初次创建，包含完整FSDP指南 |

---

**文档作者**：SCVT 项目团队
**最后更新**：2026-01-12
**文档版本**：1.0
