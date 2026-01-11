#!/usr/bin/env python3
"""
S-CVT Attention Fusion 训练脚本

基于原始CVT的逐层注意力融合模型训练脚本
支持：
- 梯度累积
- 混合精度训练
- 检查点保存和恢复
- 分布式训练 (DDP)
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.amp import autocast, GradScaler
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from functools import partial
import torchvision.models as models
from tqdm import tqdm
import logging

# 添加项目路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

os.chdir(project_root)

# 打印基本信息
print(f"Working directory: {os.getcwd()}")
print(f"Python executable: {sys.executable}")

# 导入模块
from models.scvt_attention_fusion_sparse import SCVTAttentionFusion, CVTEncoder
from data.scvt_attention_fusion_dataset import SCVTAttentionFusionDataset, custom_collate_fn

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Config:
    """训练配置"""
    # 数据相关
    drone_data_root = "/data/wangcheng/dataset/university-test/D"
    satellite_data_root = "/data/wangcheng/dataset/university-test/S"

    # 场景ID分配（需要根据实际情况调整）
    train_scene_ids = None  # None表示自动加载所有
    val_scene_ids = None

    # 模型参数 - 优化显存占用
    num_classes = 2
    image_height = 384
    image_width = 384
    bev_height = 80
    bev_width = 80
    h_meters = 100.0
    w_meters = 100.0
    model_dim = 128  # Keep at 128 to avoid dimension mismatch issues

    # 训练参数
    batch_size = 1
    num_epochs = 10
    learning_rate = 1e-3
    weight_decay = 1e-4
    warmup_epochs = 5
    gradient_accumulation_steps = 8  # 增加到 8，每 8 步执行一次优化器更新，进一步节省显存
    gradient_clip_norm = 1.0

    # 长期训练显存管理
    cuda_empty_cache_interval = 10  # 每10个batch清空一次CUDA缓存，防止碎片化

    # 数据加载
    num_workers = 4
    num_sample_images = 10  # 10个视角（~10.2GB注意力矩阵 + 梯度）

    # FSDP 和混合精度配置（新增）
    use_fsdp = False  # 禁用 FSDP
    use_mixed_precision = False  # 禁用混合精度（FP16），因为模型中有不支持FP16的操作
    use_cpu_offload = False  # 是否将优化器状态卸载到CPU（可进一步节省显存，但速度变慢）
    sharding_strategy = "SHARD_GRAD_OP"  # FSDP分片策略: FULL_SHARD(最激进), SHARD_GRAD_OP(平衡), NO_SHARD

    # 输出
    checkpoint_dir = "checkpoints/scvt_attention_fusion"
    log_dir = "logs/scvt_attention_fusion"
    save_interval = 5  # 每5个epoch保存一次

    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1


def create_resnet_backbone(pretrained=True):
    """创建ResNet50 backbone"""
    resnet = models.resnet50(pretrained=pretrained)

    class ResNetBackbone(nn.Module):
        def __init__(self, resnet):
            super().__init__()
            self.conv1 = resnet.conv1
            self.bn1 = resnet.bn1
            self.relu = resnet.relu
            self.maxpool = resnet.maxpool
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4

            # 各阶段输出形状
            self.output_shapes = [
                (1, 256, 128, 128),   # layer1
                (1, 512, 64, 64),    # layer2
                (1, 1024, 32, 32),   # layer3
                (1, 2048, 16, 16),   # layer4
            ]

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            features = []
            x = self.layer1(x)
            features.append(x)
            x = self.layer2(x)
            features.append(x)
            x = self.layer3(x)
            features.append(x)
            x = self.layer4(x)
            features.append(x)

            return features

    return ResNetBackbone(resnet)


class SatelliteEncoder(nn.Module):
    """卫星图像编码器 - 提取空间特征图而不是全局特征"""
    def __init__(self, pretrained=True, output_dim=2048):
        super().__init__()
        resnet = models.resnet50(pretrained=pretrained)

        # 保留backbone但去掉全局平均池化和分类层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.output_dim = output_dim

    def forward(self, x):
        """
        提取卫星图像的空间特征
        Args:
            x: (b, 3, h, w) - 卫星图像
        Returns:
            (b, 2048, h/32, w/32) - 空间特征图
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x  # (b, 2048, h/32, w/32)


def create_model(config: Config, use_sparse: bool = True, sparse_ratio: float = 0.1) -> nn.Module:
    """创建模型 - 支持稀疏多视角注意力和卫星图像融合"""
    backbone = create_resnet_backbone(pretrained=True)

    cross_view_config = {
        'image_height': config.image_height,
        'image_width': config.image_width,
        'qkv_bias': False,
        'heads': 4,
        'dim_head': 32,
        'skip': True,
    }

    bev_embedding_config = {
        'sigma': 1.0,
        'bev_height': config.bev_height,
        'bev_width': config.bev_width,
        'h_meters': config.h_meters,
        'w_meters': config.w_meters,
        'offset': 0.0,
        'decoder_blocks': [2, 2],
    }

    # 创建卫星编码器（提取空间特征而不是全局特征）
    sat_encoder = SatelliteEncoder(pretrained=True, output_dim=2048)

    # 融合配置
    fusion_config = {
        'sat_dim': 2048,  # ResNet50 layer4 的输出维度
        'fusion_dim': 256,  # 融合后的维度
    }

    model = SCVTAttentionFusion(
        backbone=backbone,
        cross_view=cross_view_config,
        bev_embedding=bev_embedding_config,
        sat_encoder=sat_encoder,
        fusion_config=fusion_config,
        num_classes=config.num_classes,
        dim=config.model_dim,  # Use config value to avoid mismatch
        middle=[2, 2, 2, 2],
        scale=1.0,
        output_size=(config.image_height, config.image_width),
        use_sparse=use_sparse,
        sparse_ratio=sparse_ratio,
        # 优化参数：减小Mask2Former容量
        mask2former_hidden_dim=128,  # Reduce from 256 to save memory
        mask2former_num_layers=3,
    )

    return model


def compute_dice_loss(logits, targets, num_classes=2):
    """计算Dice损失"""
    probs = F.softmax(logits, dim=1)

    loss = 0.0
    for c in range(num_classes):
        pred = probs[:, c]
        target = (targets == c).float()

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        dice = 1 - (2 * intersection + 1e-6) / (union + 1e-6)
        loss += dice

    return loss / num_classes


def compute_ce_loss(logits, targets):
    """计算交叉熵损失"""
    return F.cross_entropy(logits, targets.long(), reduction='mean')


def compute_combined_loss(logits, targets, alpha=0.5):
    """组合Dice和交叉熵损失"""
    dice_loss = compute_dice_loss(logits, targets)
    ce_loss = compute_ce_loss(logits, targets)
    return alpha * dice_loss + (1 - alpha) * ce_loss


def compute_mask_loss(masks, targets, alpha=0.5):
    """
    计算Mask2Former的掩码损失（针对多查询）

    Args:
        masks: (b, num_queries, H, W) - 预测的掩码
        targets: (b, 1, H, W) - 目标分割掩码 (0/1)
        alpha: Dice损失权重

    Returns:
        标量损失值
    """
    b, num_queries, h, w = masks.shape

    # 对每个查询计算损失
    losses = []
    for i in range(num_queries):
        pred_mask = masks[:, i]  # (b, h, w)

        # Dice损失
        pred_prob = torch.sigmoid(pred_mask)
        target_flat = (targets[:, 0] > 0.5).float()

        intersection = (pred_prob * target_flat).sum()
        union = pred_prob.sum() + target_flat.sum()
        dice = 1 - (2 * intersection + 1e-6) / (union + 1e-6)

        # BCE损失
        bce = F.binary_cross_entropy_with_logits(pred_mask, target_flat)

        # 组合损失
        loss = alpha * dice + (1 - alpha) * bce
        losses.append(loss)

    # 返回平均损失
    return torch.mean(torch.stack(losses))


def compute_instance_aware_loss(masks, instance_mask, alpha=0.5):
    """
    计算实例感知的Mask2Former损失，利用实例级标注进行监督

    核心思想：使用实例掩码指导Mask2Former的查询学习
    - 使用贪心匹配将预测掩码分配到真实实例
    - 匹配的查询学习对应实例
    - 未匹配的查询学习背景

    Args:
        masks: (b, num_queries, H, W) - 预测的掩码（logits）
        instance_mask: (b, H, W) - 实例分割掩码，0为背景，>0为实例ID
        alpha: Dice损失权重 (vs BCE)

    Returns:
        标量损失值, 匹配字典列表 (用于类别损失计算)
    """
    b, num_queries, h, w = masks.shape
    device = masks.device
    total_loss = 0.0
    num_samples = 0
    all_matches = []  # 保存所有batch的匹配信息

    for batch_idx in range(b):
        pred_masks = masks[batch_idx]  # (num_queries, h, w)
        inst_mask = instance_mask[batch_idx]  # (h, w)

        # 获取此场景中的实例ID列表（排除背景0）
        instance_ids = torch.unique(inst_mask)
        instance_ids = instance_ids[instance_ids > 0]
        num_instances = len(instance_ids)

        # 初始化该batch的匹配字典
        batch_matches = {}

        # 如果没有实例，整个图像是背景
        if num_instances == 0:
            for q_idx in range(num_queries):
                pred = pred_masks[q_idx]
                # 所有查询都预测背景
                bce = F.binary_cross_entropy_with_logits(pred, torch.zeros_like(pred))
                total_loss += bce
            num_samples += num_queries
            all_matches.append(batch_matches)
            continue

        # 构建真实实例掩码: (num_instances, h, w)
        instance_target_masks = []
        for inst_id in instance_ids:
            inst_binary_mask = (inst_mask == inst_id).float()
            instance_target_masks.append(inst_binary_mask)
        instance_target_masks = torch.stack(instance_target_masks, dim=0)

        # 计算IoU矩阵用于匹配: (num_queries, num_instances)
        pred_probs = torch.sigmoid(pred_masks)
        iou_matrix = torch.zeros(num_queries, num_instances, device=device)

        for q_idx in range(num_queries):
            pred_prob = pred_probs[q_idx]
            for inst_idx in range(num_instances):
                target = instance_target_masks[inst_idx]
                intersection = (pred_prob * target).sum()
                union = pred_prob.sum() + target.sum() - intersection
                iou = intersection / (union + 1e-6)
                iou_matrix[q_idx, inst_idx] = iou

        # 贪心匹配：为每个实例分配最佳查询
        sorted_pairs = []
        for q_idx in range(num_queries):
            for inst_idx in range(num_instances):
                sorted_pairs.append((iou_matrix[q_idx, inst_idx].item(), q_idx, inst_idx))
        sorted_pairs.sort(reverse=True)

        matched_queries = set()
        matched_instances = set()
        matches = {}

        for iou_score, q_idx, inst_idx in sorted_pairs:
            if q_idx not in matched_queries and inst_idx not in matched_instances:
                matches[q_idx] = inst_idx
                matched_queries.add(q_idx)
                matched_instances.add(inst_idx)

        # 计算匹配查询的损失
        for q_idx, inst_idx in matches.items():
            pred = pred_masks[q_idx]
            target = instance_target_masks[inst_idx]

            pred_prob = torch.sigmoid(pred)
            intersection = (pred_prob * target).sum()
            union = pred_prob.sum() + target.sum()
            dice = 1 - (2 * intersection + 1e-6) / (union + 1e-6)

            bce = F.binary_cross_entropy_with_logits(pred, target)
            loss = alpha * dice + (1 - alpha) * bce
            total_loss += loss
            num_samples += 1

        # 未匹配查询学习背景
        unmatched_queries = set(range(num_queries)) - matched_queries
        bg_mask = torch.ones(h, w, dtype=torch.float32, device=device)
        for inst_id in instance_ids:
            bg_mask[inst_mask == inst_id] = 0.0

        for q_idx in unmatched_queries:
            pred = pred_masks[q_idx]
            bce = F.binary_cross_entropy_with_logits(pred, bg_mask)
            total_loss += bce
            num_samples += 1

        # 保存该batch的匹配信息
        batch_matches = {
            'matches': matches,
            'matched_queries': matched_queries,
            'num_queries': num_queries
        }
        all_matches.append(batch_matches)

    if num_samples > 0:
        return total_loss / num_samples, all_matches
    else:
        return torch.tensor(0.0, device=device), all_matches


def init_distributed_mode(args):
    """初始化分布式训练"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    else:
        logger.info('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    logger.info(f'| distributed init (rank {args.rank}): {args.dist_url}', )
    torch.distributed.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank
    )
    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as builtins_module
    builtin_print = builtins_module.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    builtins_module.print = print


def train_epoch(model, train_loader, optimizer, device, config, scaler=None):
    """训练一个epoch - 支持混合精度"""
    model.train()

    total_loss = 0.0
    num_batches = 0
    accumulation_counter = 0

    # 创建混合精度上下文
    use_amp = config.use_mixed_precision and torch.cuda.is_available()
    scaler = GradScaler() if use_amp and scaler is None else scaler

    pbar = tqdm(train_loader, desc='Training', ncols=100)
    for batch_idx, batch in enumerate(pbar):
        drone_images = batch['drone_images'].to(device)
        satellite_image = batch['satellite_image'].to(device)
        segmentation_mask = batch['segmentation_mask'].to(device)
        instance_mask = batch['instance_mask'].to(device)
        intrinsics = batch['intrinsics'].to(device)
        extrinsics = batch['extrinsics'].to(device)

        # 将intrinsics和extrinsics按模型期望的格式组织
        batch_input = {
            'image': drone_images,
            'intrinsics': intrinsics,
            'extrinsics': extrinsics,
            'satellite_image': satellite_image,  # 添加卫星图像用于融合
        }

        # 前向传播 - 使用自动混合精度
        with autocast(device_type='cuda', enabled=use_amp):
            output = model(batch_input)
            masks = output['masks']  # (b, num_queries, H, W)
            class_logits = output['class_logits']  # (b, num_queries, num_classes+1)

        # 调整分割掩码和实例掩码大小以匹配输出（如果需要）
        if masks.shape[2:] != segmentation_mask.shape[1:]:
            segmentation_mask = F.interpolate(
                segmentation_mask.unsqueeze(1).float(),
                size=masks.shape[2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)
            instance_mask = F.interpolate(
                instance_mask.unsqueeze(1).float(),
                size=masks.shape[2:],
                mode='nearest'
            ).squeeze(1).long()

        # 计算Mask2Former损失：实例感知掩码损失 + 类别损失
        # 使用实例级标注而非简单的二值掩码
        mask_loss, all_matches = compute_instance_aware_loss(masks, instance_mask)

        # 类别损失（交叉熵）- 基于query-instance匹配结果分配标签
        # 匹配的query预测前景(1)，未匹配的query预测背景(0)
        # class_logits: (b, num_queries, num_classes+1)
        # 转换为: (b*num_queries, num_classes+1)
        b, num_q, num_cls = class_logits.shape
        class_logits_flat = class_logits.reshape(b * num_q, num_cls)

        # 根据匹配信息构建类别标签
        class_targets = []
        for batch_idx, match_info in enumerate(all_matches):
            matched_queries = match_info.get('matched_queries', set())
            num_queries = match_info.get('num_queries', num_q)

            # 为该batch的所有query分配标签
            for q_idx in range(num_queries):
                if q_idx in matched_queries:
                    class_targets.append(1)  # 前景（匹配到实例）
                else:
                    class_targets.append(0)  # 背景（未匹配）

        class_targets = torch.tensor(class_targets, dtype=torch.long, device=device)

        # 确保标签数量与logits一致
        if len(class_targets) != class_logits_flat.shape[0]:
            # 如果不匹配，使用旧的方法作为备选（向后兼容）
            class_label = (segmentation_mask.sum(dim=[1, 2]) > 0).long()
            class_targets = class_label.unsqueeze(1).expand(-1, num_q).reshape(-1).to(device)

        class_loss = F.cross_entropy(class_logits_flat, class_targets)

        loss = mask_loss + class_loss

        # 梯度累积：归一化损失
        loss = loss / config.gradient_accumulation_steps

        # 反向传播 - 支持混合精度
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accumulation_counter += 1
        total_loss += loss.item() * config.gradient_accumulation_steps  # 恢复实际损失值用于统计
        num_batches += 1

        # 梯度累积：只在累积完成后更新
        if accumulation_counter >= config.gradient_accumulation_steps:
            # 梯度裁剪 (混合精度时由scaler处理)
            if use_amp:
                scaler.unscale_(optimizer)
            if config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)

            # 优化器更新
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad()
            accumulation_counter = 0

            # 定期清空CUDA缓存，防止长期训练中的显存碎片化
            if (num_batches % config.cuda_empty_cache_interval) == 0:
                torch.cuda.empty_cache()

        pbar.set_postfix({'loss': total_loss / num_batches})

    return total_loss / num_batches


@torch.no_grad()
def validate(model, val_loader, device, config):
    """验证 - 支持混合精度"""
    model.eval()

    total_loss = 0.0
    num_batches = 0

    use_amp = config.use_mixed_precision and torch.cuda.is_available()

    pbar = tqdm(val_loader, desc='Validating', ncols=100)
    for batch in pbar:
        drone_images = batch['drone_images'].to(device)
        satellite_image = batch['satellite_image'].to(device)
        segmentation_mask = batch['segmentation_mask'].to(device)
        instance_mask = batch['instance_mask'].to(device)
        intrinsics = batch['intrinsics'].to(device)
        extrinsics = batch['extrinsics'].to(device)

        batch_input = {
            'image': drone_images,
            'intrinsics': intrinsics,
            'extrinsics': extrinsics,
            'satellite_image': satellite_image,
        }

        # 前向传播 - 使用自动混合精度
        with autocast(device_type='cuda', enabled=use_amp):
            output = model(batch_input)
            masks = output['masks']  # (b, num_queries, H, W)
            class_logits = output['class_logits']  # (b, num_queries, num_classes+1)

        if masks.shape[2:] != segmentation_mask.shape[1:]:
            segmentation_mask = F.interpolate(
                segmentation_mask.unsqueeze(1).float(),
                size=masks.shape[2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)
            instance_mask = F.interpolate(
                instance_mask.unsqueeze(1).float(),
                size=masks.shape[2:],
                mode='nearest'
            ).squeeze(1).long()

        # 计算Mask2Former损失：实例感知掩码损失 + 类别损失
        mask_loss, all_matches = compute_instance_aware_loss(masks, instance_mask)

        # 类别损失的形状修正，基于query-instance匹配结果
        b, num_q, num_cls = class_logits.shape
        class_logits_flat = class_logits.reshape(b * num_q, num_cls)

        # 根据匹配信息构建类别标签
        class_targets = []
        for batch_idx, match_info in enumerate(all_matches):
            matched_queries = match_info.get('matched_queries', set())
            num_queries = match_info.get('num_queries', num_q)

            for q_idx in range(num_queries):
                if q_idx in matched_queries:
                    class_targets.append(1)
                else:
                    class_targets.append(0)

        class_targets = torch.tensor(class_targets, dtype=torch.long, device=device)

        if len(class_targets) != class_logits_flat.shape[0]:
            class_label = (segmentation_mask.sum(dim=[1, 2]) > 0).long()
            class_targets = class_label.unsqueeze(1).expand(-1, num_q).reshape(-1).to(device)

        class_loss = F.cross_entropy(class_logits_flat, class_targets)

        loss = mask_loss + class_loss
        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({'loss': total_loss / num_batches})

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description='S-CVT Attention Fusion 训练')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--batch_size', type=int, default=1, help='批大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--device', type=str, default=None, help='设备')
    parser.add_argument('--resume', type=str, default=None, help='从检查点恢复')

    # 稀疏多视角注意力参数
    parser.add_argument('--use-sparse', action='store_true', default=True,
                        help='使用稀疏多视角注意力（默认True）')
    parser.add_argument('--no-sparse', dest='use_sparse', action='store_false',
                        help='禁用稀疏注意力，使用标准注意力')
    parser.add_argument('--sparse-ratio', type=float, default=0.05,
                        help='稀疏比例：选择top-k%的keys，默认0.05（5%）')

    # 分布式训练参数
    parser.add_argument('--dist-url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--world-size', default=None, type=int, help='number of distributed processes')
    parser.add_argument('--rank', default=0, type=int, help='number identifying process within a process group')
    parser.add_argument('--local-rank', default=0, type=int, help='local rank')

    args = parser.parse_args()

    # 初始化分布式训练
    init_distributed_mode(args)

    config = Config()

    # 覆盖命令行参数
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.device is not None:
        config.device = args.device

    # 分布式训练时调整设备设置
    if args.distributed:
        config.device = f"cuda:{args.gpu}"

    # 创建输出目录（仅主进程）
    if args.rank == 0 or not args.distributed:
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)

    logger.info(f"Config:")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Epochs: {config.num_epochs}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Sparse Attention: {args.use_sparse} (ratio={args.sparse_ratio})")
    if args.distributed:
        logger.info(f"  Distributed training enabled")
        logger.info(f"  World size: {args.world_size}, Rank: {args.rank}")

    # 创建数据加载器
    logger.info("Loading datasets...")

    # 自动按照8:2比例划分训练和验证集
    if config.train_scene_ids is None and config.val_scene_ids is None:
        # 自动加载所有场景并按8:2划分
        drone_root = Path(config.drone_data_root)
        all_scenes = sorted([d.name for d in drone_root.iterdir() if d.is_dir()])

        # 按8:2比例划分
        split_idx = int(len(all_scenes) * 0.8)
        config.train_scene_ids = all_scenes[:split_idx]
        config.val_scene_ids = all_scenes[split_idx:]

        logger.info(f"Auto-split scenes: {len(config.train_scene_ids)} train, {len(config.val_scene_ids)} val")

    train_dataset = SCVTAttentionFusionDataset(
        drone_data_root=config.drone_data_root,
        satellite_data_root=config.satellite_data_root,
        scene_ids=config.train_scene_ids,
        num_sample_images=config.num_sample_images,
        drone_image_size=(config.image_height, config.image_width),
        satellite_image_size=(config.image_height, config.image_width),
        augment=True,
        normalize=True,
    )

    val_dataset = SCVTAttentionFusionDataset(
        drone_data_root=config.drone_data_root,
        satellite_data_root=config.satellite_data_root,
        scene_ids=config.val_scene_ids,
        num_sample_images=config.num_sample_images,
        drone_image_size=(config.image_height, config.image_width),
        satellite_image_size=(config.image_height, config.image_width),
        augment=False,
        normalize=True,
    )

    # 分布式采样
    if args.distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=False
        )
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=2,  # 优化：从config.num_workers(4)改为2，减少worker缓冲显存
        pin_memory=True,  # 优化：启用页锁定内存，加快GPU数据传输
        prefetch_factor=1,  # 优化：每个worker只预加载1个batch而非2个
        collate_fn=custom_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=2,  # 优化：从config.num_workers(4)改为2，减少worker缓冲显存
        pin_memory=True,  # 优化：启用页锁定内存，加快GPU数据传输
        prefetch_factor=1,  # 优化：每个worker只预加载1个batch而非2个
        collate_fn=custom_collate_fn,
    )

    logger.info(f"Train set: {len(train_dataset)} scenes")
    logger.info(f"Val set: {len(val_dataset)} scenes")

    # 创建模型
    logger.info("Creating model...")
    model = create_model(config, use_sparse=args.use_sparse, sparse_ratio=args.sparse_ratio)

    model = model.to(config.device)

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Using {config.num_gpus} GPU(s)")
    logger.info(f"Num sample images per scene: {config.num_sample_images}")

    # 启用激活检查点进行显存优化（在FSDP/DDP包装之前！）
    logger.info("Enabling aggressive activation checkpointing for memory optimization...")
    for module in model.modules():
        if hasattr(module, 'gradient_checkpointing'):
            module.gradient_checkpointing = True

    # 对backbone和编码器层进行更激进的检查点
    backbone_module = model.drone_encoder.backbone if hasattr(model, 'drone_encoder') else None
    if backbone_module is not None:
        # 对ResNet的每个残差块启用检查点
        for layer in [backbone_module.layer1, backbone_module.layer2, backbone_module.layer3, backbone_module.layer4]:
            for block in layer:
                block.gradient_checkpointing = True

    # 分布式数据并行包装 - 使用 FSDP 或 DDP
    if args.distributed:
        if config.use_fsdp:
            logger.info("Using Fully Sharded Data Parallel (FSDP) for multi-GPU training")

            # FSDP 配置
            from torch.distributed.fsdp import ShardingStrategy

            sharding_strategy_map = {
                "FULL_SHARD": ShardingStrategy.FULL_SHARD,
                "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
                "NO_SHARD": ShardingStrategy.NO_SHARD,
            }

            # 混合精度策略
            if config.use_mixed_precision:
                from torch.distributed.fsdp import MixedPrecision
                mp_policy = MixedPrecision(
                    param_dtype=torch.float16,
                    reduce_dtype=torch.float16,
                    buffer_dtype=torch.float16,
                )
            else:
                mp_policy = None

            # CPU 卸载配置
            cpu_offload = CPUOffload(offload_params=config.use_cpu_offload) if config.use_cpu_offload else None

            # 配置自动分片策略（修复：size_based_auto_wrap_policy需要参数）
            auto_wrap_policy = partial(
                size_based_auto_wrap_policy,
                min_num_params=int(1e5)  # 100K参数以上的模块自动分片
            )

            # 应用 FSDP 包装（使用完整的类名来避免作用域问题）
            model = FullyShardedDataParallel(
                model,
                auto_wrap_policy=auto_wrap_policy,
                mixed_precision=mp_policy,
                cpu_offload=cpu_offload,
                sharding_strategy=sharding_strategy_map.get(config.sharding_strategy, ShardingStrategy.FULL_SHARD),
                device_id=args.gpu,
            )

            logger.info(f"FSDP configuration:")
            logger.info(f"  Sharding strategy: {config.sharding_strategy}")
            logger.info(f"  Mixed precision: {config.use_mixed_precision}")
            logger.info(f"  CPU offload: {config.use_cpu_offload}")
        else:
            logger.info("Using DistributedDataParallel (DDP) for multi-GPU training")
            model = DDP(
                model,
                device_ids=[args.gpu],
                output_device=args.gpu,
                find_unused_parameters=True
            )
    else:
        logger.info("Single GPU training")

    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    # 学习率调度器
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return epoch / config.warmup_epochs
        else:
            # 使用 0.5 * (1 + cos)确保学习率始终非负 [0.5, 1.0]
            progress = (epoch - config.warmup_epochs) / (config.num_epochs - config.warmup_epochs)
            return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 恢复检查点
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=config.device)
        # 处理FSDP/DDP模型的权重加载
        if args.distributed:
            if config.use_fsdp:
                # FSDP: 使用 load_sharded_state_dict 或直接加载（需要转换）
                # 简单方法：加载到原始模型，然后由FSDP重新分片
                state_dict = checkpoint['model']
                # 移除 'module.' 前缀（如果存在）
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                model.load_state_dict(state_dict, strict=False)
            else:
                # DDP: 加载 module. 前缀的状态字典
                model.module.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint['model'])

        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"Resumed from epoch {start_epoch}")

    # 训练循环
    best_val_loss = float('inf')

    for epoch in range(start_epoch, config.num_epochs):
        # 分布式训练时设置epoch用于采样器
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)
            val_loader.sampler.set_epoch(epoch)

        logger.info(f"\nEpoch {epoch + 1}/{config.num_epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, config.device, config, scaler=None)
        val_loss = validate(model, val_loader, config.device, config)

        logger.info(f"Train loss: {train_loss:.6f}")
        logger.info(f"Val loss: {val_loss:.6f}")
        logger.info(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        # 更新学习率
        scheduler.step()

        # 保存检查点（仅主进程）
        if args.rank == 0 or not args.distributed:
            if (epoch + 1) % config.save_interval == 0 or val_loss < best_val_loss:
                checkpoint_path = Path(config.checkpoint_dir) / f"epoch_{epoch + 1:03d}.pth"

                # 获取模型状态字典（处理FSDP/DDP包装）
                if config.use_fsdp:
                    # FSDP: 只在 rank 0 保存分片状态字典
                    # 不需要 full_state_dict_config，直接保存即可
                    state_dict = model.state_dict()
                elif args.distributed:
                    # DDP: 使用 module 访问原始模型
                    state_dict = model.module.state_dict()
                else:
                    # 单GPU: 直接获取
                    state_dict = model.state_dict()

                torch.save({
                    'epoch': epoch,
                    'model': state_dict,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'config': config.__dict__,
                }, checkpoint_path)
                logger.info(f"Saved checkpoint: {checkpoint_path}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_checkpoint_path = Path(config.checkpoint_dir) / "best_model.pth"
                    torch.save({
                        'epoch': epoch,
                        'model': state_dict,
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'train_loss': train_loss,
                        'val_loss': val_loss,
                        'config': config.__dict__,
                    }, best_checkpoint_path)
                    logger.info(f"Saved best model: {best_checkpoint_path}")

    logger.info("Training complete!")

    # 清理分布式训练
    if args.distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
