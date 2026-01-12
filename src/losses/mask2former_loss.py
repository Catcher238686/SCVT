"""
Mask2Former损失函数模块

实现实例感知的损失计算，用于Mask2Former架构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Dict


def compute_dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """
    计算Dice损失
    
    Args:
        logits: 模型输出的logits (b, num_classes, H, W)
        targets: 目标分割掩码 (b, H, W)
        num_classes: 类别数量
    
    Returns:
        Dice损失值
    """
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


def compute_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    计算交叉熵损失
    
    Args:
        logits: 模型输出的logits (b, num_classes, H, W)
        targets: 目标分割掩码 (b, H, W)
    
    Returns:
        交叉熵损失值
    """
    return F.cross_entropy(logits, targets.long(), reduction='mean')


def compute_combined_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """
    组合Dice和交叉熵损失
    
    Args:
        logits: 模型输出的logits (b, num_classes, H, W)
        targets: 目标分割掩码 (b, H, W)
        alpha: Dice损失的权重
    
    Returns:
        组合损失值
    """
    dice_loss = compute_dice_loss(logits, targets)
    ce_loss = compute_ce_loss(logits, targets)
    return alpha * dice_loss + (1 - alpha) * ce_loss


def compute_mask_loss(masks: torch.Tensor, targets: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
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


def compute_instance_aware_loss(
    masks: torch.Tensor, 
    instance_mask: torch.Tensor, 
    alpha: float = 0.5
) -> Tuple[torch.Tensor, List[Dict]]:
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
