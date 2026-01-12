"""
数据加载器工具

包含数据加载器创建函数
"""

from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader


def create_dataloaders(
    train_dataset, 
    val_dataset,
    batch_size: int = 4,
    num_workers: int = 4,
    collate_fn=None,
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证数据加载器

    Args:
        train_dataset: 训练数据集实例
        val_dataset: 验证数据集实例
        batch_size: 批大小
        num_workers: 数据加载工作线程数
        collate_fn: 自定义collate函数，默认None

    Returns:
        (train_loader, val_loader)
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader

