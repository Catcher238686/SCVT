"""
S-CVT Attention Fusion 训练器类

整合数据加载、模型训练、验证、检查点管理等功能
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from functools import partial

from src.utils.distributed import is_main_process
from src.models.model_factory import create_scvt_model
from src.losses.mask2former_loss import compute_instance_aware_loss
from src.data.scvt_attention_fusion_dataset import SCVTAttentionFusionDataset, custom_collate_fn

logger = logging.getLogger(__name__)


class SCVTTrainer:
    """
    S-CVT Attention Fusion 训练器
    
    负责模型的训练、验证和检查点管理
    """
    
    def __init__(self, config: Dict):
        """
        初始化训练器
        
        Args:
            config: 配置字典，包含所有训练参数
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.best_val_loss = float('inf')
        
        # 初始化组件
        self._init_data_loaders()
        self._init_model()
        self._init_optimizer()
        self._init_scheduler()
        
    def _init_data_loaders(self):
        """初始化数据加载器"""
        logger.info("初始化数据加载器...")
        
        # 获取数据配置
        data_config = self.config['data']
        training_config = self.config['training']
        
        # 自动划分训练和验证场景
        if data_config['train_scene_ids'] is None and data_config['val_scene_ids'] is None:
            drone_root = Path(data_config['drone_data_root'])
            all_scenes = sorted([d.name for d in drone_root.iterdir() if d.is_dir()])
            
            split_idx = int(len(all_scenes) * 0.8)
            data_config['train_scene_ids'] = all_scenes[:split_idx]
            data_config['val_scene_ids'] = all_scenes[split_idx:]
            
            logger.info(f"自动划分场景: {len(data_config['train_scene_ids'])} 训练, {len(data_config['val_scene_ids'])} 验证")

        # 创建训练数据集
        self.train_dataset = SCVTAttentionFusionDataset(
            drone_data_root=data_config['drone_data_root'],
            satellite_data_root=data_config['satellite_data_root'],
            scene_ids=data_config['train_scene_ids'],
            num_sample_images=data_config['num_sample_images'],
            drone_image_size=data_config['drone_image_size'],
            satellite_image_size=data_config['satellite_image_size'],
            augment=True,
            normalize=True,
            augmentation_config=data_config.get('augmentation', {}),
        )

        # 创建验证数据集
        self.val_dataset = SCVTAttentionFusionDataset(
            drone_data_root=data_config['drone_data_root'],
            satellite_data_root=data_config['satellite_data_root'],
            scene_ids=data_config['val_scene_ids'],
            num_sample_images=data_config['num_sample_images'],
            drone_image_size=data_config['drone_image_size'],
            satellite_image_size=data_config['satellite_image_size'],
            augment=False,
            normalize=True,
            augmentation_config=data_config.get('augmentation', {}),
        )
        
        # 创建分布式采样器（如果需要）
        self.use_distributed = training_config['distributed']['use_ddp'] or training_config['distributed']['use_fsdp']
        
        if self.use_distributed:
            self.train_sampler = DistributedSampler(
                self.train_dataset,
                shuffle=True
            )
            self.val_sampler = DistributedSampler(
                self.val_dataset,
                shuffle=False
            )
        else:
            self.train_sampler = None
            self.val_sampler = None
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=training_config['batch_size'],
            sampler=self.train_sampler,
            shuffle=(self.train_sampler is None),
            num_workers=data_config['num_workers'],
            pin_memory=data_config['pin_memory'],
            prefetch_factor=data_config['prefetch_factor'],
            collate_fn=custom_collate_fn,
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=training_config['batch_size'],
            sampler=self.val_sampler,
            shuffle=False,
            num_workers=data_config['num_workers'],
            pin_memory=data_config['pin_memory'],
            prefetch_factor=data_config['prefetch_factor'],
            collate_fn=custom_collate_fn,
        )
        
        logger.info(f"训练集: {len(self.train_dataset)} 场景")
        logger.info(f"验证集: {len(self.val_dataset)} 场景")
    
    def _init_model(self):
        """初始化模型"""
        logger.info("创建模型...")
        
        # 获取配置
        model_config = self.config['model']
        training_config = self.config['training']
        
        # 创建模型
        self.model = create_scvt_model(
            self.config,
            use_sparse=training_config['use_sparse'],
            sparse_ratio=training_config['sparse_ratio']
        )
        
        # 移动模型到设备
        self.model = self.model.to(self.device)
        
        # 打印模型参数信息
        num_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"模型参数: {num_params:,}")
        logger.info(f"可训练参数: {trainable_params:,}")
        
        # 启用激活检查点进行显存优化
        self._enable_gradient_checkpointing()
        
        # 分布式数据并行包装
        if self.use_distributed:
            if training_config['distributed']['use_fsdp']:
                self._wrap_model_fsdp()
            else:
                self._wrap_model_ddp()
        
        # 是否使用混合精度
        self.use_mixed_precision = training_config['mixed_precision']['enabled']
    
    def _enable_gradient_checkpointing(self):
        """启用激活检查点优化显存使用"""
        logger.info("启用激活检查点进行显存优化...")
        
        for module in self.model.modules():
            if hasattr(module, 'gradient_checkpointing'):
                module.gradient_checkpointing = True
        
        # 对backbone进行更激进的检查点
        backbone_module = self.model.drone_encoder.backbone if hasattr(self.model, 'drone_encoder') else None
        if backbone_module is not None:
            for layer in [backbone_module.layer1, backbone_module.layer2, backbone_module.layer3, backbone_module.layer4]:
                for block in layer:
                    block.gradient_checkpointing = True
    
    def _wrap_model_ddp(self):
        """使用DDP包装模型"""
        logger.info("使用DistributedDataParallel (DDP) 进行多GPU训练")
        
        self.model = DDP(
            self.model,
            device_ids=[self.device],
            output_device=self.device,
            find_unused_parameters=True
        )
    
    def _wrap_model_fsdp(self):
        """使用FSDP包装模型"""
        logger.info("使用Fully Sharded Data Parallel (FSDP) 进行多GPU训练")
        
        from torch.distributed.fsdp import ShardingStrategy
        
        # 配置分片策略
        sharding_strategy_map = {
            "FULL_SHARD": ShardingStrategy.FULL_SHARD,
            "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
            "NO_SHARD": ShardingStrategy.NO_SHARD,
        }
        
        sharding_strategy = sharding_strategy_map.get(
            self.config['training']['distributed']['sharding_strategy'],
            ShardingStrategy.SHARD_GRAD_OP
        )
        
        # 配置混合精度
        if self.use_mixed_precision:
            from torch.distributed.fsdp import MixedPrecision
            mp_policy = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )
        else:
            mp_policy = None
        
        # 配置CPU卸载
        cpu_offload = CPUOffload(offload_params=self.config['training']['mixed_precision']['use_cpu_offload']) \
            if self.config['training']['mixed_precision']['use_cpu_offload'] else None
        
        # 配置自动分片策略
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=int(1e5)  # 100K参数以上的模块自动分片
        )
        
        # 包装模型
        self.model = FullyShardedDataParallel(
            self.model,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mp_policy,
            cpu_offload=cpu_offload,
            sharding_strategy=sharding_strategy,
            device_id=self.device,
        )
    
    def _init_optimizer(self):
        """初始化优化器"""
        logger.info("初始化优化器...")
        
        training_config = self.config['training']
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config['weight_decay']
        )
    
    def _init_scheduler(self):
        """初始化学习率调度器"""
        logger.info("初始化学习率调度器...")
        
        training_config = self.config['training']
        
        def lr_lambda(epoch):
            """余弦退火学习率调度，避免学习率降为0"""
            if epoch < training_config['warmup_epochs']:
                return epoch / training_config['warmup_epochs']
            else:
                progress = (epoch - training_config['warmup_epochs']) / \
                         (training_config['num_epochs'] - training_config['warmup_epochs'])
                # 调整余弦退火公式，使学习率在最后一个epoch保持在初始学习率的10%
                # 原来的公式：0.5 * (1.0 + np.cos(np.pi * progress))
                # 调整后的公式：0.1 + 0.45 * (1.0 + np.cos(np.pi * progress))
                return 0.1 + 0.45 * (1.0 + np.cos(np.pi * progress))
        
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lr_lambda
        )
    
    def train_epoch(self, epoch: int) -> float:
        """
        训练一个epoch
        
        Args:
            epoch: 当前epoch索引
        
        Returns:
            平均训练损失
        """
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        accumulation_counter = 0
        
        # 初始化混合精度scaler
        scaler = GradScaler() if self.use_mixed_precision else None
        
        # 创建进度条
        pbar = tqdm(self.train_loader, desc=f'Training Epoch {epoch+1}', ncols=100)
        
        for batch_idx, batch in enumerate(pbar):
            # 加载数据到设备
            drone_images = batch['drone_images'].to(self.device)
            satellite_image = batch['satellite_image'].to(self.device)
            segmentation_mask = batch['segmentation_mask'].to(self.device)
            instance_mask = batch['instance_mask'].to(self.device)
            intrinsics = batch['intrinsics'].to(self.device)
            extrinsics = batch['extrinsics'].to(self.device)
            
            # 构建模型输入
            batch_input = {
                'image': drone_images,
                'intrinsics': intrinsics,
                'extrinsics': extrinsics,
                'satellite_image': satellite_image,
            }
            
            # 前向传播
            with autocast(device_type='cuda', enabled=self.use_mixed_precision):
                output = self.model(batch_input)
                masks = output['masks']  # (b, num_queries, H, W)
                class_logits = output['class_logits']  # (b, num_queries, num_classes+1)
            
            # 调整掩码大小以匹配输出
            # 注意：方案B中，掩码输出在卫星空间（512×512），GT标注也是512×512
            # 只需要在特殊情况下才需要插值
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
            
            # 计算损失
            mask_loss, all_matches = compute_instance_aware_loss(masks, instance_mask)
            
            # 计算类别损失
            class_loss = self._compute_class_loss(class_logits, all_matches, segmentation_mask)
            
            total_batch_loss = mask_loss + class_loss
            
            # 梯度累积：归一化损失
            total_batch_loss = total_batch_loss / self.config['training']['gradient_accumulation_steps']
            
            # 反向传播
            if self.use_mixed_precision:
                scaler.scale(total_batch_loss).backward()
            else:
                total_batch_loss.backward()
            
            accumulation_counter += 1
            total_loss += total_batch_loss.item() * self.config['training']['gradient_accumulation_steps']
            num_batches += 1
            
            # 优化器更新
            if accumulation_counter >= self.config['training']['gradient_accumulation_steps']:
                # 梯度裁剪
                if self.use_mixed_precision:
                    scaler.unscale_(self.optimizer)
                
                if self.config['training']['gradient_clip_norm'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['gradient_clip_norm']
                    )
                
                # 更新参数
                if self.use_mixed_precision:
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    self.optimizer.step()
                
                # 清空梯度
                self.optimizer.zero_grad()
                accumulation_counter = 0
                
                # 定期清空CUDA缓存
                if (num_batches % self.config['training']['cuda_empty_cache_interval']) == 0:
                    torch.cuda.empty_cache()
            
            # 更新进度条
            pbar.set_postfix({'loss': total_loss / num_batches})
        
        return total_loss / num_batches
    
    def _compute_class_loss(self, class_logits: torch.Tensor, all_matches: List[Dict], 
                           segmentation_mask: torch.Tensor) -> torch.Tensor:
        """
        计算类别损失
        
        Args:
            class_logits: 类别预测logits (b, num_queries, num_classes+1)
            all_matches: 实例匹配信息
            segmentation_mask: 分割掩码 (b, H, W)
            
        Returns:
            类别损失值
            
        计算类别损失 - 添加类别权重以解决不平衡问题
        """
        b, num_q, num_cls = class_logits.shape
        class_logits_flat = class_logits.reshape(b * num_q, num_cls)
        
        # 根据匹配信息构建类别标签
        class_targets = []
        for batch_idx, match_info in enumerate(all_matches):
            matched_queries = match_info.get('matched_queries', set())
            num_queries = match_info.get('num_queries', num_q)
            
            for q_idx in range(num_queries):
                if q_idx in matched_queries:
                    class_targets.append(1)  # 前景（匹配到实例）
                else:
                    class_targets.append(0)  # 背景（未匹配）
        
        class_targets = torch.tensor(class_targets, dtype=torch.long, device=self.device)
        
        # 确保标签数量与logits一致
        class_weights = torch.tensor([0.1, 1.0, 1.0][:num_cls], dtype=class_logits.dtype, device=self.device)
        return F.cross_entropy(class_logits_flat, class_targets, weight=class_weights)
    
    @torch.no_grad()
    def validate(self) -> float:
        """
        验证模型
        
        Returns:
            平均验证损失
        """
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.val_loader, desc='Validating', ncols=100)
        
        for batch in pbar:
            # 加载数据到设备
            drone_images = batch['drone_images'].to(self.device)
            satellite_image = batch['satellite_image'].to(self.device)
            segmentation_mask = batch['segmentation_mask'].to(self.device)
            instance_mask = batch['instance_mask'].to(self.device)
            intrinsics = batch['intrinsics'].to(self.device)
            extrinsics = batch['extrinsics'].to(self.device)
            
            # 构建模型输入
            batch_input = {
                'image': drone_images,
                'intrinsics': intrinsics,
                'extrinsics': extrinsics,
                'satellite_image': satellite_image,
            }
            
            # 前向传播
            with autocast(device_type='cuda', enabled=self.use_mixed_precision):
                output = self.model(batch_input)
                masks = output['masks']  # (b, num_queries, H, W)
                class_logits = output['class_logits']  # (b, num_queries, num_classes+1)
            
            # 调整掩码大小
            # 方案B：掩码输出在卫星空间，与GT标注对齐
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
            
            # 计算损失
            mask_loss, all_matches = compute_instance_aware_loss(masks, instance_mask)
            class_loss = self._compute_class_loss(class_logits, all_matches, segmentation_mask)
            
            total_batch_loss = mask_loss + class_loss
            total_loss += total_batch_loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': total_loss / num_batches})
        
        return total_loss / num_batches
    
    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float, is_best: bool = False):
        """
        保存检查点
        
        Args:
            epoch: 当前epoch
            train_loss: 训练损失
            val_loss: 验证损失
            is_best: 是否为最佳模型
        """
        if not is_main_process():
            return
        
        # 确保检查点目录存在
        checkpoint_dir = Path(self.config['paths']['checkpoint_dir'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 确定检查点路径
        if is_best:
            checkpoint_path = checkpoint_dir / "best_model.pth"
        else:
            checkpoint_path = checkpoint_dir / f"epoch_{epoch + 1:03d}.pth"
        
        # 获取模型状态字典
        if self.use_distributed:
            if hasattr(self.model, 'module'):
                model_state_dict = self.model.module.state_dict()
            else:
                model_state_dict = self.model.state_dict()
        else:
            model_state_dict = self.model.state_dict()
        
        # 保存检查点
        checkpoint = {
            'epoch': epoch,
            'model': model_state_dict,
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': self.config,
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"保存检查点: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        从检查点恢复训练
        
        Args:
            checkpoint_path: 检查点文件路径
        """
        logger.info(f"从检查点恢复: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型状态
        if self.use_distributed:
            if hasattr(self.model, 'module'):
                self.model.module.load_state_dict(checkpoint['model'])
            else:
                # FSDP需要特殊处理
                state_dict = {k.replace('module.', ''): v for k, v in checkpoint['model'].items()}
                self.model.load_state_dict(state_dict, strict=False)
        else:
            self.model.load_state_dict(checkpoint['model'])
        
        # 加载优化器和调度器状态
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        
        # 加载其他状态
        start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint['val_loss']
        
        logger.info(f"恢复到epoch {start_epoch}, 最佳验证损失: {self.best_val_loss:.6f}")
        
        return start_epoch
    
    def train(self):
        """
        执行完整的训练流程
        """
        logger.info("开始训练...")
        
        # 恢复检查点（如果需要）
        start_epoch = 0
        if self.config['training']['resume'] is not None:
            start_epoch = self.load_checkpoint(self.config['training']['resume'])
        
        for epoch in range(start_epoch, self.config['training']['num_epochs']):
            # 设置分布式采样器的epoch
            if self.use_distributed:
                self.train_loader.sampler.set_epoch(epoch)
                self.val_loader.sampler.set_epoch(epoch)
            
            logger.info(f"\nEpoch {epoch + 1}/{self.config['training']['num_epochs']}")
            
            # 训练一个epoch
            train_loss = self.train_epoch(epoch)
            
            # 验证
            val_loss = self.validate()
            
            # 更新学习率
            self.scheduler.step()
            
            # 记录日志
            logger.info(f"Train loss: {train_loss:.6f}")
            logger.info(f"Val loss: {val_loss:.6f}")
            logger.info(f"Learning rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # 保存检查点
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if is_main_process():
                # 定期保存或保存最佳模型
                if (epoch + 1) % self.config['training']['save_interval'] == 0 or is_best:
                    self.save_checkpoint(epoch, train_loss, val_loss, is_best)
        
        logger.info("训练完成!")
