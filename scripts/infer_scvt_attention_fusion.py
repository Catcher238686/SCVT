#!/usr/bin/env python3
"""
S-CVT Attention Fusion 推理脚本

用于加载训练好的模型，执行推理，可视化结果并计算评价指标
"""

import os
import sys
from pathlib import Path
import logging
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from torchmetrics import JaccardIndex, Precision, Recall, F1Score
from torchmetrics.detection import MeanAveragePrecision

# 添加项目路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.trainers.scvt_trainer import SCVTTrainer
from src.utils.config import load_config
from src.models.model_factory import create_scvt_model
from src.data.scvt_attention_fusion_dataset import SCVTAttentionFusionDataset, custom_collate_fn
from torch.utils.data import DataLoader

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 定义设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(checkpoint_path, config, use_sparse=True, sparse_ratio=0.2):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 模型检查点路径
        config: 配置字典
        use_sparse: 是否使用稀疏注意力
        sparse_ratio: 稀疏注意力比例
        
    Returns:
        加载好的模型
    """
    logger.info(f"加载模型: {checkpoint_path}")
    
    # 创建模型
    model = create_scvt_model(
        config,
        use_sparse=use_sparse,
        sparse_ratio=sparse_ratio
    )
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 处理分布式训练保存的模型
    state_dict = checkpoint['model']
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    logger.info("模型加载完成")
    return model

def get_data_loader(config, scene_ids=None):
    """
    获取数据加载器
    
    Args:
        config: 配置字典
        scene_ids: 要推理的场景ID列表
        
    Returns:
        数据加载器
    """
    logger.info("初始化数据加载器...")
    
    # 确定数据路径（优先使用测试数据路径，如果没有则使用默认路径）
    drone_data_root = config['data'].get('drone_data_root_test', config['data']['drone_data_root'])
    satellite_data_root = config['data'].get('satellite_data_root_test', config['data']['satellite_data_root'])
    
    # 创建数据集
    dataset = SCVTAttentionFusionDataset(
        drone_data_root=drone_data_root,
        satellite_data_root=satellite_data_root,
        scene_ids=scene_ids,
        num_sample_images=config['data']['num_sample_images'],
        drone_image_size=config['data']['drone_image_size'],
        satellite_image_size=config['data']['satellite_image_size'],
        augment=False,  # 推理时禁用数据增强
        normalize=True
    )
    
    # 创建数据加载器
    data_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory'],
        collate_fn=custom_collate_fn
    )
    
    logger.info(f"数据加载器初始化完成，共 {len(dataset)} 个场景")
    return data_loader

def infer(model, batch):
    """
    执行模型推理
    
    Args:
        model: 加载好的模型
        batch: 输入数据批次
        
    Returns:
        模型输出
    """
    with torch.no_grad():
        # 将数据移动到设备
        batch_input = {
            'image': batch['drone_images'].to(device),
            'intrinsics': batch['intrinsics'].to(device),
            'extrinsics': batch['extrinsics'].to(device),
            'satellite_image': batch['satellite_image'].to(device),
        }
        
        # 执行推理
        output = model(batch_input)
    
    return output

def visualize_results(batch, output, save_path):
    """
    可视化推理结果

    Args:
        batch: 输入数据批次
        output: 模型输出
        save_path: 结果保存路径
    """
    # 获取数据
    satellite_image = batch['satellite_image'][0].cpu()  # (3, H, W)
    segmentation_mask = batch['segmentation_mask'][0].cpu()  # (H, W)

    # 从模型输出中提取 masks 和 class_logits
    masks = output['masks'][0].cpu()  # (num_queries, H, W)
    class_logits = output['class_logits'][0].cpu()  # (num_queries, num_classes+1)

    # 调整 segmentation_mask 到 masks 的尺寸（解决尺寸不匹配问题）
    target_size = masks.shape[1:]  # (H_mask, W_mask)
    if segmentation_mask.shape != target_size:
        segmentation_mask = F.interpolate(
            segmentation_mask.unsqueeze(0).unsqueeze(0),
            size=target_size,
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)

    # 1. 先对 Class Logits 做 Softmax 得到概率
    class_probs = F.softmax(class_logits, dim=-1)
    pred_classes = class_probs.argmax(dim=1)
    class_scores = class_probs.max(dim=1)[0] # 获取置信度

    # 2. 对 Mask Logits 做 Sigmoid 得到概率
    mask_probs = torch.sigmoid(masks)

    # 生成最终预测掩码
    pred_mask = torch.zeros_like(segmentation_mask)

    for i in range(masks.shape[0]):
        # 只有当预测为前景(1) 且 置信度足够高(例如 >0.5) 时才融合
        if pred_classes[i] == 1 and class_scores[i] > 0.5:
            # 使用 max 融合概率
            pred_mask = torch.max(pred_mask, mask_probs[i])

    # 最终二值化 (概率 > 0.5)
    pred_mask = (pred_mask > 0.5).float()
    
    # 将图像转换为可视化格式
    def tensor_to_image(tensor):
        """将张量转换为PIL图像"""
        if tensor.dim() == 3:
            tensor = tensor.permute(1, 2, 0)  # (C, H, W) -> (H, W, C)
        tensor = tensor.numpy()
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor
    
    # 反标准化
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    satellite_image = satellite_image * std[:, None, None] + mean[:, None, None]
    satellite_image = torch.clamp(satellite_image, 0, 1)
    
    # 创建可视化图像
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 卫星图像
    axes[0].imshow(tensor_to_image(satellite_image))
    axes[0].set_title('Satellite Image')
    axes[0].axis('off')
    
    # 真实分割掩码
    axes[1].imshow(segmentation_mask.numpy(), cmap='gray')
    axes[1].set_title('Ground Truth Segmentation')
    axes[1].axis('off')
    
    # 预测分割掩码
    axes[2].imshow(pred_mask.numpy(), cmap='gray')
    axes[2].set_title('Predicted Segmentation')
    axes[2].axis('off')
    
    # 添加场景ID
    scene_id = batch['scene_id'][0]
    plt.suptitle(f'Scene ID: {scene_id}', fontsize=16)
    
    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def compute_metrics(output, batch):
    """
    计算评价指标

    Args:
        output: 模型输出
        batch: 输入数据批次

    Returns:
        评价指标字典
    """
    # 获取数据
    segmentation_mask = batch['segmentation_mask'][0].cpu()  # (H, W)

    # 处理模型输出
    masks = output['masks'][0].cpu()  # (num_queries, H, W)
    class_logits = output['class_logits'][0].cpu()  # (num_queries, num_classes+1)

    # 调整 segmentation_mask 到 masks 的尺寸（解决尺寸不匹配问题）
    # masks shape: (num_queries, H_mask, W_mask)
    # segmentation_mask shape: (H_seg, W_seg)
    target_size = masks.shape[1:]  # (H_mask, W_mask)
    if segmentation_mask.shape != target_size:
        segmentation_mask = F.interpolate(
            segmentation_mask.unsqueeze(0).unsqueeze(0),  # (1, 1, H_seg, W_seg)
            size=target_size,                             # (H_mask, W_mask)
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)  # (H_mask, W_mask)

    # 获取预测类别
    pred_classes = class_logits.argmax(dim=1)  # (num_queries,)

    # 生成最终预测掩码（只保留前景）
    pred_mask = torch.zeros_like(segmentation_mask)
    for i in range(masks.shape[0]):
        if pred_classes[i] == 1:  # 前景
            pred_mask = torch.max(pred_mask, masks[i])
    
    # 二值化掩码
    pred_mask = (pred_mask > 0.5).float()
    gt_mask = (segmentation_mask > 0.5).float()
    
    # 计算像素级指标（在CPU上计算）
    jaccard = JaccardIndex(task="binary")
    precision = Precision(task="binary")
    recall = Recall(task="binary")
    f1 = F1Score(task="binary")
    
    iou = jaccard(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0)).item()
    prec = precision(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0)).item()
    rec = recall(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0)).item()
    f1_score = f1(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0)).item()
    
    # 计算实例级指标（简化版）
    # 这里只计算基本的实例IoU，更复杂的实例分割指标需要额外处理
    
    metrics = {
        'IoU': iou,
        'Precision': prec,
        'Recall': rec,
        'F1': f1_score
    }
    
    return metrics

def save_results(metrics, output_dir, scene_id):
    """
    保存推理结果
    
    Args:
        metrics: 评价指标字典
        output_dir: 输出目录
        scene_id: 场景ID
    """
    # 保存指标到文件
    metrics_file = output_dir / f"metrics_{scene_id}.txt"
    with open(metrics_file, 'w') as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value:.6f}\n")
    
    logger.info(f"场景 {scene_id} 的指标已保存到 {metrics_file}")

def main():
    """
    主函数
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='S-CVT Attention Fusion 推理')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')
    parser.add_argument('--config', type=str, default='default.yaml',
                        help='配置文件路径，相对于configs目录')
    parser.add_argument('--output-dir', type=str, default='infer_results',
                        help='推理结果输出目录')
    parser.add_argument('--scene-ids', type=str, nargs='+', default=None,
                        help='要推理的场景ID列表，默认为所有场景')
    parser.add_argument('--use-sparse', action='store_true', default=True,
                        help='使用稀疏多视角注意力')
    parser.add_argument('--no-sparse', dest='use_sparse', action='store_false',
                        help='禁用稀疏注意力')
    parser.add_argument('--sparse-ratio', type=float, default=0.2,
                        help='稀疏比例，默认0.2（20%）')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    model = load_model(
        args.checkpoint,
        config,
        use_sparse=args.use_sparse,
        sparse_ratio=args.sparse_ratio
    )
    
    # 获取数据加载器
    data_loader = get_data_loader(config, args.scene_ids)
    
    # 初始化全局指标
    all_metrics = {
        'IoU': [],
        'Precision': [],
        'Recall': [],
        'F1': []
    }
    
    # 执行推理
    logger.info("开始推理...")
    for batch_idx, batch in enumerate(data_loader):
        scene_id = batch['scene_id'][0]
        logger.info(f"处理场景 {scene_id} ({batch_idx+1}/{len(data_loader)})")
        
        # 执行推理
        output = infer(model, batch)
        
        # 计算指标
        metrics = compute_metrics(output, batch)
        
        # 可视化结果
        vis_path = output_dir / f"{scene_id}_result.png"
        visualize_results(batch, output, vis_path)
        
        # 保存结果
        save_results(metrics, output_dir, scene_id)
        
        # 累积全局指标
        for key, value in metrics.items():
            all_metrics[key].append(value)
    
    # 计算平均指标
    avg_metrics = {}
    for key, values in all_metrics.items():
        avg_metrics[f'Avg_{key}'] = sum(values) / len(values)
    
    # 保存平均指标
    avg_metrics_file = output_dir / "average_metrics.txt"
    with open(avg_metrics_file, 'w') as f:
        for key, value in avg_metrics.items():
            f.write(f"{key}: {value:.6f}\n")
    
    logger.info("推理完成!")
    logger.info("平均指标:")
    for key, value in avg_metrics.items():
        logger.info(f"  {key}: {value:.6f}")
    
    logger.info(f"推理结果已保存到 {output_dir}")

if __name__ == '__main__':
    main()
