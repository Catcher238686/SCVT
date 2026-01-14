"""
模型工厂模块

负责创建和配置各种模型组件
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Optional

from .scvt_attention_fusion_sparse import SCVTAttentionFusion


class ResNetBackbone(nn.Module):
    """ResNet50骨干网络，用于特征提取"""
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
            (1, 512, 64, 64),      # layer2
            (1, 1024, 32, 32),     # layer3
            (1, 2048, 16, 16),     # layer4
        ]

    def forward(self, x):
        """前向传播，提取多层特征"""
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


class SatelliteEncoder(nn.Module):
    """卫星图像编码器 - 提取空间特征图"""
    def __init__(self, pretrained=True, output_dim=2048):
        super().__init__()
        if pretrained:
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            resnet = models.resnet50(weights=None)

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


def create_resnet_backbone(pretrained: bool = True) -> ResNetBackbone:
    """创建ResNet50骨干网络实例"""
    if pretrained:
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        resnet = models.resnet50(weights=None)
    return ResNetBackbone(resnet)

def create_satellite_encoder(pretrained: bool = True, output_dim: int = 2048) -> SatelliteEncoder:
    """创建卫星图像编码器实例"""
    return SatelliteEncoder(pretrained=pretrained, output_dim=output_dim)

def create_scvt_model(config: Dict, use_sparse: bool = True, sparse_ratio: float = 0.05) -> nn.Module:
    """
    创建S-CVT Attention Fusion模型
    
    Args:
        config: 配置字典，包含模型所有参数
        use_sparse: 是否使用稀疏注意力
        sparse_ratio: 稀疏注意力的稀疏比例
    
    Returns:
        SCVTAttentionFusion模型实例
    """
    # 创建骨干网络
    backbone = create_resnet_backbone(pretrained=True)
    
    # 配置跨视角注意力
    cross_view_config = {
        'image_height': config['data']['drone_image_size'][0],
        'image_width': config['data']['drone_image_size'][1],
        'qkv_bias': config['model']['cross_view']['qkv_bias'],
        'heads': config['model']['cross_view']['heads'],
        'dim_head': config['model']['cross_view']['dim_head'],
        'skip': config['model']['cross_view']['skip'],
    }
    
    # 配置BEV嵌入
    bev_embedding_config = {
        'sigma': config['model']['bev']['sigma'],
        'bev_height': config['model']['bev']['bev_height'],
        'bev_width': config['model']['bev']['bev_width'],
        'h_meters': config['model']['bev']['h_meters'],
        'w_meters': config['model']['bev']['w_meters'],
        'offset': config['model']['bev']['offset'],
        'decoder_blocks': config['model']['bev']['decoder_blocks'],
    }
    
    # 创建卫星编码器
    sat_encoder = create_satellite_encoder(
        pretrained=True,
        output_dim=config['model']['fusion']['sat_dim']
    )

    # 配置融合参数 - 使用改进的融合模块
    # ✅ 新增：支持改进型融合（如果配置中指定）
    use_improved_fusion = False
    if 'improved_fusion' in config and config['improved_fusion'].get('type') == 'improved_bev_satellite':
        use_improved_fusion = True

    if use_improved_fusion:
        # 使用改进的融合模块
        fusion_config = {
            'bev_dim': config['improved_fusion']['bev_dim'],
            'fusion_dim': config['improved_fusion']['bev_dim'],
            'sat_dim': config['improved_fusion']['sat_dim'],
            'output_dim': config['improved_fusion']['output_dim'],
            'fusion_resolution': config['improved_fusion']['fusion_resolution'],
            'output_size': config['improved_fusion']['output_size'],
            'num_heads': config['improved_fusion']['num_heads'],
            # 空间映射配置
            'bev_size': config['model']['bev']['bev_height'],
            'bev_h_meters': config['spatial_mapping']['bev']['h_meters'],
            'bev_w_meters': config['spatial_mapping']['bev']['w_meters'],
            'sat_h_meters': config['spatial_mapping']['satellite']['h_meters'],
            'sat_w_meters': config['spatial_mapping']['satellite']['w_meters'],
            'sat_size': config['data']['satellite_image_size'][0],
            'center_offset': config['spatial_mapping']['satellite_roi_in_bev']['center_offset'],
        }
    else:
        # 使用原始融合模块（保持向后兼容）
        fusion_config = {
            'sat_dim': config['model']['fusion']['sat_dim'],
            'fusion_dim': config['model']['fusion']['fusion_dim'],
        }

    # 创建模型 - 输出分辨率为卫星图像分辨率
    model = SCVTAttentionFusion(
        backbone=backbone,
        cross_view=cross_view_config,
        bev_embedding=bev_embedding_config,
        sat_encoder=sat_encoder,
        fusion_config=fusion_config,
        num_classes=config['model']['num_classes'],
        dim=config['model']['model_dim'],
        middle=[2, 2, 2, 2],
        scale=1.0,
        output_size=tuple(config['data']['satellite_image_size']),  # 卫星分辨率
        use_sparse=use_sparse,
        sparse_ratio=sparse_ratio,
        # 优化参数：减小Mask2Former容量
        mask2former_hidden_dim=config['model']['mask2former']['hidden_dim'],
        mask2former_num_layers=config['model']['mask2former']['num_layers'],
        use_improved_fusion=use_improved_fusion,  # 传递融合方式
    )

    return model

