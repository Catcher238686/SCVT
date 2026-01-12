"""
融合模块和分割头

包含SatelliteFusion和Mask2FormerHead类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class SatelliteFusion(nn.Module):
    """
    卫星图像融合模块

    简单的卫星-BEV融合，通过特征相加或拼接
    """
    def __init__(
        self,
        bev_dim: int,
        sat_dim: int,
        output_dim: int,
    ):
        super().__init__()

        # 特征维度对齐
        self.bev_proj = nn.Conv2d(bev_dim, output_dim, 1)
        self.sat_proj = nn.Conv2d(sat_dim, output_dim, 1)

        # 融合
        self.fusion = nn.Sequential(
            nn.Conv2d(output_dim * 2, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, bev_feat, sat_feat):
        """融合BEV和卫星特征"""
        bev_proj = self.bev_proj(bev_feat)
        sat_proj = self.sat_proj(sat_feat)

        # 确保分辨率一致
        if bev_proj.shape[-2:] != sat_proj.shape[-2:]:
            sat_proj = F.interpolate(
                sat_proj,
                size=bev_proj.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        fused = torch.cat([bev_proj, sat_proj], dim=1)
        return self.fusion(fused)


class Mask2FormerHead(nn.Module):
    """
    Mask2Former分割头

    用于实例分割的Transformer-based分割头
    支持可配置的输出分辨率
    """
    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        hidden_dim: int = 256,
        num_queries: int = 50,  # 减少从 100 到 50，以减少内存占用
        num_transformer_layers: int = 9,
        output_size: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()

        self.output_size = output_size
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # 输入特征投影
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.GroupNorm(32, hidden_dim),
            nn.ReLU(inplace=True)
        )

        # 学习的查询嵌入
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Transformer解码器 - 使用较小的hidden_dim以节省显存
        transformer_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=4,  # 减少头数从8到4
            dim_feedforward=1024,  # 减少FFN维度从2048到1024
            dropout=0.1,
            activation='relu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            transformer_layer,
            num_layers=num_transformer_layers
        )

        # 掩码预测头 - 设计用于处理decoder输出生成的特征图
        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, 1)
        )

        # 简单的线性层用于mask预测
        self.simple_mask_layer = nn.Conv2d(hidden_dim, 1, kernel_size=1)

        # 类别预测头
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)  # +1 for background

    def forward(self, x):
        """
        Args:
            x: (b, in_channels, H, W)

        Returns:
            dict with keys:
                - 'masks': (b, num_queries, H, W) 实例掩码
                - 'class_logits': (b, num_queries, num_classes+1) 类别预测
        """
        b, c, h, w = x.shape

        # 投影输入特征
        x_proj = self.input_proj(x)  # (b, hidden_dim, H, W)

        # 展平特征为序列
        features_flat = x_proj.flatten(2).transpose(1, 2)  # (b, H*W, hidden_dim)

        # 准备查询
        query_embed = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)  # (b, num_queries, hidden_dim)

        # TransformerDecoder with batch_first=True期望输入格式：(batch, seq_len, hidden_dim)
        # tgt: (b, num_queries, hidden_dim)
        # memory: (b, H*W, hidden_dim)

        # Transformer解码
        decoder_output = self.transformer_decoder(
            query_embed,
            features_flat,
        )  # (b, num_queries, hidden_dim)

        # 类别预测
        class_logits = self.class_head(decoder_output)  # (b, num_queries, num_classes+1)

        # 掩码预测 - 正确的Mask2Former设计
        # decoder_output: (b, num_queries, hidden_dim)
        # x_proj: (b, hidden_dim, h, w)

        masks = []
        for i in range(self.num_queries):
            query_vec = decoder_output[:, i]  # (b, hidden_dim)

            # 方法：使用query向量作为权重来指导特征的融合
            # 1. 将query_vec扩展到空间维度: (b, hidden_dim, 1, 1)
            query_spatial = query_vec.unsqueeze(-1).unsqueeze(-1)  # (b, hidden_dim, 1, 1)

            # 2. 与特征图相乘（广播）生成加权特征: (b, hidden_dim, h, w)
            weighted_feat = x_proj * query_spatial  # (b, hidden_dim, h, w)

            # 3. 使用mask_head处理加权特征
            mask = self.mask_head(weighted_feat)  # (b, 1, h, w)
            masks.append(mask)

        masks = torch.cat(masks, dim=1)  # (b, num_queries, h, w)

        # 如果指定了输出分辨率，进行上采样
        if self.output_size is not None:
            masks = F.interpolate(
                masks,
                size=self.output_size,
                mode='bilinear',
                align_corners=False
            )

        return {
            'masks': masks,
            'class_logits': class_logits,
        }
