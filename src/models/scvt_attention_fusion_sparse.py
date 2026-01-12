"""
S-CVT Attention Fusion v1.0 with Flash Attention: 基于原始CVT的逐层注意力融合版本

核心改进：
- CrossViewAttention: 多层逐步融合各视角特征
- 学习的BEV先验初始化
- ResNet瓶颈块进行渐进式特征处理
- 支持卫星图像和无人机图像融合
- Mask2Former分割头用于实例分割
- 集成Flash Attention减少内存开销
- 自定义autograd Function用于内存高效的稀疏注意力backward
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from typing import Dict, List, Optional, Tuple

from src.models.cross_view_attention import CVTEncoder
from src.models.fusion_modules import SatelliteFusion, Mask2FormerHead


# 检查是否支持Flash Attention
has_flash_attn = hasattr(F, 'scaled_dot_product_attention')


class SCVTAttentionFusion(nn.Module):
    """
    S-CVT 注意力融合版本 v2.0 - 支持稀疏多视角注意力

    完整的跨视角变换模型，支持：
    - 多视角无人机图像
    - 卫星图像
    - 逐层稀疏注意力融合（可选）
    - Mask2Former分割头用于实例分割
    - 可配置的输出分辨率
    """

    def __init__(
        self,
        backbone,
        cross_view: dict,
        bev_embedding: dict,
        sat_encoder=None,
        fusion_config: dict = None,
        num_classes: int = 2,
        dim: int = 128,
        middle: List[int] = [2, 2],
        scale: float = 1.0,
        output_size: Optional[Tuple[int, int]] = None,
        use_sparse: bool = True,
        sparse_ratio: float = 0.1,
        mask2former_hidden_dim: int = 256,
        mask2former_num_layers: int = 9,
    ):
        super().__init__()

        self.output_size = output_size

        # 无人机视角编码器 - 支持稀疏注意力
        self.drone_encoder = CVTEncoder(
            backbone=backbone,
            cross_view=cross_view,
            bev_embedding=bev_embedding,
            dim=dim,
            middle=middle,
            scale=scale,
            use_sparse=use_sparse,
            sparse_ratio=sparse_ratio,
        )

        # 卫星编码器（可选）
        self.sat_encoder = sat_encoder

        # 融合模块（可选）
        self.fusion = None
        if sat_encoder is not None and fusion_config is not None:
            self.fusion = SatelliteFusion(
                bev_dim=dim,
                sat_dim=fusion_config.get('sat_dim', 2048),
                output_dim=fusion_config.get('fusion_dim', 256),
            )
            final_dim = fusion_config.get('fusion_dim', 256)
        else:
            final_dim = dim

        # 分割头
        self.segmentation_head = Mask2FormerHead(
            in_channels=final_dim,
            num_classes=num_classes,
            hidden_dim=mask2former_hidden_dim,
            num_queries=50,
            num_transformer_layers=mask2former_num_layers,
            output_size=output_size,
        )

    def forward(self, batch):
        """
        Args:
            batch: 包含以下键的字典
                - 'image': (b, n, 3, h, w) - 无人机多视角图像
                - 'intrinsics': (b, n, 3, 3) - 相机内参
                - 'extrinsics': (b, n, 4, 4) - 相机外参
                - 'satellite' (可选): (b, 3, h_sat, w_sat) - 卫星图像

        Returns:
            dict: 包含分割结果的字典
                - 'masks': (b, num_queries, H, W) - 实例掩码
                - 'class_logits': (b, num_queries, num_classes+1) - 类别预测
                - 'drone_bev': (b, dim, H, W) - 无人机BEV特征
                - 'sat_feat' (可选): (b, sat_dim, H, W) - 卫星特征
        """
        # 无人机多视角编码
        drone_bev = self.drone_encoder(batch)

        result = {
            'drone_bev': drone_bev,
        }

        # 卫星图像融合（如果提供）
        if 'satellite_image' in batch and self.sat_encoder is not None:
            sat_feat = self.sat_encoder(batch['satellite_image'])
            result['sat_feat'] = sat_feat

            if self.fusion is not None:
                fused_feat = self.fusion(drone_bev, sat_feat)
                seg_output = self.segmentation_head(fused_feat)
            else:
                seg_output = self.segmentation_head(drone_bev)
        else:
            seg_output = self.segmentation_head(drone_bev)

        # 将分割头的输出合并到结果中
        result.update(seg_output)

        return result


if __name__ == '__main__':
    # 简单的测试
    print("S-CVT Attention Fusion v1.0 with Flash Attention 已加载")
    print(f"Flash Attention 支持: {'是' if has_flash_attn else '否'}")
    print("\n核心模块：")
    print("  - CrossViewAttention: 多头交叉注意力融合")
    print("  - CVTEncoder: 逐层融合编码器")
    print("  - Mask2FormerHead: 实例分割头（基于Transformer）")
    print("  - SCVTAttentionFusion: 完整模型")
    print("\n重构后模块结构：")
    print("  - src/models/sparse_attention.py: 稀疏注意力实现")
    print("  - src/models/bev_embedding.py: BEV嵌入和辅助函数")
    print("  - src/models/cross_view_attention.py: 跨视角注意力和编码器")
    print("  - src/models/fusion_modules.py: 卫星融合和分割头")
    print("  - src/models/scvt_attention_fusion_sparse.py: 主模型文件")
