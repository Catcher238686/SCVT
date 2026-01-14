"""
BEV到卫星空间的高级融合模块 - 方案B

设计：以卫星图像为主体，BEV特征作为补充信息
实现：
- BEV特征投影和上采样到卫星分辨率
- 交叉注意力融合BEV和卫星特征
- 自适应融合权重学习
- 多尺度特征融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from einops import rearrange, repeat


class BEVToSatelliteProjector(nn.Module):
    """
    BEV特征投影器：将BEV空间特征投影到卫星图像空间

    包含：
    - 渐进式上采样（80×80 → 512×512）
    - 多尺度特征融合
    - 位置编码以保留空间信息
    """

    def __init__(
        self,
        bev_dim: int = 128,
        output_dim: int = 256,
        target_size: Tuple[int, int] = (512, 512),
    ):
        """
        Args:
            bev_dim: BEV特征维度
            output_dim: 输出特征维度
            target_size: 目标分辨率 (H, W)
        """
        super().__init__()

        self.bev_dim = bev_dim
        self.output_dim = output_dim
        self.target_size = target_size

        # 阶段式上采样：80×80 → 160×160 → 320×320 → 640×640 → 512×512
        # 使用整数倍缩放避免对齐问题
        self.upsample_stages = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(bev_dim, bev_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(bev_dim),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ),
            nn.Sequential(
                nn.Conv2d(bev_dim, bev_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(bev_dim),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ),
            nn.Sequential(
                nn.Conv2d(bev_dim, bev_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(bev_dim),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ),
        ])

        # 最终调整到精确分辨率并投影到输出维度
        self.final_proj = nn.Sequential(
            nn.Conv2d(bev_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

        # 位置编码
        self.pos_embed = nn.Parameter(
            torch.randn(1, output_dim, target_size[0], target_size[1]) * 0.02
        )

    def forward(self, bev_feat: torch.Tensor) -> torch.Tensor:
        """
        将BEV特征投影到卫星空间

        Args:
            bev_feat: (b, bev_dim, 80, 80)

        Returns:
            projected_feat: (b, output_dim, 512, 512)
        """
        x = bev_feat

        # 阶段式上采样
        for stage in self.upsample_stages:
            x = stage(x)

        # 最终调整到精确分辨率（640×640 → 512×512）
        if x.shape[-2:] != self.target_size:
            x = F.interpolate(
                x,
                size=self.target_size,
                mode='bilinear',
                align_corners=False
            )

        # 维度投影到输出维度
        x = self.final_proj(x)

        # 添加位置编码
        x = x + self.pos_embed

        return x


class CrossAttentionFusion(nn.Module):
    """
    交叉注意力融合模块：使用注意力机制融合BEV和卫星特征

    设计：
    - 卫星特征作为Query（主体）
    - BEV特征作为Key/Value（补充）
    - 学习如何从BEV中提取对卫星有用的信息
    """

    def __init__(
        self,
        sat_dim: int = 2048,
        bev_dim: int = 256,
        output_dim: int = 512,
        num_heads: int = 8,
    ):
        """
        Args:
            sat_dim: 卫星特征维度
            bev_dim: 投影后BEV特征维度
            output_dim: 融合特征输出维度
            num_heads: 多头注意力头数
        """
        super().__init__()

        self.sat_dim = sat_dim
        self.bev_dim = bev_dim
        self.output_dim = output_dim
        self.num_heads = num_heads

        # 特征维度投影到统一维度
        self.sat_proj = nn.Sequential(
            nn.Conv2d(sat_dim, output_dim, 1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True)
        )

        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_dim, output_dim, 1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True)
        )

        # 交叉注意力：卫星为Query，BEV为Key/Value
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
            bias=True,
        )

        # 融合后的特征处理
        self.fusion_refine = nn.Sequential(
            nn.Conv2d(output_dim * 2, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

        # 残差连接的混合层
        self.gate = nn.Sequential(
            nn.Conv2d(output_dim, output_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        sat_feat: torch.Tensor,
        bev_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        融合卫星和BEV特征

        Args:
            sat_feat: (b, sat_dim, H, W) - 卫星特征 [主体]
            bev_feat: (b, bev_dim, H, W) - BEV投影特征 [补充]

        Returns:
            fused_feat: (b, output_dim, H, W) - 融合特征
        """
        b, _, h, w = sat_feat.shape

        # 投影到统一维度
        sat_proj = self.sat_proj(sat_feat)  # (b, output_dim, h, w)
        bev_proj = self.bev_proj(bev_feat)  # (b, output_dim, h, w)

        # 展平为序列用于注意力计算
        sat_seq = rearrange(sat_proj, 'b c h w -> b (h w) c')  # (b, h*w, output_dim)
        bev_seq = rearrange(bev_proj, 'b c h w -> b (h w) c')  # (b, h*w, output_dim)

        # 卫星特征作为Query，BEV特征作为Key/Value的交叉注意力
        attn_output, attn_weights = self.cross_attn(
            query=sat_seq,           # 卫星作为Query（主体）
            key=bev_seq,            # BEV作为Key
            value=bev_seq,          # BEV作为Value
            need_weights=True
        )

        # 转换回空间维度
        attn_output = rearrange(
            attn_output,
            'b (h w) c -> b c h w',
            h=h, w=w
        )

        # 融合注意力输出和卫星特征
        fused = torch.cat([sat_proj, attn_output], dim=1)
        fused = self.fusion_refine(fused)

        # 自适应门控：学习如何平衡卫星和融合信息
        gate = self.gate(fused)
        fused = fused * gate + sat_proj * (1 - gate)

        return fused


class AdaptiveFusionWeight(nn.Module):
    """
    自适应融合权重学习模块

    设计：动态学习如何平衡卫星和BEV特征的贡献
    """

    def __init__(
        self,
        sat_dim: int = 2048,
        bev_dim: int = 256,
        hidden_dim: int = 512,
        output_dim: int = 512,
    ):
        """
        Args:
            sat_dim: 卫星特征维度
            bev_dim: BEV特征维度
            hidden_dim: 隐层维度
            output_dim: 融合输出维度
        """
        super().__init__()

        self.output_dim = output_dim

        # 特征投影到统一维度
        self.sat_proj = nn.Sequential(
            nn.Conv2d(sat_dim, output_dim, 1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True)
        )

        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_dim, output_dim, 1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True)
        )

        # 学习融合权重
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(output_dim * 2, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(
        self,
        sat_feat: torch.Tensor,
        bev_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算自适应融合权重

        Args:
            sat_feat: (b, sat_dim, h, w)
            bev_feat: (b, bev_dim, h, w)

        Returns:
            fused_feat: 融合特征
            sat_weight: 卫星特征权重
            bev_weight: BEV特征权重
        """
        # 投影到统一维度
        sat_proj = self.sat_proj(sat_feat)  # (b, output_dim, h, w)
        bev_proj = self.bev_proj(bev_feat)  # (b, output_dim, h, w)

        # 确保BEV特征分辨率与卫星一致
        if bev_proj.shape[-2:] != sat_proj.shape[-2:]:
            bev_proj = F.interpolate(
                bev_proj,
                size=sat_proj.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        # 拼接特征计算权重
        combined = torch.cat([sat_proj, bev_proj], dim=1)
        weights = self.weight_net(combined)  # (b, 2, 1, 1)

        sat_weight = weights[:, 0:1]  # (b, 1, 1, 1)
        bev_weight = weights[:, 1:2]  # (b, 1, 1, 1)

        # 加权融合（使用投影后的特征）
        fused = sat_proj * sat_weight + bev_proj * bev_weight

        return fused, sat_weight, bev_weight


class BEVSatelliteFusion(nn.Module):
    """
    完整的BEV-卫星高级融合模块（方案B）

    流程：
    1. BEV特征投影到卫星空间
    2. 多尺度特征提取
    3. 交叉注意力融合
    4. 自适应权重学习
    5. 最终特征精化
    """

    def __init__(
        self,
        bev_dim: int = 128,
        sat_dim: int = 2048,
        output_dim: int = 512,
        fusion_dim: int = 256,
        target_size: Tuple[int, int] = (512, 512),
        use_cross_attention: bool = True,
        use_adaptive_weight: bool = True,
    ):
        """
        Args:
            bev_dim: BEV特征维度
            sat_dim: 卫星特征维度
            output_dim: 最终输出维度
            fusion_dim: 融合中间维度
            target_size: 目标分辨率
            use_cross_attention: 是否使用交叉注意力
            use_adaptive_weight: 是否使用自适应权重
        """
        super().__init__()

        self.use_cross_attention = use_cross_attention
        self.use_adaptive_weight = use_adaptive_weight

        # BEV投影器
        self.bev_projector = BEVToSatelliteProjector(
            bev_dim=bev_dim,
            output_dim=fusion_dim,
            target_size=target_size,
        )

        # 交叉注意力融合
        if use_cross_attention:
            self.cross_attn_fusion = CrossAttentionFusion(
                sat_dim=sat_dim,
                bev_dim=fusion_dim,
                output_dim=output_dim,
                num_heads=8,
            )

        # 自适应权重融合
        if use_adaptive_weight:
            self.adaptive_fusion = AdaptiveFusionWeight(
                sat_dim=sat_dim,
                bev_dim=fusion_dim,
                hidden_dim=512,
                output_dim=output_dim,
            )

        # 最终特征融合和精化
        if use_cross_attention and use_adaptive_weight:
            in_dim = output_dim + output_dim  # 交叉注意力输出 + 自适应融合（都是output_dim）
        elif use_cross_attention:
            in_dim = output_dim
        elif use_adaptive_weight:
            in_dim = output_dim  # 自适应融合输出也是output_dim
        else:
            in_dim = sat_dim + fusion_dim

        self.final_fusion = nn.Sequential(
            nn.Conv2d(in_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Conv2d(output_dim, output_dim, 1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        sat_feat: torch.Tensor,
        bev_feat: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        融合BEV和卫星特征

        Args:
            sat_feat: (b, sat_dim, H, W) - 卫星特征 [主体]
            bev_feat: (b, bev_dim, H', W') - BEV特征 [补充]

        Returns:
            {
                'fused_feat': (b, output_dim, H, W) - 融合特征
                'bev_projected': (b, fusion_dim, H, W) - BEV投影特征
                'cross_attn_output': (b, output_dim, H, W) [可选]
                'adaptive_fused': (b, sat_dim, H, W) [可选]
                'sat_weight': 卫星权重 [可选]
                'bev_weight': BEV权重 [可选]
            }
        """
        b, _, h, w = sat_feat.shape

        # 1. BEV投影到卫星空间
        bev_projected = self.bev_projector(bev_feat)  # (b, fusion_dim, 512, 512)

        result = {
            'bev_projected': bev_projected,
        }

        # 2. 交叉注意力融合
        if self.use_cross_attention:
            cross_attn_output = self.cross_attn_fusion(sat_feat, bev_projected)
            result['cross_attn_output'] = cross_attn_output
        else:
            cross_attn_output = None

        # 3. 自适应权重融合
        if self.use_adaptive_weight:
            adaptive_fused, sat_weight, bev_weight = self.adaptive_fusion(sat_feat, bev_projected)
            result['adaptive_fused'] = adaptive_fused
            result['sat_weight'] = sat_weight
            result['bev_weight'] = bev_weight
        else:
            adaptive_fused = None

        # 4. 最终融合
        if cross_attn_output is not None and adaptive_fused is not None:
            # 同时使用交叉注意力和自适应融合
            final_input = torch.cat([cross_attn_output, adaptive_fused], dim=1)
        elif cross_attn_output is not None:
            final_input = cross_attn_output
        elif adaptive_fused is not None:
            final_input = adaptive_fused
        else:
            # 简单拼接
            final_input = torch.cat([sat_feat, bev_projected], dim=1)

        fused_feat = self.final_fusion(final_input)
        fused_feat = self.output_proj(fused_feat)

        result['fused_feat'] = fused_feat

        return result
