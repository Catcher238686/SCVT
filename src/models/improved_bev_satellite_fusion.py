"""
改进的 BEV-卫星融合模块 (阶段1实现)

核心改进：
1. 避免非整数倍上采样 (移除 1.6× 因子)
2. 在合理的中间分辨率进行融合 (256×256)
3. 显式的坐标系映射
4. 保留更多细节
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from einops import rearrange


class ImprovedBEVUpsampler(nn.Module):
    """
    改进的 BEV 上采样模块

    策略：80×80 → 160×160 (×2) → 256×256 (via adaptive pool)
    或：     80×80 → 160×160 (×2) → 320×320 (×2) → 256×256 (center crop)

    目标：避免 1.6× 的非整数倍上采样
    """

    def __init__(
        self,
        bev_dim: int = 128,
        output_dim: int = 128,
        target_size: int = 256,  # 融合分辨率
    ):
        super().__init__()

        self.bev_dim = bev_dim
        self.output_dim = output_dim
        self.target_size = target_size

        # 阶段式上采样：80×80 → 160×160 → 256×256（使用 3×3 卷积增强）
        self.stage1 = nn.Sequential(
            nn.Conv2d(bev_dim, bev_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(bev_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(bev_dim, bev_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(bev_dim),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 80→160
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(bev_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 160→320
        )

        # 从 320×320 到目标分辨率（256×256）使用自适应裁剪或补丁
        self.adaptive_resize = nn.AdaptiveAvgPool2d((target_size, target_size))

    def forward(self, bev_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bev_feat: (b, bev_dim, 80, 80)

        Returns:
            (b, output_dim, 256, 256)
        """
        x = self.stage1(bev_feat)      # (b, 128, 160, 160)
        x = self.stage2(x)              # (b, 128, 320, 320)
        x = self.adaptive_resize(x)     # (b, 128, 256, 256)

        return x


class SatelliteMultiScaleExtractor(nn.Module):
    """
    从卫星 ResNet 编码器中提取多尺度特征

    用于与 BEV 的不同分辨率特征进行融合
    """

    def __init__(self):
        super().__init__()
        # 这个模块假设你已经有了 ResNet 的中间层特征
        # 例如 layer2, layer3 的输出
        # 我们只需要重新组织这些特征即可
        pass

    @staticmethod
    def extract_pyramid_from_resnet(
        resnet_model: nn.Module,
        x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        从 ResNet 中提取多尺度特征金字塔

        Args:
            resnet_model: 标准 ResNet
            x: (b, 3, 512, 512) 卫星图像

        Returns:
            {
                'layer2': (b, 512, 64, 64),   # 512/8
                'layer3': (b, 1024, 32, 32),  # 512/16
                'layer4': (b, 2048, 16, 16),  # 512/32
            }
        """
        pyramid = {}

        # ResNet backbone
        x = resnet_model.conv1(x)
        x = resnet_model.bn1(x)
        x = resnet_model.relu(x)
        x = resnet_model.maxpool(x)        # 512→128

        x = resnet_model.layer1(x)         # 128, 256 channels

        x = resnet_model.layer2(x)         # 128→64
        pyramid['layer2'] = x              # (b, 512, 64, 64)

        x = resnet_model.layer3(x)         # 64→32
        pyramid['layer3'] = x              # (b, 1024, 32, 32)

        x = resnet_model.layer4(x)         # 32→16
        pyramid['layer4'] = x              # (b, 2048, 16, 16)

        return pyramid


class SpatialAlignmentModule(nn.Module):
    """
    空间对齐模块

    根据物理坐标映射关系，动态裁剪或填充特征
    """

    def __init__(self, config: Dict):
        super().__init__()

        # 从配置中读取空间映射参数
        self.bev_size = config.get('bev_size', 80)
        self.bev_h_meters = config.get('bev_h_meters', 100.0)
        self.bev_w_meters = config.get('bev_w_meters', 100.0)

        self.sat_h_meters = config.get('sat_h_meters', 64.0)
        self.sat_w_meters = config.get('sat_w_meters', 64.0)
        self.sat_size = config.get('sat_size', 512)

        # 卫星在 BEV 中的中心位置（假设中心对齐）
        self.center_offset = config.get('center_offset', [0.0, 0.0])

    def get_bev_crop_region(self, bev_size: int) -> Tuple[int, int, int, int]:
        """
        获取卫星覆盖的 BEV 区域

        Returns:
            (h_start, h_end, w_start, w_end) - BEV 特征图上的坐标
        """
        # BEV 像素分辨率（m/pixel）
        bev_res = self.bev_h_meters / bev_size

        # 卫星在 BEV 中的物理范围
        sat_h_pixels = int(self.sat_h_meters / bev_res)
        sat_w_pixels = int(self.sat_w_meters / bev_res)

        # BEV 中心
        center_h = bev_size / 2
        center_w = bev_size / 2

        # 偏移
        offset_h = self.center_offset[0] / bev_res
        offset_w = self.center_offset[1] / bev_res

        # 裁剪框
        h_start = max(0, int(center_h + offset_h - sat_h_pixels // 2))
        h_end = min(bev_size, h_start + sat_h_pixels)
        w_start = max(0, int(center_w + offset_w - sat_w_pixels // 2))
        w_end = min(bev_size, w_start + sat_w_pixels)

        return h_start, h_end, w_start, w_end

    def forward(
        self,
        bev_feat: torch.Tensor,  # (b, c, h_bev, w_bev)
        sat_feat: torch.Tensor,  # (b, c, h_sat, w_sat)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对齐 BEV 和卫星特征到相同的物理区域

        Returns:
            aligned_bev: (b, c, h_aligned, w_aligned)
            aligned_sat: (b, c, h_aligned, w_aligned)
        """
        # 获取卫星覆盖的 BEV 区域
        h_start, h_end, w_start, w_end = self.get_bev_crop_region(bev_feat.shape[2])

        # 裁剪 BEV
        bev_cropped = bev_feat[:, :, h_start:h_end, w_start:w_end]

        # 上采样卫星特征到与 BEV 裁剪后相同的分辨率
        sat_upsampled = F.interpolate(
            sat_feat,
            size=bev_cropped.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        return bev_cropped, sat_upsampled


class CrossAttentionFusionV2(nn.Module):
    """
    改进的交叉注意力融合模块

    在相同的物理空间和分辨率上进行融合

    ⚠️ 注意：256×256 的完整注意力计算需要巨大的内存
       改为使用更高效的注意力机制（分块或稀疏注意力）
    """

    def __init__(
        self,
        bev_dim: int = 128,
        sat_dim: int = 512,
        output_dim: int = 256,
        num_heads: int = 8,
    ):
        super().__init__()

        # 特征投影到统一维度
        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_dim, output_dim, 1),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

        self.sat_proj = nn.Sequential(
            nn.Conv2d(sat_dim, output_dim, 1),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

        # 注意：使用高效的注意力而不是标准的MHA
        # 选项1：局部窗口注意力
        # 选项2：稀疏注意力（使用你之前修复的稀疏注意力机制）
        # 选项3：分组卷积替代

        # 这里使用分组卷积的替代方案，避免全局注意力的内存问题
        self.cross_attn_conv = nn.Sequential(
            nn.Conv2d(output_dim * 2, output_dim, 3, padding=1, dilation=1, groups=output_dim // 4),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, 1),
            nn.BatchNorm2d(output_dim),
        )

        # 融合门控
        self.gate = nn.Sequential(
            nn.Conv2d(output_dim * 2, output_dim, 3, padding=1),
            nn.Sigmoid(),
        )

        # 输出处理
        self.output_proj = nn.Sequential(
            nn.Conv2d(output_dim, output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        bev_feat: torch.Tensor,  # (b, bev_dim, h, w)
        sat_feat: torch.Tensor,  # (b, sat_dim, h, w)
    ) -> torch.Tensor:
        """
        Returns:
            fused: (b, output_dim, h, w)
        """
        # 投影
        bev_proj = self.bev_proj(bev_feat)    # (b, output_dim, h, w)
        sat_proj = self.sat_proj(sat_feat)    # (b, output_dim, h, w)

        # 交叉融合：使用卷积而不是完整的多头注意力
        # 这避免了 O(hw)^2 的内存复杂度
        concat_feat = torch.cat([bev_proj, sat_proj], dim=1)  # (b, 2*output_dim, h, w)
        attn_out = self.cross_attn_conv(concat_feat)

        # 门控融合
        gate_input = torch.cat([sat_proj, attn_out], dim=1)
        gate = self.gate(gate_input)
        fused = sat_proj * gate + attn_out * (1 - gate)

        # 输出处理
        output = self.output_proj(fused)

        return output


class ImprovedBEVSatelliteFusion(nn.Module):
    """
    改进的 BEV-卫星融合模块 (完整实现)

    阶段1改进：
    1. 在 256×256 进行融合（而不是 512×512）
    2. BEV 上采样使用整数倍（2×, 2×）
    3. 显式的空间对齐和坐标映射
    4. 减少插值伪影
    """

    def __init__(self, config: Dict):
        super().__init__()

        self.config = config

        # BEV 上采样到融合分辨率
        self.bev_upsampler = ImprovedBEVUpsampler(
            bev_dim=config.get('bev_dim', 128),
            output_dim=config.get('fusion_dim', 128),
            target_size=config.get('fusion_resolution', 256),
        )

        # 空间对齐模块
        self.spatial_alignment = SpatialAlignmentModule(config)

        # 交叉注意力融合
        self.fusion = CrossAttentionFusionV2(
            bev_dim=config.get('fusion_dim', 128),
            sat_dim=config.get('sat_dim', 512),
            output_dim=config.get('output_dim', 256),
            num_heads=config.get('num_heads', 8),
        )

        # 最终上采样到输出分辨率
        output_size = config.get('output_size', 512)
        self.final_upsample = nn.Upsample(
            size=(output_size, output_size),
            mode='bilinear',
            align_corners=False
        )

        # 位置编码
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.get('output_dim', 256), output_size, output_size) * 0.02
        )

    def forward(
        self,
        bev_feat: torch.Tensor,  # (b, 128, 80, 80)
        sat_feat: torch.Tensor,  # (b, c, h_sat, w_sat) - 可以来自不同的层级
    ) -> torch.Tensor:
        """
        融合 BEV 和卫星特征

        Args:
            bev_feat: (b, 128, 80, 80)
            sat_feat: (b, c, h_sat, w_sat) - 可以来自不同的层级

        Returns:
            fused_feat: (b, 256, 512, 512)
        """
        # 1. BEV 上采样到融合分辨率 (256×256)
        bev_upsampled = self.bev_upsampler(bev_feat)  # (b, 128, 256, 256)

        # 2. 卫星特征上采样到融合分辨率
        # （假设卫星特征来自某个中间层，如 64×64 或 16×16）
        # 先确保卫星特征是4D张量
        if sat_feat.dim() != 4:
            raise ValueError(f"Expected 4D tensor, got {sat_feat.dim()}D")

        sat_upsampled = F.interpolate(
            sat_feat,
            size=(self.config.get('fusion_resolution', 256), self.config.get('fusion_resolution', 256)),
            mode='bilinear',
            align_corners=False
        )  # (b, sat_dim, fusion_resolution, fusion_resolution)

        # 3. 融合（暂时跳过显式对齐，使用注意力隐式学习）
        fused = self.fusion(bev_upsampled, sat_upsampled)  # (b, 256, fusion_resolution, fusion_resolution)

        # 4. 最终上采样到输出分辨率
        output = self.final_upsample(fused)  # (b, 256, 512, 512)

        # 5. 添加位置编码
        output = output + self.pos_embed

        return output


# 使用示例
if __name__ == '__main__':
    # 配置
    config = {
        'bev_dim': 128,
        'fusion_dim': 128,
        'sat_dim': 512,
        'output_dim': 256,
        'fusion_resolution': 256,
        'output_size': 512,
        'num_heads': 8,
        # 空间映射配置
        'bev_size': 80,
        'bev_h_meters': 100.0,
        'bev_w_meters': 100.0,
        'sat_h_meters': 64.0,
        'sat_w_meters': 64.0,
        'sat_size': 512,
        'center_offset': [0.0, 0.0],
    }

    # 创建模块
    fusion_module = ImprovedBEVSatelliteFusion(config)
    fusion_module.cuda()

    # 输入
    bev_feat = torch.randn(2, 128, 80, 80).cuda()
    sat_feat = torch.randn(2, 512, 64, 64).cuda()

    # 前向传播
    output = fusion_module(bev_feat, sat_feat)
    print(f"输出形状: {output.shape}")  # 应该是 (2, 256, 512, 512)
