"""
跨视角注意力模块

包含CrossViewAttention和CVTEncoder类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from typing import Dict, List, Optional, Tuple

from torchvision.models.resnet import Bottleneck
from src.models.bev_embedding import BEVEmbedding
from src.models.sparse_attention import CrossAttention


ResNetBottleNeck = lambda c: Bottleneck(c, c // 4)


class Normalize(nn.Module):
    """ImageNet标准化"""
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        super().__init__()

        self.register_buffer('mean', torch.tensor(mean)[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor(std)[None, :, None, None], persistent=False)

    def forward(self, x):
        return (x - self.mean) / self.std


class CrossViewAttention(nn.Module):
    """
    跨视角注意力融合模块 - 现在支持稀疏注意力

    使用几何约束 + 注意力机制进行多视角特征融合
    """
    def __init__(
        self,
        feat_height: int,
        feat_width: int,
        feat_dim: int,
        dim: int,
        image_height: int,
        image_width: int,
        qkv_bias: bool,
        heads: int = 4,
        dim_head: int = 32,
        no_image_features: bool = False,
        skip: bool = True,
        use_sparse: bool = True,
        sparse_ratio: float = 0.1,
    ):
        super().__init__()

        # 生成图像平面坐标网格
        image_plane = generate_grid(feat_height, feat_width)[None]
        image_plane[:, :, 0] *= image_width
        image_plane[:, :, 1] *= image_height

        self.register_buffer('image_plane', image_plane, persistent=False)

        # 特征投影和嵌入
        self.feature_linear = nn.Sequential(
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(),
            nn.Conv2d(feat_dim, dim, 1, bias=False))

        if no_image_features:
            self.feature_proj = None
        else:
            self.feature_proj = nn.Sequential(
                nn.BatchNorm2d(feat_dim),
                nn.ReLU(),
                nn.Conv2d(feat_dim, dim, 1, bias=False))

        # 坐标嵌入（学习的映射）
        self.bev_embed = nn.Conv2d(2, dim, 1)
        self.img_embed = nn.Conv2d(4, dim, 1, bias=False)
        self.cam_embed = nn.Conv2d(4, dim, 1, bias=False)

        # 使用稀疏或标准注意力
        self.cross_attend = CrossAttention(
            dim, heads, dim_head, qkv_bias,
            use_sparse=use_sparse,
            sparse_ratio=sparse_ratio
        )
        self.skip = skip

    def forward(
        self,
        x: torch.FloatTensor,
        bev: BEVEmbedding,
        feature: torch.FloatTensor,
        I_inv: torch.FloatTensor,
        E_inv: torch.FloatTensor,
    ):
        """
        融合多视角特征到BEV空间

        Args:
            x: (b, c, H, W) - 当前BEV特征
            bev: BEVEmbedding - BEV先验
            feature: (b, n, dim_in, h, w) - 各视角的图像特征
            I_inv: (b, n, 3, 3) - 反向相机内参
            E_inv: (b, n, 4, 4) - 反向相机外参

        Returns:
            (b, d, H, W) - 融合后的BEV特征
        """
        b, n, _, _, _ = feature.shape

        pixel = self.image_plane
        _, _, _, h, w = pixel.shape

        # 相机中心在世界坐标系中的位置
        c = E_inv[..., -1:]                                              # b n 4 1
        c_flat = rearrange(c, 'b n ... -> (b n) ...')[..., None]         # (b n) 4 1 1
        c_embed = self.cam_embed(c_flat)                                 # (b n) d 1 1

        # 计算图像坐标在世界坐标系中的位置
        pixel_flat = rearrange(pixel, '... h w -> ... (h w)')            # 1 1 3 (h w)
        cam = I_inv @ pixel_flat                                         # b n 3 (h w)
        cam = F.pad(cam, (0, 0, 0, 1, 0, 0, 0, 0), value=1)              # b n 4 (h w)
        d = E_inv @ cam                                                  # b n 4 (h w)
        d_flat = rearrange(d, 'b n d (h w) -> (b n) d h w', h=h, w=w)    # (b n) 4 h w
        d_embed = self.img_embed(d_flat)                                 # (b n) d h w

        # 相对位置编码（图像点相对于相机中心）
        img_embed = d_embed - c_embed                                    # (b n) d h w
        img_embed = img_embed / (img_embed.norm(dim=1, keepdim=True) + 1e-7)

        # BEV点的位置编码
        world = bev.grid[:2]                                             # 2 H W
        w_embed = self.bev_embed(world[None])                            # 1 d H W
        bev_embed = w_embed - c_embed                                    # (b n) d H W
        bev_embed = bev_embed / (bev_embed.norm(dim=1, keepdim=True) + 1e-7)
        query_pos = rearrange(bev_embed, '(b n) ... -> b n ...', b=b, n=n)

        # 特征投影
        feature_flat = rearrange(feature, 'b n ... -> (b n) ...')        # (b n) d h w

        # 如果feature的空间大小与img_embed不匹配，需要插值调整
        if img_embed.shape[2:] != feature_flat.shape[2:]:
            img_embed = F.interpolate(img_embed, size=feature_flat.shape[2:], mode='bilinear', align_corners=False)

        if self.feature_proj is not None:
            key_flat = img_embed + self.feature_proj(feature_flat)       # (b n) d h w
        else:
            key_flat = img_embed                                         # (b n) d h w

        val_flat = self.feature_linear(feature_flat)                     # (b n) d h w

        # 查询：当前BEV特征 + 位置编码
        query = query_pos + x[:, None]                                   # b n d H W
        key = rearrange(key_flat, '(b n) ... -> b n ...', b=b, n=n)      # b n d h w
        val = rearrange(val_flat, '(b n) ... -> b n ...', b=b, n=n)      # b n d h w

        return self.cross_attend(query, key, val, skip=x if self.skip else None)


def generate_grid(height: int, width: int):
    """生成标准化的网格坐标 (0-1范围)"""
    xs = torch.linspace(0, 1, width)
    ys = torch.linspace(0, 1, height)

    indices = torch.stack(torch.meshgrid((xs, ys), indexing='xy'), 0)  # 2 h w
    indices = F.pad(indices, (0, 0, 0, 0, 0, 1), value=1)              # 3 h w (齐次坐标)
    indices = indices[None]                                             # 1 3 h w

    return indices


class CVTEncoder(nn.Module):
    """
    跨视角变换编码器 - 支持稀疏多视角注意力

    使用多层逐步融合的方式，在backbone的各个特征层级上应用交叉注意力
    """
    def __init__(
        self,
        backbone,
        cross_view: dict,
        bev_embedding: dict,
        dim: int = 128,
        middle: List[int] = [2, 2],
        scale: float = 1.0,
        use_sparse: bool = True,
        sparse_ratio: float = 0.1,
    ):
        super().__init__()

        self.norm = Normalize()
        self.backbone = backbone

        if scale < 1.0:
            self.down = lambda x: F.interpolate(x, scale_factor=scale, recompute_scale_factor=False)
        else:
            self.down = lambda x: x

        assert len(self.backbone.output_shapes) == len(middle)

        cross_views = list()
        layers = list()

        # 为backbone的每个特征层级创建交叉注意力和ResNet层
        for feat_shape, num_layers in zip(self.backbone.output_shapes, middle):
            _, feat_dim, feat_height, feat_width = self.down(torch.zeros(feat_shape)).shape

            cva = CrossViewAttention(
                feat_height, feat_width, feat_dim, dim,
                **cross_view,
                use_sparse=use_sparse,
                sparse_ratio=sparse_ratio
            )
            cross_views.append(cva)

            layer = nn.Sequential(*[ResNetBottleNeck(dim) for _ in range(num_layers)])
            layers.append(layer)

        self.bev_embedding = BEVEmbedding(dim, **bev_embedding)
        self.cross_views = nn.ModuleList(cross_views)
        self.layers = nn.ModuleList(layers)

    def forward(self, batch):
        """
        编码多视角图像到BEV空间

        Args:
            batch: 包含以下键的字典
                - 'image': (b, n, 3, h, w) - 多视角图像
                - 'intrinsics': (b, n, 3, 3) - 相机内参
                - 'extrinsics': (b, n, 4, 4) - 相机外参

        Returns:
            (b, d, H, W) - BEV特征图
        """
        b, n, _, _, _ = batch['image'].shape

        image = batch['image'].flatten(0, 1)            # (b*n) 3 h w
        I_inv = batch['intrinsics'].inverse()           # b n 3 3
        E_inv = batch['extrinsics'].inverse()           # b n 4 4

        # 通过backbone提取多尺度特征
        features = [self.down(y) for y in self.backbone(self.norm(image))]

        # 初始化BEV特征
        x = self.bev_embedding.get_prior()              # d H W
        x = repeat(x, '... -> b ...', b=b)              # b d H W

        # 多层逐步融合
        for cross_view, feature, layer in zip(self.cross_views, features, self.layers):
            feature = rearrange(feature, '(b n) ... -> b n ...', b=b, n=n)

            # 应用交叉注意力融合
            x = cross_view(x, self.bev_embedding, feature, I_inv, E_inv)

            # 应用ResNet层进行特征深化
            x = layer(x)

        return x
