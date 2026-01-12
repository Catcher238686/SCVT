"""
BEV嵌入模块

包含BEVEmbedding类和相关辅助函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def generate_grid(height: int, width: int):
    """生成标准化的网格坐标 (0-1范围)"""
    xs = torch.linspace(0, 1, width)
    ys = torch.linspace(0, 1, height)

    indices = torch.stack(torch.meshgrid((xs, ys), indexing='xy'), 0)  # 2 h w
    indices = F.pad(indices, (0, 0, 0, 0, 0, 1), value=1)              # 3 h w (齐次坐标)
    indices = indices[None]                                             # 1 3 h w

    return indices


def get_view_matrix(h=200, w=200, h_meters=100.0, w_meters=100.0, offset=0.0):
    """获取视图变换矩阵"""
    sh = h / h_meters
    sw = w / w_meters

    return [
        [0., -sw,           w / 2.],
        [-sh, 0., h * offset + h / 2.],
        [0., 0.,            1.]
    ]


class BEVEmbedding(nn.Module):
    """
    学习的BEV先验嵌入

    为BEV特征图初始化一个可学习的先验，与解码器块共同学习
    """
    def __init__(
        self,
        dim: int,
        sigma: int,
        bev_height: int,
        bev_width: int,
        h_meters: int,
        w_meters: int,
        offset: int,
        decoder_blocks: list,
    ):
        super().__init__()

        # 根据解码器块数量计算BEV特征图的初始大小
        h = bev_height // (2 ** len(decoder_blocks))
        w = bev_width // (2 ** len(decoder_blocks))

        # 创建BEV网格坐标
        grid = generate_grid(h, w).squeeze(0)
        grid[0] = bev_width * grid[0]
        grid[1] = bev_height * grid[1]


        V = get_view_matrix(bev_height, bev_width, h_meters, w_meters, offset)
        V_inv = torch.FloatTensor(V).inverse()
        grid = V_inv @ rearrange(grid, 'd h w -> d (h w)')
        grid = rearrange(grid, 'd (h w) -> d h w', h=h, w=w)

        self.register_buffer('grid', grid, persistent=False)
        self.learned_features = nn.Parameter(sigma * torch.randn(dim, h, w))

    def get_prior(self):
        """获取BEV先验特征"""
        return self.learned_features
