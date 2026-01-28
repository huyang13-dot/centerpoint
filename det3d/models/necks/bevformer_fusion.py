from ..registry import NECKS
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.transforms.functional import rotate

from det3d.models.utils.position_embedding import RelPositionEmbedding
from .temporal_self_attention import TemporalSelfAttention 
from .spatial_cross_attention import SpatialCrossAttention

@NECKS.register_module
class BEVFormerFusionLayer(nn.Module):
    def __init__(self, embed_dims=256, num_levels=4, num_points=4):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.align_bev_feature = BEVFormerFusionLayer.align_bev_feature

        self.positional_encoding = RelPositionEmbedding(num_pos_feats=embed_dims//2, pos_norm=True)

        # === 对应图中黄色部分: Temporal Self-Attention ===
        self.temporal_self_attention = TemporalSelfAttention(
            embed_dims=embed_dims,
            num_levels=1,  # LiDAR BEV 通常只有一层
        )
        self.norm1 = nn.LayerNorm(embed_dims) # 对应图中第一个 Add & Norm

        # === 对应图中米色部分: Spatial Cross-Attention ===
        # 注意：这需要你有图像特征输入！
        self.spatial_cross_attention = SpatialCrossAttention(
            embed_dims=embed_dims,
            num_levels=num_levels, # 图像特征可能有 FPN 多层
            deformable_attention=dict(type='MSDeformableAttention3D')
        )
        self.norm2 = nn.LayerNorm(embed_dims) # 对应图中第二个 Add & Norm

        # === 对应图中淡蓝色部分: Feed Forward ===
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 2),
            nn.ReLU(),
            nn.Linear(embed_dims * 2, embed_dims)
        )
        self.norm3 = nn.LayerNorm(embed_dims) # 对应图中第三个 Add & Norm

    def align_bev_feature(curr_feat, prev_feat, curr_metas, prev_metas, pc_range):
        """
        Args:
            curr_feat: 当前帧 BEV 特征 [B, C, H, W]
            prev_feat: 上一帧 BEV 特征 [B, C, H, W]
            curr_metas: 当前帧的 meta 信息 (包含 lidar2global 变换矩阵)
            prev_metas: 上一帧的 meta 信息
            pc_range: 点云范围 [x_min, y_min, z_min, x_max, y_max, z_max]
        Returns:
            aligned_prev_feat: 对齐后的上一帧特征 [B, C, H, W]
        """
        B, C, H, W = curr_feat.shape
        rotate_center = torch.tensor([H / 2, W / 2], dtype=torch.float32)
        R_curr = curr_metas[0, :3, :3]
        R_prev = prev_metas[0, :3, :3]
        R_p2c = R_prev.T @ R_curr
        t_curr = curr_metas[0, :3, 3]
        t_prev = prev_metas[0, :3, 3]
        t_p2c = t_curr - t_prev

        # =========== 求取点云与 BEV 特征图的比例关系 ===========
        grid_length_y = (pc_range[4] - pc_range[1]) / H
        grid_length_x = (pc_range[3] - pc_range[0]) / W
        
        shift_y = R_p2c[1, 2] / grid_length_y
        shift_x = R_p2c[0, 2] / grid_length_x

        yaw_p2c = np.arctan2(R_p2c[1, 0], R_p2c[0, 0]) * 180.0 / np.pi
        
        device = curr_feat.device
        
        aligned_prev_feat = torch.zeros_like(prev_feat)
        
        return aligned_prev_feat   

    def forward(self, lidar_bev, prev_bev, curr_metas, prev_metas, pc_range):
        """
        lidar_bev: 当前帧 CenterPoint Backbone 输出 [B, C, H, W] -> 充当 Query
        prev_bev: 上一帧融合后的 BEV 特征 [B, C, H, W] -> 充当 History BEV
        img_feats: 图像特征 (如果要做 Spatial Fusion)
        """
        bs, c, h, w = lidar_bev.shape

        prev_bev = self.align_bev_feature(lidar_bev, prev_bev, curr_metas, prev_metas, pc_range)
        
        # 1. 维度变换: [B, C, H, W] -> [H*W, B, C] (Transformer 标准格式)
        # 这就是图中的 "BEV Queries Q"
        query = lidar_bev.flatten(2).permute(2, 0, 1)
        query_pos = self.positional_encoding(bs, h, w) # 你需要生成位置编码

        # ===================================================
        # 2. 对应图底部的模块: Temporal Self-Attention
        # ===================================================
        # 输入：Current Query + History BEV
        identity = query
        query = self.temporal_self_attention(
            query=query,
            key=prev_bev,      # 这里的 prev_bev 需要先 warp 对齐！
            value=prev_bev,
            query_pos=query_pos,
            spatial_shapes=torch.tensor([[h, w]], device=query.device),
        )
        query = self.norm1(query + identity) # Add & Norm

        # ===================================================
        # 3. 对应图中间的模块: Spatial Cross-Attention
        # ===================================================
        # 输入：Temporal 融合后的 Query + 图像特征
        if img_feats is not None:
            identity = query
            query = self.spatial_cross_attention(
                query=query,
                key=img_feats,   # 图像特征作为 Key
                value=img_feats, # 图像特征作为 Value
                query_pos=query_pos,
                img_metas=img_metas,
            )
            query = self.norm2(query + identity) # Add & Norm

        # ===================================================
        # 4. 对应图上部的模块: Feed Forward
        # ===================================================
        identity = query
        query = self.ffn(query)
        query = self.norm3(query + identity) # Add & Norm

        # 5. 还原维度送给 Head: [H*W, B, C] -> [B, C, H, W]
        output = query.permute(1, 2, 0).view(bs, c, h, w)
        
        return output