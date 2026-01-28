#===========================qyf
# =========================== qyf ===========================
#=============================================================以下是CNN+concat
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import NECKS


@NECKS.register_module

class BEVFormerTemporalFusion(nn.Module):
    
    def __init__(
        self,
        in_channels,
        hidden_dim,
        kernel_size,
    ):   
        super().__init__() 
        
        padding = kernel_size // 2
        self.hidden_dim = hidden_dim
        
        self.conv_gates = nn.Conv2d(
            in_channels + hidden_dim,
            2 * hidden_dim,
            kernel_size,
            padding=padding
        )
        
        self.conv_candidate = nn.Conv2d(
            in_channels + hidden_dim,
            hidden_dim,
            kernel_size,
            padding=padding
        )

    def forward(self, x, h_prev):
        
        
        return h_prev
        
        # """
        # x:      [B, C_in, H, W]
        # h_prev: [B, C_hidden, H, W]
        # """
        # if h_prev is None:
        #     h_prev = torch.zeros(
        #         x.size(0),
        #         self.hidden_dim,
        #         x.size(2),
        #         x.size(3),
        #         device=x.device,
        #         dtype=x.dtype
        #     )

        # # concat input & hidden
        # combined = torch.cat([x, h_prev], dim=1)

        # # gates
        # gates = self.conv_gates(combined)
        # z, r = torch.chunk(gates, 2, dim=1)
        # z = torch.sigmoid(z)
        # r = torch.sigmoid(r)

        # # candidate
        # combined_candidate = torch.cat([x, r * h_prev], dim=1)
        # h_tilde = torch.tanh(self.conv_candidate(combined_candidate))

        # # update
        # h = (1 - z) * h_prev + z * h_tilde
        
        # # # 残差链接：（尝试，不知道有么有神么副作用）
        # # h = h + x
        
        # return h        






# @NECKS.register_module
# class BEVFormerTemporalFusion(nn.Module):
    
#     def __init__(
#         self,
#         in_channels,
#         num_heads,
#         num_layers,
#     ):   
#         super().__init__() 
        

#         # ---------- spatial down / up ----------
#         self.downsample = nn.Conv2d(
#             in_channels=in_channels,
#             out_channels=in_channels,
#             kernel_size=3,
#             stride=2,
#             padding=1,
#             bias=False,
#         )

#         self.upsample = nn.Upsample(
#             scale_factor=2,
#             mode="bilinear",
#             align_corners=False,
#         )

#         # ---------- Q K V projection ----------
#         self.q_proj = nn.Linear(in_channels, in_channels)
#         self.k_proj = nn.Linear(in_channels, in_channels)
#         self.v_proj = nn.Linear(in_channels, in_channels)

#         # ---------- multi-layer attention ----------
#         self.attn_layers = nn.ModuleList([
#             nn.MultiheadAttention(
#                 embed_dim=in_channels,
#                 num_heads=num_heads,
#                 batch_first=True,
#             )
#             for _ in range(num_layers)
#         ])

#         # ---------- normalization ----------
#         self.norms = nn.ModuleList([
#             nn.LayerNorm(in_channels)
#             for _ in range(num_layers)
#         ])


#     def forward(self, A, B):
#         """
#         A: [N, C, H, W]
#         return: [C, H, W]
#         """
#         A = torch.cat((A.unsqueeze(0), B.unsqueeze(0)), dim = 0)
        
#         # ---------- downsample ----------
#         A_ds = self.downsample(A)     # [N, C, H/2, W/2]
#         N, C, H, W = A_ds.shape

#         # ---------- Q ----------
#         Q = A_ds[0].permute(1, 2, 0).reshape(H * W, 1, C)
#         Q = self.q_proj(Q)

#         # ---------- K V ----------
#         KV = A_ds.permute(2, 3, 0, 1).reshape(H * W, N, C)
#         K = self.k_proj(KV)
#         V = self.v_proj(KV)

#         # ---------- multi-layer attention ----------
#         x = Q
#         for attn, norm in zip(self.attn_layers, self.norms):
#             out, _ = attn(x, K, V)
#             x = norm(x + out)   # residual

#         # ---------- reshape ----------
#         out = x.squeeze(1).view(H, W, C).permute(2, 0, 1)  # [C, H/2, W/2]

#         # ---------- upsample ----------
#         out = self.upsample(out.unsqueeze(0)).squeeze(0)  # [C, H, W]

#         # ---------- residual to original resolution ----------
#         out = out + A[0]

#         return out        