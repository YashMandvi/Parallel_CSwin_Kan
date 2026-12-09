# ============================================================
# Parallel CSWin + KAN-inspired Transformer (model definition)
#
# Reused unmodified from the official CSWin-Transformer repository
# (https://github.com/microsoft/CSWin-Transformer, MIT License),
# included here as cswin_official.py:
#   - LePEAttention   (cross-shaped window attention with LePE)
#   - Merge_Block     (convolutional down-sampling between stages)
#   - img2windows / windows2img (helper functions used by LePEAttention)
#
# Implemented in this repository:
#   - RationalActivation        (learnable rational activation)
#   - GRKANMlp                  (feed-forward module with group-wise rational activations)
#   - LayerScale                (learnable per-channel scaling of a branch)
#   - ParallelCSWinKANBlock     (attention and feed-forward run in PARALLEL)
#   - ParallelCSWinKANTransformer (top-level 4-stage model)
#
# Note on GRKANMlp: it is a simplified feed-forward module inspired by the
# group-rational KAN (GR-KAN) of Yang & Wang, "Kolmogorov-Arnold Transformer".
# It places a single group-wise rational activation between two linear layers
# and is not a full reproduction of the GR-KAN layer of that paper.
# ============================================================

import numpy as np
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from timm.models.layers import DropPath, trunc_normal_

# ---- reused, unmodified, from the official CSWin file ----
from cswin_official import LePEAttention, Merge_Block, img2windows, windows2img


# ============================================================
# Learnable rational activation (Pade-style), GR-KAN-inspired
# ============================================================
class RationalActivation(nn.Module):
    """f(x) = (a0 + a1*x + a2*x^2 + a3*x^3) / (1 + |b1*x + b2*x^2|)
    Learnable a0..a3, b1..b2, initialized to roughly resemble a GELU-like shape."""
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor([0.0, 1.0, 0.0, 0.1]))
        self.b = nn.Parameter(torch.tensor([0.5, 0.0]))

    def forward(self, x):
        num = self.a[0] + self.a[1] * x + self.a[2] * x ** 2 + self.a[3] * x ** 3
        den = 1.0 + torch.abs(self.b[0] * x + self.b[1] * x ** 2)
        return num / den


# ============================================================
# GR-KAN-inspired feed-forward module: same Linear-activation-Linear
# shape as a standard Mlp, but with a learnable per-group rational
# activation instead of a fixed GELU.
# ============================================================
class GRKANMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 num_groups=4, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.num_groups = num_groups
        assert hidden_features % num_groups == 0, \
            "hidden_features must be divisible by num_groups"
        self.group_size = hidden_features // num_groups
        self.rational_acts = nn.ModuleList([RationalActivation() for _ in range(num_groups)])
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        chunks = x.split(self.group_size, dim=-1)
        out_chunks = [act(chunk) for act, chunk in zip(self.rational_acts, chunks)]
        x = torch.cat(out_chunks, dim=-1)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ============================================================
# LayerScale — learnable per-channel scale applied to a branch's
# output before it is added into the residual stream.
# ============================================================
class LayerScale(nn.Module):
    def __init__(self, dim, init_value=1e-4):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


# ============================================================
# Parallel CSWin + KAN-inspired block.
# Structure: LN -> [LePEAttention (CSWin) || GRKANMlp] computed in
# PARALLEL from the same normalized input -> each branch scaled by
# LayerScale -> summed -> added to the original input (residual).
#
# This differs from the official CSWinBlock, which runs attention and
# MLP SEQUENTIALLY with two separate norms/residuals. Reuses the same
# dual-branch (horizontal/vertical stripe) LePEAttention split as the
# official block for non-final stages, and single full-attention branch
# for the last stage (patches_resolution == split_size), matching the
# official CSWinBlock's own logic.
# ============================================================
class ParallelCSWinKANBlock(nn.Module):
    def __init__(self, dim, reso, num_heads, split_size=7, mlp_ratio=4.,
                 qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., kan_groups=4, norm_layer=nn.LayerNorm,
                 last_stage=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.patches_resolution = reso
        self.split_size = split_size

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = norm_layer(dim)

        if self.patches_resolution == split_size:
            last_stage = True
        self.branch_num = 1 if last_stage else 2
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

        if last_stage:
            self.attns = nn.ModuleList([
                LePEAttention(
                    dim, resolution=self.patches_resolution, idx=-1,
                    split_size=split_size, num_heads=num_heads, dim_out=dim,
                    qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
                for _ in range(self.branch_num)])
        else:
            self.attns = nn.ModuleList([
                LePEAttention(
                    dim // 2, resolution=self.patches_resolution, idx=i,
                    split_size=split_size, num_heads=num_heads // 2, dim_out=dim // 2,
                    qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
                for i in range(self.branch_num)])

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.ffn = GRKANMlp(in_features=dim, hidden_features=mlp_hidden_dim,
                             out_features=dim, num_groups=kan_groups, drop=drop)

        self.layerscale_attn = LayerScale(dim)
        self.layerscale_ffn = LayerScale(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        """x: B, H*W, C"""
        H = W = self.patches_resolution
        B, L, C = x.shape
        assert L == H * W, "flatten img_tokens has wrong size"

        shortcut = x
        x_norm = self.norm(x)

        # --- attention branch (CSWin cross-shaped window attention) ---
        qkv = self.qkv(x_norm).reshape(B, -1, 3, C).permute(2, 0, 1, 3)
        if self.branch_num == 2:
            x1 = self.attns[0](qkv[:, :, :, :C // 2])
            x2 = self.attns[1](qkv[:, :, :, C // 2:])
            attn_out = torch.cat([x1, x2], dim=2)
        else:
            attn_out = self.attns[0](qkv)
        attn_out = self.proj(attn_out)
        attn_out = self.proj_drop(attn_out)

        # --- feed-forward branch (KAN-inspired), same normalized input ---
        ffn_out = self.ffn(x_norm)

        # --- combine: LayerScale each branch, sum, residual add ---
        attn_out = self.layerscale_attn(attn_out)
        ffn_out = self.layerscale_ffn(ffn_out)
        x = shortcut + self.drop_path(attn_out) + self.drop_path(ffn_out)
        return x


# ============================================================
# Top-level model — same 4-stage hierarchy as CSWinTransformer, but built
# from ParallelCSWinKANBlock instead of CSWinBlock.
# ============================================================
class ParallelCSWinKANTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=64, depth=[2, 2, 6, 2], split_size=[1, 2, 7, 7],
                 num_heads=[2, 4, 8, 16], mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 kan_groups=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        # Patch embedding stem: 7x7 conv (stride 4) + rearrange + LayerNorm,
        # as in the official CSWinTransformer.
        self.stage1_conv_embed = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, 7, 4, 2),
            Rearrange('b c h w -> b (h w) c', h=img_size // 4, w=img_size // 4),
            nn.LayerNorm(embed_dim),
        )

        curr_dim = embed_dim
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, int(np.sum(depth)))]

        self.stage1 = nn.ModuleList([
            ParallelCSWinKANBlock(
                dim=curr_dim, num_heads=num_heads[0], reso=img_size // 4,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                split_size=split_size[0], drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[i], kan_groups=kan_groups, norm_layer=norm_layer)
            for i in range(depth[0])
        ])

        self.merge1 = Merge_Block(curr_dim, curr_dim * 2)
        curr_dim *= 2
        self.stage2 = nn.ModuleList([
            ParallelCSWinKANBlock(
                dim=curr_dim, num_heads=num_heads[1], reso=img_size // 8,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                split_size=split_size[1], drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[int(np.sum(depth[:1])) + i], kan_groups=kan_groups,
                norm_layer=norm_layer)
            for i in range(depth[1])
        ])

        self.merge2 = Merge_Block(curr_dim, curr_dim * 2)
        curr_dim *= 2
        self.stage3 = nn.ModuleList([
            ParallelCSWinKANBlock(
                dim=curr_dim, num_heads=num_heads[2], reso=img_size // 16,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                split_size=split_size[2], drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[int(np.sum(depth[:2])) + i], kan_groups=kan_groups,
                norm_layer=norm_layer)
            for i in range(depth[2])
        ])

        self.merge3 = Merge_Block(curr_dim, curr_dim * 2)
        curr_dim *= 2
        self.stage4 = nn.ModuleList([
            ParallelCSWinKANBlock(
                dim=curr_dim, num_heads=num_heads[3], reso=img_size // 32,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                split_size=split_size[-1], drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[int(np.sum(depth[:-1])) + i], kan_groups=kan_groups,
                norm_layer=norm_layer, last_stage=True)
            for i in range(depth[-1])
        ])

        self.norm = norm_layer(curr_dim)
        self.head = nn.Linear(curr_dim, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.head.weight, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x = self.stage1_conv_embed(x)
        for blk in self.stage1:
            x = blk(x)

        for merge, blocks in zip([self.merge1, self.merge2, self.merge3],
                                  [self.stage2, self.stage3, self.stage4]):
            x = merge(x)
            for blk in blocks:
                x = blk(x)

        x = self.norm(x)
        return torch.mean(x, dim=1)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x
