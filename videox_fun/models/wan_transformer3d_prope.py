# Modified from https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

import json
import math
import warnings
import logging
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.distributed as dist

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.single_file_model import FromOriginalModelMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import is_torch_version
from torch import nn, view_as_complex

# for inference only

from ..utils import cfg_skip
from .attention_utils import attention
from .cache_utils import TeaCache
from .wan_camera_adapter import SimpleAdapter, CameraAdapter, MLPAdapter
from .camera_prope import prope_qkv

from utils.dist_utils import all_to_all, gather_forward_no_grad
from utils.ulysses import flash_attention


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


# modified from https://github.com/thu-ml/RIFLEx/blob/main/riflex_utils.py
@amp.autocast(enabled=False)
def get_1d_rotary_pos_embed_riflex(
    pos: Union[np.ndarray, int],
    dim: int,
    theta: float = 10000.0,
    use_real=False,
    k: Optional[int] = None,
    L_test: Optional[int] = None,
    L_test_scale: Optional[int] = None,
):
    """
    RIFLEx: Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim' and the end
    index 'end'. The 'theta' parameter scales the frequencies. The returned tensor contains complex values in complex64
    data type.

    Args:
        dim (`int`): Dimension of the frequency tensor.
        pos (`np.ndarray` or `int`): Position indices for the frequency tensor. [S] or scalar
        theta (`float`, *optional*, defaults to 10000.0):
            Scaling factor for frequency computation. Defaults to 10000.0.
        use_real (`bool`, *optional*):
            If True, return real part and imaginary part separately. Otherwise, return complex numbers.
        k (`int`, *optional*, defaults to None): the index for the intrinsic frequency in RoPE
        L_test (`int`, *optional*, defaults to None): the number of frames for inference
    Returns:
        `torch.Tensor`: Precomputed frequency tensor with complex exponentials. [S, D/2]
    """
    assert dim % 2 == 0

    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)  # type: ignore  # [S]

    freqs = 1.0 / torch.pow(theta,
        torch.arange(0, dim, 2).to(torch.float64).div(dim))

    # === Riflex modification start ===
    # Reduce the intrinsic frequency to stay within a single period after extrapolation (see Eq. (8)).
    # Empirical observations show that a few videos may exhibit repetition in the tail frames.
    # To be conservative, we multiply by 0.9 to keep the extrapolated length below 90% of a single period.
    if k is not None:
        freqs[k-1] = 0.9 * 2 * torch.pi / L_test
    # === Riflex modification end ===
    if L_test_scale is not None:
        freqs[k-1] = freqs[k-1] / L_test_scale

    freqs = torch.outer(pos, freqs)  # type: ignore   # [S, D/2]
    if use_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1).float()  # [S, D]
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1).float()  # [S, D]
        return freqs_cos, freqs_sin
    else:
        # lumina
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64     # [S, D/2]
        return freqs_cis


# Similar to diffusers.pipelines.hunyuandit.pipeline_hunyuandit.get_resize_crop_region_for_grid
def get_resize_crop_region_for_grid(src, tgt_width, tgt_height):
    tw = tgt_width
    th = tgt_height
    h, w = src
    r = h / w
    if r > (th / tw):
        resize_height = th
        resize_width = int(round(th / h * w))
    else:
        resize_width = tw
        resize_height = int(round(tw / w * h))

    crop_top = int(round((th - resize_height) / 2.0))
    crop_left = int(round((tw - resize_width) / 2.0))

    return (crop_top, crop_left), (crop_top + resize_height, crop_left + resize_width)


@amp.autocast(enabled=False)
@torch.compiler.disable()
def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).to(x.dtype)


def rope_apply_qk(q, k, grid_sizes, freqs):
    q = rope_apply(q, grid_sizes, freqs)
    k = rope_apply(k, grid_sizes, freqs)
    return q, k


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x.float()).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, t=0, **kwargs):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x.to(dtype))).view(b, s, n, d)
            k = self.norm_k(self.k(x.to(dtype))).view(b, s, n, d)
            v = self.v(x.to(dtype)).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        q, k = rope_apply_qk(q, k, grid_sizes, freqs)

        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v=v.to(dtype),
            k_lens=seq_lens,
            window_size=self.window_size)
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class PropeSelfAttention(nn.Module):
    """
    Lightweight parallel PRoPE self-attention module.
    
    """

    def __init__(self,
                 dim,
                 attn_dim,
                 num_heads,
                 qk_norm=True,
                 eps=1e-6):
        super().__init__()
        assert attn_dim % num_heads == 0
        self.dim = dim
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads

        # independent q/k/v projections (dim -> attn_dim)
        self.q_proj = nn.Linear(dim, attn_dim)
        self.k_proj = nn.Linear(dim, attn_dim)
        self.v_proj = nn.Linear(dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, dim)

        self.norm_q = WanRMSNorm(attn_dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(attn_dim, eps=eps) if qk_norm else nn.Identity()

        # zero-initialize out_proj for stable residual training
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # per-(arm slot, latent frame) gripper bias MLP; zero-init so cam_self_attn starts as identity
        self.gripper_mlp = nn.Linear(1, self.head_dim)
        nn.init.zeros_(self.gripper_mlp.weight)
        nn.init.zeros_(self.gripper_mlp.bias)

    def _apply_gripper_bias(self, out, arm_grippers):
        """Add a per-(arm slot, latent frame) gripper bias to the attention output.

        out:          [B, L_valid, num_heads_local, head_dim]
        arm_grippers: [B, K, T_lat] (None -> no-op). Heads are split into K contiguous
                      slots (matching prope_qkv); each slot's bias is broadcast over its
                      heads and the frame's spatial patches.
        """
        if arm_grippers is None:
            return out
        K = arm_grippers.shape[1]
        num_heads_local = out.shape[2]
        if num_heads_local % K != 0:
            return out
        heads_per_slot = num_heads_local // K
        T_lat = arm_grippers.shape[2]
        if T_lat == 0 or out.shape[1] % T_lat != 0:
            return out
        patches = out.shape[1] // T_lat
        arm_grippers = arm_grippers.to(out.dtype)
        emb = self.gripper_mlp(arm_grippers.unsqueeze(-1))   # [B, K, T_lat, head_dim]
        emb = emb.repeat_interleave(patches, dim=2)           # [B, K, L_valid, head_dim]
        emb = emb.repeat_interleave(heads_per_slot, dim=1)    # [B, num_heads_local, L_valid, head_dim]
        emb = emb.permute(0, 2, 1, 3)                         # [B, L_valid, num_heads_local, head_dim]
        return out + emb

    def forward(self, x, cam_emb, seq_lens=None, sp_group=None):
        """
        Args:
            x (Tensor): Shape [B, S, D] — input tokens (after norm + modulation).
                        S may be padded to max_seq_len; actual lengths are in seq_lens.
            cam_emb (dict): Camera embedding dict with keys 'viewmats' and 'K'
            seq_lens (Tensor, optional): Shape [B], actual token count per sample
            sp_group: Sequence parallel process group (None for non-SP or inference)
        Returns:
            Tensor: Shape [B, S, D] — prope attention output (zero-padded to match input)
        """
        batch_size, padded_seq_len, dim = x.shape
        num_heads = self.num_heads
        head_dim = self.head_dim

        if sp_group is not None:
            # --- SP path (Ulysses: scatter heads, gather seq) ---
            # x arrives as [B*sp, S_padded/sp, D] from outer all_to_all(scatter_dim=1, gather_dim=0).
            
            # apply PRoPE on the full valid sequence, then all-to-all back.
            # NOTE: N_compressed must be divisible by sp_world_size for this to work.

            # q/k/v projections on local chunk: [B*sp, S_padded/sp, N, head_dim]
            q = self.norm_q(self.q_proj(x)).view(batch_size, padded_seq_len, num_heads, head_dim)
            k = self.norm_k(self.k_proj(x)).view(batch_size, padded_seq_len, num_heads, head_dim)
            v = self.v_proj(x).view(batch_size, padded_seq_len, num_heads, head_dim)

            # Ulysses SP: scatter heads, gather seq
            # [B*sp, S_padded/sp, N, head_dim] → [B*sp, S_padded, N/sp, head_dim]
            q = all_to_all(q, scatter_dim=2, gather_dim=1, group=sp_group)
            k = all_to_all(k, scatter_dim=2, gather_dim=1, group=sp_group)
            v = all_to_all(v, scatter_dim=2, gather_dim=1, group=sp_group)

            # Now we have the full padded sequence; slice out valid tokens.
            full_padded_seq_len = q.shape[1]
            if seq_lens is not None:
                max_valid_len = seq_lens.max().item()
            else:
                max_valid_len = full_padded_seq_len

            q = q[:, :max_valid_len, :, :]
            k = k[:, :max_valid_len, :, :]
            v = v[:, :max_valid_len, :, :]

            num_heads_local = q.shape[2]

            # transpose to [B*sp, N/sp, L_valid, head_dim] for prope_qkv
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # apply PRoPE positional encoding (full valid seq, partial heads)
            q, k, v, apply_fn_o = prope_qkv(
                q, k, v,
                viewmats=cam_emb.get('viewmats'),
                Ks=cam_emb.get('K'),
                left_viewmats=cam_emb.get('left_viewmats'),
                right_viewmats=cam_emb.get('right_viewmats'),
                left_Ks=cam_emb.get('left_Ks'),
                right_Ks=cam_emb.get('right_Ks'),
                arm_viewmats=cam_emb.get('arm_viewmats'),
                arm_Ks=cam_emb.get('arm_Ks'),
            )

            # transpose back to [B*sp, L_valid, N/sp, head_dim] for flash_attention
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # flash attention on full valid seq, partial heads
            out = flash_attention(q, k, v, q_lens=seq_lens, k_lens=seq_lens)

            # apply inverse PRoPE transform
            out = apply_fn_o(out.transpose(1, 2)).transpose(1, 2)

            # add per-arm gripper bias (zero-init gripper_mlp + out_proj)
            out = self._apply_gripper_bias(out, cam_emb.get('arm_grippers'))

            # Zero-pad back to full_padded_seq_len before all-to-all back
            if out.shape[1] < full_padded_seq_len:
                pad = out.new_zeros(batch_size, full_padded_seq_len - out.shape[1], num_heads_local, head_dim)
                out = torch.cat([out, pad], dim=1)

            # all-to-all back: scatter seq, gather heads
            # [B*sp, S_padded, N/sp, head_dim] → [B*sp, S_padded/sp, N, head_dim]
            out = all_to_all(out, scatter_dim=1, gather_dim=2, group=sp_group)

            # project back to dim: [B*sp, S_padded/sp, D]
            out = out.flatten(2)
            out = self.out_proj(out)

        else:
            # --- Non-SP path ---
            # PRoPE requires seqlen % cameras == 0.
            # The padded seqlen does NOT satisfy this, but the actual valid token count
            # (= F_latent * H_patches * W_patches) is always divisible by cameras (= F_latent).
            # Strategy: extract valid tokens, apply PRoPE + attention, then zero-pad back.
            if seq_lens is not None:
                max_valid_len = seq_lens.max().item()
            else:
                max_valid_len = padded_seq_len

            # Slice out valid tokens: [B, max_valid_len, D]
            x_valid = x[:, :max_valid_len, :]

            # q/k/v projections: [B, L, N, D]
            q = self.norm_q(self.q_proj(x_valid)).view(batch_size, max_valid_len, num_heads, head_dim)
            k = self.norm_k(self.k_proj(x_valid)).view(batch_size, max_valid_len, num_heads, head_dim)
            v = self.v_proj(x_valid).view(batch_size, max_valid_len, num_heads, head_dim)

            # transpose to [B, N, L, D] for prope_qkv
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # apply PRoPE positional encoding
            q, k, v, apply_fn_o = prope_qkv(
                q, k, v,
                viewmats=cam_emb.get('viewmats'),
                Ks=cam_emb.get('K'),
                left_viewmats=cam_emb.get('left_viewmats'),
                right_viewmats=cam_emb.get('right_viewmats'),
                left_Ks=cam_emb.get('left_Ks'),
                right_Ks=cam_emb.get('right_Ks'),
                arm_viewmats=cam_emb.get('arm_viewmats'),
                arm_Ks=cam_emb.get('arm_Ks'),
            )

            # attention: expects [B, L, N, D]
            out = attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v=v.transpose(1, 2),
            )

            # apply inverse PRoPE transform
            out = apply_fn_o(out.transpose(1, 2)).transpose(1, 2)

            # add per-arm gripper bias (zero-init gripper_mlp + out_proj)
            out = self._apply_gripper_bias(out, cam_emb.get('arm_grippers'))

            # project back to dim: [B, L_valid, D]
            out = out.flatten(2)
            out = self.out_proj(out)

            # Zero-pad back to padded_seq_len to match input shape
            if out.shape[1] < padded_seq_len:
                pad = out.new_zeros(batch_size, padded_seq_len - out.shape[1], dim)
                out = torch.cat([out, pad], dim=1)

        return out

class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)

        # compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img.to(dtype))).view(b, -1, n, d)
        v_img = self.v_img(context_img.to(dtype)).view(b, -1, n, d)

        img_x = attention(
            q.to(dtype), 
            k_img.to(dtype), 
            v_img.to(dtype), 
            k_lens=None
        )
        img_x = img_x.to(dtype)
        # compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):
    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        # compute attention
        x = attention(q.to(dtype), k.to(dtype), v.to(dtype), k_lens=context_lens)
        # output
        x = x.flatten(2)
        x = self.o(x.to(dtype))
        return x


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
    'cross_attn': WanCrossAttention,
}


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 **kwargs):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.add_control_adapter = kwargs.get('add_control_adapter', False)
        self.cam_method = kwargs.get('cam_method', None)
        self.attn_compress = kwargs.get('attn_compress', 2)
        self.layer_idx = kwargs.get('layer_idx', None)
        cam_self_attn_layers = kwargs.get('cam_self_attn_layers', None)

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # parallel PRoPE self-attention branch (v2 design)
        # Only inject cam_self_attn at specified layers (cam_self_attn_layers).
        # If cam_self_attn_layers is None, inject at all layers.
        add_cam_attn = self.add_control_adapter and self.cam_method == 'prope'
        if add_cam_attn and cam_self_attn_layers is not None:
            add_cam_attn = self.layer_idx in cam_self_attn_layers
        if add_cam_attn:
            self.cam_self_attn = PropeSelfAttention(
                dim,
                dim // self.attn_compress,
                num_heads // self.attn_compress,
                qk_norm=qk_norm,
                eps=eps,
            )

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        dtype=torch.bfloat16,
        t=0,
        group=None,
        cam_emb=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        if e.dim() > 3:
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
            e = [e.squeeze(2) for e in e]
        else:
            e = (self.modulation + e).chunk(6, dim=1)

        # self-attention (RoPE branch)
        temp_x = self.norm1(x) * (1 + e[1]) + e[0]
        temp_x = temp_x.to(dtype)

        y = self.self_attn(temp_x, seq_lens, grid_sizes, freqs, dtype, group=group)

        # parallel PRoPE branch (v2 design)
        if hasattr(self, 'cam_self_attn') and cam_emb is not None:
            y = y + self.cam_self_attn(temp_x, cam_emb, seq_lens=seq_lens, sp_group=group)

        x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            # cross-attention
            x = x + self.cross_attn(self.norm3(x), context, context_lens, dtype)

            # ffn function
            temp_x = self.norm2(x) * (1 + e[4]) + e[3]
            temp_x = temp_x.to(dtype)

            y = self.ffn(temp_x)
            x = x + y * e[5]
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        if e.dim() > 2:
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            e = [e.squeeze(2) for e in e]
        else:
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        
        x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens



class WanTransformer3DModel(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=True,
        control_adapter_type="baseline",
        in_dim_control_adapter=24,
        downscale_factor_control_adapter=8,
        add_ref_conv=False,
        in_dim_ref_conv=16,
        cross_attn_type=None,
        cam_method='prope',
        attn_compress=2,
        cam_self_attn_layers=None,
        traning=False,
    ):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        self.training = traning

        # assert model_type in ['t2v', 'i2v', 'ti2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        if cross_attn_type is None:
            if model_type == "t2v":
                cross_attn_type = 't2v_cross_attn'
            else:
                cross_attn_type = 'i2v_cross_attn'
            # else:
                # cross_attn_type = "cross_attn"

        attn_class = WanAttentionBlock # by default use WanAttentionBlock
        logging.info(f"add_control_adapter: {add_control_adapter}")
        
        self.control_adapter = None
        self.camera_projection = None

        self.blocks = nn.ModuleList([
            attn_class(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps,
                              add_control_adapter=add_control_adapter,
                              cam_method=cam_method,
                              attn_compress=attn_compress,
                              layer_idx=layer_idx,
                              cam_self_attn_layers=cam_self_attn_layers)
            for layer_idx in range(num_layers)
        ])
        for layer_idx, block in enumerate(self.blocks):
            block.self_attn.layer_idx = layer_idx
            block.self_attn.num_layers = self.num_layers

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.d = d
        self.dim = dim
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6))
            ],
            dim=1
        )

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        self.cam_method = cam_method

        if add_ref_conv:
            self.ref_conv = nn.Conv2d(in_dim_ref_conv, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.ref_conv = None

        self.teacache = None
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None
        self.gradient_checkpointing = False

        self.sp_world_size = 1
        self.sp_world_rank = 0
        self.sp_group = None

        self.customize_initialize_weights()
    
    def customize_initialize_weights(self):
        self.init_weights()

        # Re-zero cam_self_attn out_proj + gripper_mlp after init_weights (xavier on all nn.Linear)
        for blk in self.blocks:
            if hasattr(blk, 'cam_self_attn'):
                nn.init.zeros_(blk.cam_self_attn.out_proj.weight)
                nn.init.zeros_(blk.cam_self_attn.out_proj.bias)
                nn.init.zeros_(blk.cam_self_attn.gripper_mlp.weight)
                nn.init.zeros_(blk.cam_self_attn.gripper_mlp.bias)

        if self.camera_projection is not None:
            nn.init.constant(self.camera_projection[1].weight, 0)
            nn.init.constant(self.camera_projection[1].bias, 0)

            for blk in self.blocks:
                blk.camera_modulation.data.zero_()

    def _set_gradient_checkpointing(self, *args, **kwargs):
        if "value" in kwargs:
            self.gradient_checkpointing = kwargs["value"]
            if hasattr(self, "motioner") and hasattr(self.motioner, "gradient_checkpointing"):
                self.motioner.gradient_checkpointing = kwargs["value"]
        elif "enable" in kwargs:
            self.gradient_checkpointing = kwargs["enable"]
            if hasattr(self, "motioner") and hasattr(self.motioner, "gradient_checkpointing"):
                self.motioner.gradient_checkpointing = kwargs["enable"]
        else:
            raise ValueError("Invalid set gradient checkpointing")

    def enable_teacache(
        self,
        coefficients,
        num_steps: int,
        rel_l1_thresh: float,
        num_skip_start_steps: int = 0,
        offload: bool = True,
    ):
        self.teacache = TeaCache(
            coefficients, num_steps, rel_l1_thresh=rel_l1_thresh, num_skip_start_steps=num_skip_start_steps, offload=offload
        )

    def share_teacache(
        self,
        transformer = None,
    ):
        self.teacache = transformer.teacache

    def disable_teacache(self):
        self.teacache = None

    def enable_cfg_skip(self, cfg_skip_ratio, num_steps):
        if cfg_skip_ratio != 0:
            self.cfg_skip_ratio = cfg_skip_ratio
            self.current_steps = 0
            self.num_inference_steps = num_steps
        else:
            self.cfg_skip_ratio = None
            self.current_steps = 0
            self.num_inference_steps = None

    def share_cfg_skip(
        self,
        transformer = None,
    ):
        self.cfg_skip_ratio = transformer.cfg_skip_ratio
        self.current_steps = transformer.current_steps
        self.num_inference_steps = transformer.num_inference_steps

    def disable_cfg_skip(self):
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None

    def enable_riflex(
        self,
        k = 6,
        L_test = 66,
        L_test_scale = 4.886,
    ):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                get_1d_rotary_pos_embed_riflex(1024, self.d - 4 * (self.d // 6), use_real=False, k=k, L_test=L_test, L_test_scale=L_test_scale),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def disable_riflex(self):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                rope_params(1024, self.d - 4 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def enable_multi_gpus_inference(self):
        raise NotImplementedError(
            "Sequence parallel inference is unavailable in this release. "
            "Use one complete model per GPU with sample-level worker parallelism."
        )

    # @cfg_skip()
    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        y_camera=None,
        full_ref=None,
        subject_ref=None,
        cond_flag=True,
        dtype=torch.bfloat16,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x
            cond_flag (`bool`, *optional*, defaults to True):
                Flag to indicate whether to forward the condition input

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        device = self.patch_embedding.weight.device
        dtype = x[0].dtype
        if self.freqs.device != device and torch.device(type="meta") != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        # add control adapter

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long, device=device) for u in x])

        x = [u.flatten(2).transpose(1, 2) for u in x]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long, device=device)
        if self.sp_world_size > 1:
            seq_len = int(math.ceil(seq_len / self.sp_world_size)) * self.sp_world_size
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        # print(f"seq_len: {seq_len} t.shape: {t.shape}")
        with amp.autocast(dtype=torch.float32):
            if t.dim() != 1:
                if t.size(1) < seq_len:
                    pad_size = seq_len - t.size(1)
                    last_elements = t[:, -1].unsqueeze(1)
                    padding = last_elements.repeat(1, pad_size)
                    t = torch.cat([t, padding], dim=1)
                bt = t.size(0)
                ft = t.flatten()
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim,
                                            ft).unflatten(0, (bt, seq_len)).float())
                e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            else:
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t).float())
                e0 = self.time_projection(e).unflatten(1, (6, self.dim))

            # assert e.dtype == torch.float32 and e0.dtype == torch.float32
            # e0 = e0.to(dtype)
            # e = e.to(dtype)

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        # if clip_fea is not None:
        #     context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
        #     context = torch.concat([context_clip, context], dim=1)

        # Context Parallel
        if self.sp_world_size > 1:

            if self.sp_group is not None:
            
                x = all_to_all(x, scatter_dim=1, gather_dim=0, group=self.sp_group)
                e0 = all_to_all(e0, scatter_dim=1, gather_dim=0, group=self.sp_group)
                e = all_to_all(e, scatter_dim=1, gather_dim=0, group=self.sp_group)
                
                # if c_e is not None:
                #     c_e = all_to_all(c_e, scatter_dim=1, gather_dim=0, group=self.sp_group)

                context = gather_forward_no_grad(context, dim=0, group=self.sp_group)
                seq_lens = gather_forward_no_grad(seq_lens, dim=0, group=self.sp_group)
                grid_sizes = gather_forward_no_grad(grid_sizes, dim=0, group=self.sp_group)
               
                # gather cam_emb (y_camera) in batch dimension to match x
                if y_camera is not None and isinstance(y_camera, dict):
                    y_camera = {
                        key: gather_forward_no_grad(val, dim=0, group=self.sp_group)
                        if isinstance(val, torch.Tensor) else val
                        for key, val in y_camera.items()
                    }
            
            else:
                # For inference, follow VideoXFun
                x = torch.chunk(x, self.sp_world_size, dim=1)[self.sp_world_rank]
                if t.dim() != 1:
                    e0 = torch.chunk(e0, self.sp_world_size, dim=1)[self.sp_world_rank]
                    e = torch.chunk(e, self.sp_world_size, dim=1)[self.sp_world_rank]

                # if c_e is not None:
                #     c_e = torch.chunk(c_e, self.sp_world_size, dim=1)[self.sp_world_rank]

        # Unpack cam_emb dict into individual tensors for gradient checkpointing compatibility.
        # torch.utils.checkpoint does not correctly track tensors nested inside dicts,
        # which causes NCCL all-to-all desync during recomputation.
        if y_camera is not None and isinstance(y_camera, dict):
            cam_viewmats = y_camera.get('viewmats')
            cam_K = y_camera.get('K')
            cam_left_viewmats = y_camera.get('left_viewmats')
            cam_right_viewmats = y_camera.get('right_viewmats')
            cam_left_Ks = y_camera.get('left_Ks')
            cam_right_Ks = y_camera.get('right_Ks')
            cam_arm_viewmats = y_camera.get('arm_viewmats')
            cam_arm_grippers = y_camera.get('arm_grippers')
        else:
            cam_viewmats = None
            cam_K = None
            cam_left_viewmats = None
            cam_right_viewmats = None
            cam_left_Ks = None
            cam_right_Ks = None
            cam_arm_viewmats = None
            cam_arm_grippers = None

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                def create_custom_forward(module, sp_group):
                    def custom_forward(x, e, seq_lens, grid_sizes, freqs, context, context_lens, dtype, t, cam_viewmats, cam_K, cam_left_viewmats, cam_right_viewmats, cam_left_Ks, cam_right_Ks, cam_arm_viewmats, cam_arm_grippers):
                        cam_emb = None
                        if cam_viewmats is not None:
                            cam_emb = {'viewmats': cam_viewmats, 'K': cam_K}
                            if cam_left_viewmats is not None:
                                cam_emb['left_viewmats'] = cam_left_viewmats
                                cam_emb['right_viewmats'] = cam_right_viewmats
                            if cam_left_Ks is not None:
                                cam_emb['left_Ks'] = cam_left_Ks
                                cam_emb['right_Ks'] = cam_right_Ks
                        if cam_arm_viewmats is not None:
                            cam_emb = cam_emb or {}
                            cam_emb['arm_viewmats'] = cam_arm_viewmats
                            if cam_arm_grippers is not None:
                                cam_emb['arm_grippers'] = cam_arm_grippers
                        return module(x, e=e, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=freqs,
                                      context=context, context_lens=context_lens, dtype=dtype, t=t,
                                      group=sp_group, cam_emb=cam_emb)
                    return custom_forward
                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block, self.sp_group),
                    x,
                    e0,
                    seq_lens,
                    grid_sizes,
                    self.freqs,
                    context,
                    context_lens,
                    dtype,
                    t,
                    cam_viewmats,
                    cam_K,
                    cam_left_viewmats,
                    cam_right_viewmats,
                    cam_left_Ks,
                    cam_right_Ks,
                    cam_arm_viewmats,
                    cam_arm_grippers,
                    **ckpt_kwargs,
                )
            else:
                cam_emb_dict = None
                if cam_viewmats is not None:
                    cam_emb_dict = {'viewmats': cam_viewmats, 'K': cam_K}
                    if cam_left_viewmats is not None:
                        cam_emb_dict['left_viewmats'] = cam_left_viewmats
                        cam_emb_dict['right_viewmats'] = cam_right_viewmats
                    if cam_left_Ks is not None:
                        cam_emb_dict['left_Ks'] = cam_left_Ks
                        cam_emb_dict['right_Ks'] = cam_right_Ks
                if cam_arm_viewmats is not None:
                    cam_emb_dict = cam_emb_dict or {}
                    cam_emb_dict['arm_viewmats'] = cam_arm_viewmats
                    if cam_arm_grippers is not None:
                        cam_emb_dict['arm_grippers'] = cam_arm_grippers
                kwargs = dict(
                    e=e0,
                    seq_lens=seq_lens,
                    grid_sizes=grid_sizes,
                    freqs=self.freqs,
                    context=context,
                    context_lens=context_lens,
                    dtype=dtype,
                    t=t,
                    group=self.sp_group,
                    cam_emb=cam_emb_dict,
                )
                x = block(x, **kwargs)

        # head
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            def create_custom_forward(module):
                def custom_forward(*inputs):
                    return module(*inputs)

                return custom_forward
            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
            x = torch.utils.checkpoint.checkpoint(create_custom_forward(self.head), x, e, **ckpt_kwargs)
        else:
            x = self.head(x, e)

        # During training, return raw patch tokens [B, S, D] for loss computation.
        # During inference (self.training is False), unpatchify to [B, C, F, H, W].
        if self.training:
            return x

        if self.sp_group is None:
            # None for inference, following VideoXFun 
            if self.sp_world_size > 1:
                x = self.all_gather(x, dim=1)
            # unpatchify
            x = self.unpatchify(x, grid_sizes)
            x = torch.stack(x)

        return x


    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)

    @classmethod
    def from_pretrained(
        cls, pretrained_model_path, subfolder=None, transformer_additional_kwargs=None,
        low_cpu_mem_usage=False, torch_dtype=torch.bfloat16
    ):
        from contextlib import nullcontext
        from utils.local_checkpoint import (
            load_local_checkpoint_directory, load_state_dict_strict, local_path,
        )

        checkpoint_path = local_path(pretrained_model_path, directory=True)
        if subfolder is not None:
            checkpoint_path = local_path(checkpoint_path / subfolder, directory=True)
        config_file = local_path(checkpoint_path / 'config.json')
        with config_file.open(encoding='utf-8') as handle:
            config = json.load(handle)
        additional_kwargs = dict(transformer_additional_kwargs or {})
        for source_key, target_key in additional_kwargs.pop('dict_mapping', {}).items():
            additional_kwargs[target_key] = config[source_key]
        state_dict = load_local_checkpoint_directory(checkpoint_path)

        if low_cpu_mem_usage:
            from accelerate import init_empty_weights
            context = init_empty_weights()
        else:
            context = nullcontext()
        with context:
            model = cls.from_config(config, **additional_kwargs)
        if low_cpu_mem_usage and torch_dtype is not None:
            for key, value in state_dict.items():
                if value.is_floating_point():
                    state_dict[key] = value.to(dtype=torch_dtype)
        load_state_dict_strict(
            model, state_dict, source=checkpoint_path, assign=low_cpu_mem_usage,
        )
        return model.to(dtype=torch_dtype) if torch_dtype is not None else model


class Wan2_2Transformer3DModel(WanTransformer3DModel):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True
    
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=False,
        in_dim_control_adapter=24,
        downscale_factor_control_adapter=8,
        add_ref_conv=False,
        control_adapter_type="baseline",
        in_dim_ref_conv=16,
        cross_attn_type="cross_attn",
        cam_method='prope',
        attn_compress=2,
        cam_self_attn_layers=None,
        traning=False,
    ):
        r"""
        Initialize the diffusion model backbone.
        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """
        super().__init__(
            model_type=model_type,
            patch_size=patch_size,
            text_len=text_len,
            in_dim=in_dim,
            dim=dim,
            ffn_dim=ffn_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            window_size=window_size,
            qk_norm=qk_norm,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            in_channels=in_channels,
            hidden_size=hidden_size,
            add_control_adapter=add_control_adapter,
            control_adapter_type=control_adapter_type,
            in_dim_control_adapter=in_dim_control_adapter,
            downscale_factor_control_adapter=downscale_factor_control_adapter,
            add_ref_conv=add_ref_conv,
            in_dim_ref_conv=in_dim_ref_conv,
            cross_attn_type=cross_attn_type,
            cam_method=cam_method,
            attn_compress=attn_compress,
            cam_self_attn_layers=cam_self_attn_layers,
            traning=traning,
        )
        
        if hasattr(self, "img_emb"):
            del self.img_emb
