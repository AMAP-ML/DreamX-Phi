# MIT License
#
# Copyright (c) Authors of
# "PRoPE: Projective Positional Encoding for Multiview Transformers"
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# How to use PRoPE attention for self-attention:
#
# 1. Easiest way (fast):
#    attn = PropeDotProductAttention(...)
#    o = attn(q, k, v, viewmats, Ks)
#
# 2. More flexible way (fast):
#    attn = PropeDotProductAttention(...)
#    attn._precompute_and_cache_apply_fns(viewmats, Ks)
#    q = attn._apply_to_q(q)
#    k = attn._apply_to_kv(k)
#    v = attn._apply_to_kv(v)
#    o = F.scaled_dot_product_attention(q, k, v, **kwargs)
#    o = attn._apply_to_o(o)
#
# 3. The most flexible way (but slower because repeated computation of RoPE coefficients):
#    o = prope_dot_product_attention(q, k, v, ...)
#
# How to use PRoPE attention for cross-attention:
#
#    attn_src = PropeDotProductAttention(...)
#    attn_tgt = PropeDotProductAttention(...)
#    attn_src._precompute_and_cache_apply_fns(viewmats_src, Ks_src)
#    attn_tgt._precompute_and_cache_apply_fns(viewmats_tgt, Ks_tgt)
#    q_src = attn_src._apply_to_q(q_src)
#    k_tgt = attn_tgt._apply_to_kv(k_tgt)
#    v_tgt = attn_tgt._apply_to_kv(v_tgt)
#    o_src = F.scaled_dot_product_attention(q_src, k_tgt, v_tgt, **kwargs)
#    o_src = attn_src._apply_to_o(o_src)

from functools import partial
from typing import Callable, Optional, Tuple, List

import torch
import torch.nn.functional as F


def prope_qkv(
    q: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
    k: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
    v: torch.Tensor,  # (batch, num_heads, seqlen, head_dim)
    *,
    viewmats: Optional[torch.Tensor] = None,  # (batch, cameras, 4, 4)
    Ks: Optional[torch.Tensor] = None,  # (batch, cameras, 3, 3)
    left_viewmats: Optional[torch.Tensor] = None,  # (batch, cameras, 4, 4)
    right_viewmats: Optional[torch.Tensor] = None,  # (batch, cameras, 4, 4)
    left_Ks: Optional[torch.Tensor] = None,  # (batch, cameras, 3, 3)
    right_Ks: Optional[torch.Tensor] = None,  # (batch, cameras, 3, 3)
    arm_viewmats: Optional[torch.Tensor] = None,  # (batch, K_slots, cameras, 4, 4)
    arm_Ks: Optional[torch.Tensor] = None,  # (batch, K_slots, cameras, 3, 3)
    mask: Optional[torch.Tensor] = None,
    kv_cache=None,
    is_cache: bool = False,
    debug: bool = False,
    **kwargs,
) -> torch.Tensor:
    """PRoPE-style positional encoding for Q/K/V.

    Dual-arm mode: when left_viewmats and right_viewmats are both provided,
    the heads are split in half — the first half uses left_viewmats (+ left_Ks)
    and the second half uses right_viewmats (+ right_Ks).

    Single-arm / camera mode: when only viewmats is provided (original behavior),
    all heads share the same projection matrix.
    """
    (batch, num_heads, seqlen, head_dim) = q.shape
    assert q.shape == k.shape == v.shape

    # Multi-arm mode (new): a fixed number K of arm slots, each mapped to a CONTIGUOUS block of
    # heads (head -> slot is fixed, independent of how many arms are actually present, so identity
    # is stable). Empty slots are filled by identity viewmats upstream, so their head block reduces
    # to a plain (PRoPE-free) attention head — no explicit mask needed here. Single attention pass.
    if arm_viewmats is not None:
        num_slots = arm_viewmats.shape[1]
        assert num_heads % num_slots == 0, (
            f"num_heads={num_heads} must be divisible by num_arm_slots={num_slots} "
            "(under SP this is cam_self_attn_num_heads/sp_size)."
        )
        heads_per_slot = num_heads // num_slots
        shared_kwargs = dict(head_dim=head_dim)
        q_parts, k_parts, v_parts, o_fns = [], [], [], []
        for s in range(num_slots):
            h0, h1 = s * heads_per_slot, (s + 1) * heads_per_slot
            Ks_s = arm_Ks[:, s] if arm_Ks is not None else None
            fn_q_s, fn_kv_s, fn_o_s = _prepare_apply_fns_all_dim(
                viewmats=arm_viewmats[:, s], Ks=Ks_s, **shared_kwargs)
            q_parts.append(fn_q_s(q[:, h0:h1]))
            k_parts.append(fn_kv_s(k[:, h0:h1]))
            v_parts.append(fn_kv_s(v[:, h0:h1]))
            o_fns.append((h0, h1, fn_o_s))

        query = torch.cat(q_parts, dim=1)
        key = torch.cat(k_parts, dim=1)
        value = torch.cat(v_parts, dim=1)

        def apply_fn_o(output):
            return torch.cat([fn_o(output[:, h0:h1]) for (h0, h1, fn_o) in o_fns], dim=1)

        return query, key, value, apply_fn_o

    use_dual_arm = left_viewmats is not None and right_viewmats is not None

    if use_dual_arm:
        assert num_heads % 2 == 0, f"num_heads={num_heads} must be even for dual-arm split"
        half_heads = num_heads // 2

        q_left, q_right = q[:, :half_heads], q[:, half_heads:]
        k_left, k_right = k[:, :half_heads], k[:, half_heads:]
        v_left, v_right = v[:, :half_heads], v[:, half_heads:]

        shared_kwargs = dict(head_dim=head_dim)
        fn_q_L, fn_kv_L, fn_o_L = _prepare_apply_fns_all_dim(
            viewmats=left_viewmats, Ks=left_Ks, **shared_kwargs)
        fn_q_R, fn_kv_R, fn_o_R = _prepare_apply_fns_all_dim(
            viewmats=right_viewmats, Ks=right_Ks, **shared_kwargs)

        query = torch.cat([fn_q_L(q_left), fn_q_R(q_right)], dim=1)
        key = torch.cat([fn_kv_L(k_left), fn_kv_R(k_right)], dim=1)
        value = torch.cat([fn_kv_L(v_left), fn_kv_R(v_right)], dim=1)

        def apply_fn_o(output):
            o_left, o_right = output[:, :half_heads], output[:, half_heads:]
            return torch.cat([fn_o_L(o_left), fn_o_R(o_right)], dim=1)

        return query, key, value, apply_fn_o

    # Original single-viewmat path
    cameras = viewmats.shape[1]
    assert viewmats.shape == (batch, cameras, 4, 4)
    assert Ks is None or Ks.shape == (batch, cameras, 3, 3)

    apply_fn_q, apply_fn_kv, apply_fn_o = _prepare_apply_fns_all_dim(
        head_dim=head_dim,
        viewmats=viewmats,
        Ks=Ks,
    )

    query = apply_fn_q(q)
    key = apply_fn_kv(k)
    value = apply_fn_kv(v)

    return query, key, value, apply_fn_o


def _prepare_apply_fns_all_dim(
    head_dim: int,  # Q/K/V will have this last dimension
    viewmats: torch.Tensor,  # (batch, cameras, 4, 4)
    Ks: Optional[torch.Tensor],  # (batch, cameras, 3, 3)
) -> Tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    """Prepare transforms for PRoPE-style positional encoding."""
    device = viewmats.device
    (batch, cameras, _, _) = viewmats.shape

    # Normalize camera intrinsics.
    if Ks is not None:
        Ks_norm = torch.zeros_like(Ks)
        Ks_norm[..., 0, 0] = Ks[..., 0, 0]
        Ks_norm[..., 1, 1] = Ks[..., 1, 1]
        Ks_norm[..., 0, 2] = 0
        Ks_norm[..., 1, 2] = 0
        Ks_norm[..., 2, 2] = 1.0
        Ks_norm = Ks_norm.to(dtype=Ks.dtype)
        del Ks

        # if debug:
        #     print(f'Using Prope formula for P !!!!!!!!!!!')

        # Compute the camera projection matrices we use in PRoPE.
        # - K is an `image<-camera` transform.
        # - viewmats is a `camera<-world` transform.
        # - P = lift(K) @ viewmats is an `image<-world` transform.
        P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks_norm), viewmats)
        P_T = P.transpose(-1, -2).to(dtype=viewmats.dtype)
        P_inv = torch.einsum(
            "...ij,...jk->...ik",
            _invert_SE3(viewmats),
            _lift_K(_invert_K(Ks_norm)),
        ).to(dtype=viewmats.dtype)

    else:
        # GTA formula. P is `camera<-world` transform.
        # print(f'Using GTA formula for P !!!!!!!!!!!')
        # print(f'viewmats: {viewmats}')
        P = viewmats
        P_T = P.transpose(-1, -2)
        P_inv = _invert_SE3(viewmats)

    assert P.shape == P_inv.shape == (batch, cameras, 4, 4)

    # # # Debug
    # print(f'P range: [{P.min():.4f}, {P.max():.4f}]')
    # print(f'P_inv range: [{P_inv.min():.4f}, {P_inv.max():.4f}]')
    # print(f'P_T range: [{P_T.min():.4f}, {P_T.max():.4f}]')
    # # print(f'P_inv has inf: {P_inv.isinf().any()}, has nan: {P_inv.isnan().any()}')

    # Block-diagonal transforms to the inputs and outputs of the attention operator.
    assert head_dim % 4 == 0
    transforms_q = [
        (partial(_apply_tiled_projmat, matrix=P_T), head_dim),
    ]
    transforms_kv = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim),
    ]
    transforms_o = [
        (partial(_apply_tiled_projmat, matrix=P), head_dim),
    ]

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_kv = partial(_apply_block_diagonal, func_size_pairs=transforms_kv)
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)
    return apply_fn_q, apply_fn_kv, apply_fn_o


# def _apply_tiled_projmat(
#     feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
#     matrix: torch.Tensor,  # (batch, cameras, D, D)
# ) -> torch.Tensor:
#     """Apply projection matrix to features."""
#     # - seqlen => (cameras, patches_x * patches_y)
#     # - feat_dim => (feat_dim // 4, 4)
#     (batch, num_heads, seqlen, feat_dim) = feats.shape
#     cameras = matrix.shape[1]
#     assert seqlen >= cameras and seqlen % cameras == 0
#     D = matrix.shape[-1]
#     assert matrix.shape == (batch, cameras, D, D)
#     assert feat_dim % D == 0
#     return torch.einsum(
#         "bcij,bncpkj->bncpki",
#         matrix,
#         feats.reshape((batch, num_heads, cameras, -1, feat_dim // D, D)),
#     ).reshape(feats.shape)


def _apply_tiled_projmat(
    feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    matrix: torch.Tensor,  # (batch, cameras, D, D) or (batch, seqlen, D, D)
) -> torch.Tensor:
    """Apply projection matrix to features."""
    # - seqlen => (cameras, patches_x * patches_y)
    # - feat_dim => (feat_dim // 4, 4)
    (batch, num_heads, seqlen, feat_dim) = feats.shape
    D = matrix.shape[-1]
    assert feat_dim % D == 0, f"feat_dim={feat_dim} must be divisible by D={D}"

    if matrix.shape[1] == seqlen:
        # Per-ray projection: matrix shape [B, seqlen, D, D]
        feats_ = feats.view(batch, num_heads, seqlen, feat_dim // D, D)
        out = torch.einsum("btij,bntpj->bntpi", matrix, feats_)
        return out.reshape(feats.shape)

    # Per-camera projection (original implementation)
    cameras = matrix.shape[1]
    assert seqlen > cameras and seqlen % cameras == 0
    assert matrix.shape == (batch, cameras, D, D)
    assert feat_dim % D == 0
    return torch.einsum(
        "bcij,bncpkj->bncpki",
        matrix,
        feats.reshape((batch, num_heads, cameras, -1, feat_dim // D, D)),
    ).reshape(feats.shape)


def _apply_block_diagonal(
    feats: torch.Tensor,  # (..., dim)
    func_size_pairs: List[Tuple[Callable[[torch.Tensor], torch.Tensor], int]],
) -> torch.Tensor:
    """Apply a block-diagonal function to an input array.

    Each function is specified as a tuple with form:

        ((Tensor) -> Tensor, int)

    Where the integer is the size of the input to the function.
    """
    funcs, block_sizes = zip(*func_size_pairs)
    assert feats.shape[-1] == sum(block_sizes)
    x_blocks = torch.split(feats, block_sizes, dim=-1)
    out = torch.cat(
        [f(x_block) for f, x_block in zip(funcs, x_blocks)],
        dim=-1,
    )
    assert out.shape == feats.shape, "Input/output shapes should match."
    return out


def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    out = out.to(dtype=transforms.dtype)
    return out


def _lift_K(Ks: torch.Tensor) -> torch.Tensor:
    """Lift 3x3 matrices to homogeneous 4x4 matrices."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros(Ks.shape[:-2] + (4, 4), device=Ks.device)
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    out = out.to(dtype=Ks.dtype)
    return out


def _invert_K(Ks: torch.Tensor) -> torch.Tensor:
    """Invert 3x3 intrinsics matrices. Assumes no skew."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros_like(Ks)
    out[..., 0, 0] = 1.0 / Ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / Ks[..., 1, 1]
    out[..., 0, 2] = -Ks[..., 0, 2] / Ks[..., 0, 0]
    out[..., 1, 2] = -Ks[..., 1, 2] / Ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    out = out.to(dtype=Ks.dtype)
    return out
