import copy
import math
from typing import Any, Dict

import torch
import torch.nn as nn
from diffusers.utils import is_torch_version
from einops import rearrange

from utils.dist_utils import all_to_all, gather_forward_no_grad
from utils.sequence_parallel import rope_apply as sp_rope_apply
from utils.ulysses import distributed_attention

from .attention_utils import attention
from .wan_transformer3d import rope_apply_qk, sinusoidal_embedding_1d
from ..utils.lora_utils import lora_forward_enabled


class FlowStreamModule(nn.Module):
    """Patch embedding and output head for the encoded optical-flow stream."""

    def __init__(self, transformer):
        super().__init__()
        self.patch_size = tuple(transformer.patch_size)
        self.flow_patch_embedding = copy.deepcopy(transformer.patch_embedding)
        self.flow_head = copy.deepcopy(transformer.head)

    def patchify(self, flow_latent):
        return self.flow_patch_embedding(flow_latent)

    def apply_head(self, flow_tokens, t):
        return self.flow_head(flow_tokens, t)

    def unpatchify(self, x, grid_sizes):
        c = self.flow_head.head.out_features // math.prod(self.patch_size)
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out


def init_flow_stream(transformer):
    return FlowStreamModule(transformer)


def attach_dual_stream_block_forward(transformer):
    for block in transformer.blocks:
        if getattr(block, "_wan_dual_stream_forward_attached", False):
            continue
        object.__setattr__(block, "_wan_single_stream_forward", block.forward)
        block.forward = wan22_dual_stream_block_forward.__get__(block, block.__class__)
        object.__setattr__(block, "_wan_dual_stream_forward_attached", True)


def attach_flow_stream_forward(transformer, flow_stream, lora_rgb_only=False):
    object.__setattr__(transformer, "_flow_stream", flow_stream)
    attach_dual_stream_block_forward(transformer)
    object.__setattr__(transformer, "_lora_rgb_only", bool(lora_rgb_only))
    for block in transformer.blocks:
        # Block weights stay shared; only the live LoRA delta is bypassed on flow calls.
        object.__setattr__(block, "_lora_rgb_only", bool(lora_rgb_only))
    transformer.forward = wan22_dual_stream_forward.__get__(transformer, transformer.__class__)


def wan22_dual_stream_forward(
    self,
    x,
    flow_x,
    t,
    context,
    seq_len,
    flow_t=None,
    y=None,
    y_camera=None,
    return_rgb_hidden_layer=None,
    **kwargs,
):
    if y is not None:
        raise ValueError("Dual-stream flow SFT does not support y/control concatenation.")
    flow_stream = getattr(self, "_flow_stream", None)
    if flow_stream is None:
        raise RuntimeError("Dual-stream forward requires attach_flow_stream_forward(...).")
    return model_fn_wan22_dual_stream(
        transformer=self,
        flow_stream=flow_stream,
        x=x,
        flow_x=flow_x,
        t=t,
        context=context,
        seq_len=seq_len,
        flow_t=flow_t,
        y_camera=y_camera,
        return_rgb_hidden_layer=return_rgb_hidden_layer,
    )


def wan22_dual_stream_block_forward(
    self,
    rgb_x,
    flow_x,
    rgb_e,
    flow_e,
    rgb_seq_lens,
    flow_seq_lens,
    rgb_grid_sizes,
    flow_grid_sizes,
    freqs,
    context,
    context_lens,
    dtype,
    group,
    cam_viewmats=None,
    cam_K=None,
    cam_left_viewmats=None,
    cam_right_viewmats=None,
    cam_left_Ks=None,
    cam_right_Ks=None,
    cam_arm_viewmats=None,
    cam_arm_grippers=None,
):
    return _dual_stream_block(
        self,
        rgb_x,
        flow_x,
        rgb_e,
        flow_e,
        rgb_seq_lens,
        flow_seq_lens,
        rgb_grid_sizes,
        flow_grid_sizes,
        freqs,
        context,
        context_lens,
        dtype,
        group,
        cam_viewmats,
        cam_K,
        cam_left_viewmats,
        cam_right_viewmats,
        cam_left_Ks,
        cam_right_Ks,
        cam_arm_viewmats,
        cam_arm_grippers,
    )


def _as_latent_list(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    if not torch.is_tensor(x) or x.ndim != 5:
        raise ValueError(f"Expected latent tensor [B,C,F,H,W] or list[C,F,H,W], got {type(x)}")
    return [u for u in x]


def _pad_tokens(tokens, seq_len):
    padded = []
    for u in tokens:
        if u.size(1) > seq_len:
            raise ValueError(f"Token length {u.size(1)} exceeds seq_len={seq_len}.")
        padded.append(torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1))
    return torch.cat(padded)


def _time_embeddings(transformer, timesteps, seq_len):
    with torch.cuda.amp.autocast(dtype=torch.float32):
        if timesteps.dim() != 1:
            if timesteps.size(1) < seq_len:
                pad_size = seq_len - timesteps.size(1)
                last_elements = timesteps[:, -1].unsqueeze(1)
                timesteps = torch.cat([timesteps, last_elements.repeat(1, pad_size)], dim=1)
            bt = timesteps.size(0)
            ft = timesteps.flatten()
            e = transformer.time_embedding(
                sinusoidal_embedding_1d(
                    transformer.freq_dim,
                    ft,
                ).unflatten(0, (bt, seq_len)).float()
            )
            e0 = transformer.time_projection(e).unflatten(2, (6, transformer.dim))
        else:
            e = transformer.time_embedding(
                sinusoidal_embedding_1d(transformer.freq_dim, timesteps).float()
            )
            e0 = transformer.time_projection(e).unflatten(1, (6, transformer.dim))
    return e, e0


def _modulation_chunks(block, e):
    if e.dim() > 3:
        chunks = (block.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        return [u.squeeze(2) for u in chunks]
    return (block.modulation + e).chunk(6, dim=1)


def _rope_apply_qk(q, k, grid_sizes, freqs, group):
    if group is None:
        return rope_apply_qk(q, k, grid_sizes, freqs)
    return sp_rope_apply(q, grid_sizes, freqs, group), sp_rope_apply(k, grid_sizes, freqs, group)


def _qkv(self_attn, x, dtype):
    b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
    q = self_attn.norm_q(self_attn.q(x.to(dtype))).view(b, s, n, d)
    k = self_attn.norm_k(self_attn.k(x.to(dtype))).view(b, s, n, d)
    v = self_attn.v(x.to(dtype)).view(b, s, n, d)
    return q, k, v


def _dual_stream_block(
    block,
    rgb_x,
    flow_x,
    rgb_e,
    flow_e,
    rgb_seq_lens,
    flow_seq_lens,
    rgb_grid_sizes,
    flow_grid_sizes,
    freqs,
    context,
    context_lens,
    dtype,
    group,
    cam_viewmats=None,
    cam_K=None,
    cam_left_viewmats=None,
    cam_right_viewmats=None,
    cam_left_Ks=None,
    cam_right_Ks=None,
    cam_arm_viewmats=None,
    cam_arm_grippers=None,
):
    rgb_mod = _modulation_chunks(block, rgb_e)
    flow_mod = _modulation_chunks(block, flow_e)

    rgb_in = (block.norm1(rgb_x) * (1 + rgb_mod[1]) + rgb_mod[0]).to(dtype)
    flow_in = (block.norm1(flow_x) * (1 + flow_mod[1]) + flow_mod[0]).to(dtype)

    sa = block.self_attn
    rgb_q, rgb_k, rgb_v = _qkv(sa, rgb_in, dtype)
    lora_rgb_only = bool(getattr(block, "_lora_rgb_only", False))
    with lora_forward_enabled(not lora_rgb_only):
        flow_q, flow_k, flow_v = _qkv(sa, flow_in, dtype)
    rgb_q, rgb_k = _rope_apply_qk(rgb_q, rgb_k, rgb_grid_sizes, freqs, group)
    flow_q, flow_k = _rope_apply_qk(flow_q, flow_k, flow_grid_sizes, freqs, group)

    q = torch.cat([rgb_q, flow_q], dim=1)
    k = torch.cat([rgb_k, flow_k], dim=1)
    v = torch.cat([rgb_v, flow_v], dim=1)
    combined_seq_lens = rgb_seq_lens + flow_seq_lens

    if group is None:
        attn_out = attention(
            q.to(dtype),
            k.to(dtype),
            v.to(dtype),
            q_lens=combined_seq_lens,
            k_lens=combined_seq_lens,
            window_size=sa.window_size,
            softmax_scale=getattr(sa, "yarn_softmax_scale", None),
        )
    else:
        attn_out = distributed_attention(
            q.to(dtype),
            k.to(dtype),
            v.to(dtype),
            combined_seq_lens,
            window_size=sa.window_size,
            process_group=group,
            softmax_scale=getattr(sa, "yarn_softmax_scale", None),
        )
    n_rgb = rgb_x.shape[1]
    attn_out = attn_out.flatten(2)
    if lora_rgb_only:
        rgb_y = sa.o(attn_out[:, :n_rgb])
        with lora_forward_enabled(False):
            flow_y = sa.o(attn_out[:, n_rgb:])
    else:
        attn_out = sa.o(attn_out)
        rgb_y, flow_y = attn_out[:, :n_rgb], attn_out[:, n_rgb:]

    # Parallel PRoPE branch on the RGB stream only (the encoded-flow stream stays camera-free).
    # Mirrors the single-stream prope block (videox_fun/models/wan_transformer3d_prope.py
    # WanAttentionBlock.forward): cam_self_attn runs on the modulated/normed RGB input and is
    # added to the post-`o` self-attention output before the e[2] gate. cam tensors are passed
    # unpacked (not as a dict) so torch gradient checkpointing tracks them through all-to-all.
    if getattr(block, "cam_self_attn", None) is not None and (
        cam_viewmats is not None or cam_arm_viewmats is not None
    ):
        if cam_arm_viewmats is not None:
            # multi-arm mode: a single key with K fixed head-block slots.
            cam_emb = {"arm_viewmats": cam_arm_viewmats}
            if cam_arm_grippers is not None:
                cam_emb["arm_grippers"] = cam_arm_grippers
        else:
            cam_emb = {"viewmats": cam_viewmats, "K": cam_K}
            if cam_left_viewmats is not None:
                cam_emb["left_viewmats"] = cam_left_viewmats
                cam_emb["right_viewmats"] = cam_right_viewmats
            if cam_left_Ks is not None:
                cam_emb["left_Ks"] = cam_left_Ks
                cam_emb["right_Ks"] = cam_right_Ks
        rgb_y = rgb_y + block.cam_self_attn(rgb_in, cam_emb, seq_lens=rgb_seq_lens, sp_group=group)

    rgb_x = rgb_x + rgb_y * rgb_mod[2]
    flow_x = flow_x + flow_y * flow_mod[2]

    rgb_x = rgb_x + block.cross_attn(block.norm3(rgb_x), context, context_lens, dtype)
    with lora_forward_enabled(not lora_rgb_only):
        flow_x = flow_x + block.cross_attn(block.norm3(flow_x), context, context_lens, dtype)

    rgb_ff = (block.norm2(rgb_x) * (1 + rgb_mod[4]) + rgb_mod[3]).to(dtype)
    flow_ff = (block.norm2(flow_x) * (1 + flow_mod[4]) + flow_mod[3]).to(dtype)
    rgb_x = rgb_x + block.ffn(rgb_ff) * rgb_mod[5]
    with lora_forward_enabled(not lora_rgb_only):
        flow_x = flow_x + block.ffn(flow_ff) * flow_mod[5]
    return rgb_x, flow_x


def model_fn_wan22_dual_stream(
    transformer,
    flow_stream,
    x,
    flow_x,
    t,
    context,
    seq_len,
    flow_t=None,
    y_camera=None,
    return_rgb_hidden_layer=None,
):
    attach_dual_stream_block_forward(transformer)
    device = transformer.patch_embedding.weight.device
    dtype = _as_latent_list(x)[0].dtype
    if transformer.freqs.device != device and torch.device(type="meta") != device:
        transformer.freqs = transformer.freqs.to(device)

    rgb_list = _as_latent_list(x)
    flow_list = _as_latent_list(flow_x)
    if len(rgb_list) != len(flow_list):
        raise ValueError(f"RGB/flow batch mismatch: {len(rgb_list)} vs {len(flow_list)}")

    rgb_5d = [transformer.patch_embedding(u.unsqueeze(0)) for u in rgb_list]
    flow_5d = [flow_stream.patchify(u.unsqueeze(0)) for u in flow_list]
    rgb_grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long, device=device) for u in rgb_5d]
    )
    flow_grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long, device=device) for u in flow_5d]
    )
    rgb_tokens = [u.flatten(2).transpose(1, 2) for u in rgb_5d]
    flow_tokens = [u.flatten(2).transpose(1, 2) for u in flow_5d]
    rgb_seq_lens = torch.tensor([u.size(1) for u in rgb_tokens], dtype=torch.long, device=device)
    flow_seq_lens = torch.tensor([u.size(1) for u in flow_tokens], dtype=torch.long, device=device)
    if not torch.equal(rgb_seq_lens, flow_seq_lens):
        raise ValueError(f"RGB/flow token length mismatch: {rgb_seq_lens} vs {flow_seq_lens}")

    sp_world_size = getattr(transformer, "sp_world_size", 1)
    sp_group = getattr(transformer, "sp_group", None)
    if sp_world_size > 1 and sp_group is None:
        raise NotImplementedError("Dual-stream flow inference currently supports ulysses_degree=1 only.")
    if sp_world_size > 1:
        seq_len = int(math.ceil(seq_len / sp_world_size)) * sp_world_size
    if not torch.all(rgb_seq_lens == seq_len):
        raise ValueError(
            "Dual-stream flow trainer expects fixed-size samples with token length == max_seq_len; "
            f"got token_lens={rgb_seq_lens.tolist()}, seq_len={seq_len}."
        )

    rgb_x = _pad_tokens(rgb_tokens, seq_len)
    flow_x = _pad_tokens(flow_tokens, seq_len)
    flow_t = t if flow_t is None else flow_t
    rgb_e, rgb_e0 = _time_embeddings(transformer, t, seq_len)
    flow_e, flow_e0 = _time_embeddings(transformer, flow_t, seq_len)

    context_lens = None
    context = transformer.text_embedding(
        torch.stack([
            torch.cat([u, u.new_zeros(transformer.text_len - u.size(0), u.size(1))])
            for u in context
        ])
    )

    if sp_world_size > 1:
        rgb_x = all_to_all(rgb_x, scatter_dim=1, gather_dim=0, group=sp_group)
        flow_x = all_to_all(flow_x, scatter_dim=1, gather_dim=0, group=sp_group)
        rgb_e0 = all_to_all(rgb_e0, scatter_dim=1, gather_dim=0, group=sp_group)
        flow_e0 = all_to_all(flow_e0, scatter_dim=1, gather_dim=0, group=sp_group)
        rgb_e = all_to_all(rgb_e, scatter_dim=1, gather_dim=0, group=sp_group)
        flow_e = all_to_all(flow_e, scatter_dim=1, gather_dim=0, group=sp_group)
        context = gather_forward_no_grad(context, dim=0, group=sp_group)
        rgb_seq_lens = gather_forward_no_grad(rgb_seq_lens, dim=0, group=sp_group)
        flow_seq_lens = gather_forward_no_grad(flow_seq_lens, dim=0, group=sp_group)
        rgb_grid_sizes = gather_forward_no_grad(rgb_grid_sizes, dim=0, group=sp_group)
        flow_grid_sizes = gather_forward_no_grad(flow_grid_sizes, dim=0, group=sp_group)
        # Gather the PRoPE camera batch (y_camera) along dim 0 to match the gathered RGB batch,
        # mirroring the single-stream prope transformer's SP handling.
        if y_camera is not None and isinstance(y_camera, dict):
            y_camera = {
                key: gather_forward_no_grad(val, dim=0, group=sp_group)
                if torch.is_tensor(val) else val
                for key, val in y_camera.items()
            }

    # Unpack the camera embedding (PRoPE) into individual tensors so torch gradient
    # checkpointing tracks them correctly through the cam_self_attn all-to-all (dicts nested
    # in checkpointed calls cause NCCL all-to-all desync on recompute). Only the RGB stream
    # is camera-conditioned; the flow stream never receives cam_emb.
    cam_viewmats = cam_K = None
    cam_left_viewmats = cam_right_viewmats = cam_left_Ks = cam_right_Ks = None
    cam_arm_viewmats = cam_arm_grippers = None
    if y_camera is not None and isinstance(y_camera, dict):
        cam_viewmats = y_camera.get("viewmats")
        cam_K = y_camera.get("K")
        cam_left_viewmats = y_camera.get("left_viewmats")
        cam_right_viewmats = y_camera.get("right_viewmats")
        cam_left_Ks = y_camera.get("left_Ks")
        cam_right_Ks = y_camera.get("right_Ks")
        cam_arm_viewmats = y_camera.get("arm_viewmats")
        cam_arm_grippers = y_camera.get("arm_grippers")

    rgb_hidden = None
    for layer_idx, block in enumerate(transformer.blocks):
        if torch.is_grad_enabled() and transformer.gradient_checkpointing:
            def create_custom_forward(module):
                def custom_forward(*inputs):
                    return module(*inputs)
                return custom_forward

            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
            rgb_x, flow_x = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                rgb_x,
                flow_x,
                rgb_e0,
                flow_e0,
                rgb_seq_lens,
                flow_seq_lens,
                rgb_grid_sizes,
                flow_grid_sizes,
                transformer.freqs,
                context,
                context_lens,
                dtype,
                sp_group,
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
            rgb_x, flow_x = block(
                rgb_x,
                flow_x,
                rgb_e0,
                flow_e0,
                rgb_seq_lens,
                flow_seq_lens,
                rgb_grid_sizes,
                flow_grid_sizes,
                transformer.freqs,
                context,
                context_lens,
                dtype,
                sp_group,
                cam_viewmats,
                cam_K,
                cam_left_viewmats,
                cam_right_viewmats,
                cam_left_Ks,
                cam_right_Ks,
                cam_arm_viewmats,
                cam_arm_grippers,
            )
        if return_rgb_hidden_layer is not None and layer_idx == int(return_rgb_hidden_layer):
            rgb_hidden = rgb_x

    if torch.is_grad_enabled() and transformer.gradient_checkpointing:
        ckpt_kwargs = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
        rgb_x = torch.utils.checkpoint.checkpoint(transformer.head, rgb_x, rgb_e, **ckpt_kwargs)
        flow_x = torch.utils.checkpoint.checkpoint(flow_stream.apply_head, flow_x, flow_e, **ckpt_kwargs)
    else:
        rgb_x = transformer.head(rgb_x, rgb_e)
        flow_x = flow_stream.apply_head(flow_x, flow_e)

    # SP scatters the token axis, so unpatchify is only valid for SP=1 inference.
    # Trainers always consume the sharded token layout, including no-grad reference
    # / old-policy forwards that temporarily call eval().
    if transformer.training or sp_world_size > 1:
        if return_rgb_hidden_layer is not None:
            if rgb_hidden is None:
                raise ValueError(
                    f"return_rgb_hidden_layer={return_rgb_hidden_layer} is outside "
                    f"the valid block range [0, {len(transformer.blocks) - 1}]."
                )
            return rgb_x, flow_x, rgb_hidden
        return rgb_x, flow_x

    rgb_x = transformer.unpatchify(rgb_x, rgb_grid_sizes)
    flow_x = flow_stream.unpatchify(flow_x, flow_grid_sizes)
    return torch.stack(rgb_x), torch.stack(flow_x)
