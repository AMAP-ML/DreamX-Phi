import torch
from .ulysses import distributed_attention
from .dist_utils import get_rank, get_world_size
import logging

def pad_freqs(original_tensor, target_len):
    seq_len, s1, s2 = original_tensor.shape
    pad_size = target_len - seq_len
    padding_tensor = torch.ones(
        pad_size,
        s1,
        s2,
        dtype=original_tensor.dtype,
        device=original_tensor.device)
    padded_tensor = torch.cat([original_tensor, padding_tensor], dim=0)
    return padded_tensor


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_sizes, freqs, group=None):
    """
    x:          [B, L, N, C].
    grid_sizes: [B, 3]. the second dimension indicates value of t, h, w
    freqs:      [M, C // 2].
    """
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w # original sequence length
        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :s].to(torch.float64).reshape(
            s, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1) # seq, 1, 3

        # apply rotary embedding
        sp_size = get_world_size(group)
        sp_rank = get_rank(group)
        freqs_i = pad_freqs(freqs_i, s * sp_size)
        s_per_rank = s
        freqs_i_rank = freqs_i[(sp_rank * s_per_rank):((sp_rank + 1) *
                                                       s_per_rank), :, :]
        # logging.info(f"rank: {sp_rank}freqs_i_rank: {freqs_i_rank}")
        x_i = torch.view_as_real(x_i * freqs_i_rank).flatten(2)
        x_i = torch.cat([x_i, x[i, s:]])

        # append to collection
        output.append(x_i)

    return torch.stack(output).float()


# @amp.autocast(enabled=False)
# @torch.amp.autocast('cuda', enabled=False)
# @torch.compiler.disable()
# def rope_apply(x, grid_sizes, freqs):
#     n, c = x.size(2), x.size(3) // 2

#     # split freqs
#     freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

#     # loop over samples
#     output = []
#     for i, (f, h, w) in enumerate(grid_sizes.tolist()):
#         seq_len = f * h * w

#         # precompute multipliers
#         x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(
#             seq_len, n, -1, 2))
#         freqs_i = torch.cat([
#             freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
#             freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
#             freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
#         ],
#                             dim=-1).reshape(seq_len, 1, -1)

#         # apply rotary embedding
#         x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
#         x_i = torch.cat([x_i, x[i, seq_len:]])

#         # append to collection
#         output.append(x_i)
#     return torch.stack(output).to(x.dtype)


def sp_attn_forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, group=None):
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    half_dtypes = (torch.float16, torch.bfloat16)
    # print(group)
    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # query, key, value function
    def qkv_fn(x):
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        return q, k, v

    q, k, v = qkv_fn(x)
    q = rope_apply(q, grid_sizes, freqs, group)
    k = rope_apply(k, grid_sizes, freqs, group)

    # # YaRN attention temperature correction via softmax_scale
    # yarn_softmax_scale = getattr(self, 'yarn_softmax_scale', None)

    # print("process group", process_group)
    x = distributed_attention(
        half(q),
        half(k),
        half(v),
        seq_lens,
        window_size=self.window_size,
        process_group=group,
        # softmax_scale=yarn_softmax_scale,
    )

    # output
    x = x.flatten(2)
    x = self.o(x)
    return x
