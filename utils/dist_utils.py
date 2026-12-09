import os
import sys
import builtins

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from datetime import timedelta

import logging
# logging.basicConfig(level=logging.INFO)

def _init_logging(rank, log_file_name):
    # logging

    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[
                logging.StreamHandler(stream=sys.stdout),
                logging.FileHandler(log_file_name + f"{rank}", mode='a')
            ],
            force=True,
        )
    else:
        builtins.print = lambda *args, **kwargs: None
        logging.basicConfig(level=logging.ERROR, force=True)


def get_rank(group=None):
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(group)
    else:
        return 0


def get_local_rank():
    local_rank_env = os.environ.get("LOCAL_RANK")
    return int(local_rank_env)


def is_main_process(group=None):
    return get_rank(group) == 0


def get_world_size(group=None):
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(group)
    else:
        return 1


def init_distributed_group(dp_size, fsdp_size, sp_size, log_file_name):
    """r initialize distributed group for FSDP and SP.
    """
    local_rank = get_local_rank()
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    if not dist.is_initialized():
        rank = int(os.getenv("RANK", 0))
        world_size = int(os.getenv("WORLD_SIZE", 1))
        init_kwargs = {
            "backend": "nccl",
            "init_method": "env://",
            "rank": rank,
            "world_size": world_size,
            "timeout": timedelta(hours=4),
        }
        # PyTorch 2.4+ binds NCCL to this device; without it later FSDP barriers
        # may pick an unknown GPU and fail with unspecified launch failure.
        try:
            init_kwargs["device_id"] = torch.device(device)
            dist.init_process_group(**init_kwargs)
        except TypeError:
            init_kwargs.pop("device_id", None)
            dist.init_process_group(**init_kwargs)
    else:
        world_size = get_world_size(None) # get total number of processes

    _init_logging(get_rank(), log_file_name) # disable logging/print info from other processes
    logging.info(f"Initializing ditributed group, DP:{dp_size} FSDP:{fsdp_size} SP:{sp_size}")

    mesh_shape = (dp_size, fsdp_size, sp_size)
    mesh_dim_names = ("dp", "fsdp", "ulysses")
    device_mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=mesh_dim_names)

    dp_group = device_mesh["dp"].get_group()
    fsdp_group = device_mesh["fsdp"].get_group() # Sharding group
    ulysses_group = device_mesh["ulysses"].get_group() # CP Inner layer


    return {
        "dp": dp_group,
        "fsdp": fsdp_group,
        "ulysses": ulysses_group,
        "mesh": device_mesh
    }


class UlysseseAlltoAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scatter_dim, gather_dim, group, **kwargs):
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.group = group
        ctx.kwargs = kwargs

        ndim = x.ndim
        world_size = get_world_size(group)
        dims = list(range(x.dim()))
        dims.remove(scatter_dim)
        dims.insert(0, scatter_dim)
        x = x.permute(dims).contiguous()

        output = torch.empty_like(x)
        dist.all_to_all_single(output, x, group=group)

        del x

        #  B, N_local, sp, H/sp, D # 2 1 0 3 4
        new_shape = (world_size, -1) + output.shape[1:]
        output = output.view(new_shape)
        if scatter_dim == 2 and gather_dim == 1: # scatter heads and gather sequence
            output = output.permute(2, 0, 3, 1, 4).contiguous()
            final_shape = (output.shape[0], -1, output.shape[3], output.shape[4])
        elif scatter_dim == 1 and gather_dim == 2: # scatter sequence and gather heads
            output = output.permute(2, 1, 0, 3, 4).contiguous()
            final_shape = (output.shape[0], output.shape[1], -1, output.shape[4])
        elif scatter_dim == 1 and gather_dim == 0:
            if ndim == 3:
                # B, N_local, B_local, D
                output = output.permute(0, 2, 1, 3).contiguous()
                final_shape = (-1, output.shape[2], output.shape[3])
            elif ndim == 4:
                # B, N_local, B_local, 6, D
                output = output.permute(0, 2, 1, 3, 4).contiguous()
                final_shape = (-1, output.shape[2], output.shape[3], output.shape[4])
        elif scatter_dim == 0 and gather_dim == 1:
            if ndim == 3:
                # B, B_local, N_local, D
                output = output.permute(1, 0, 2, 3).contiguous()
                final_shape = (output.shape[0], -1, output.shape[3])
            elif ndim == 4:
                # B, B_local, N_local, 6, D
                output = output.permute(1, 0, 2, 3, 4).contiguous()
                final_shape = (output.shape[0], -1, output.shape[3], output.shape[4])
        else:
            raise ValueError(f"Unsupported scatter/gather combo: {scatter_dim}/{gather_dim}")

        return output.view(final_shape)

    @staticmethod
    def backward(ctx, grad_output):
        return UlysseseAlltoAll.apply(
            grad_output, 
            ctx.gather_dim, 
            ctx.scatter_dim, 
            ctx.group
        ), None, None, None


def all_to_all(x, scatter_dim, gather_dim, group=None, **kwargs):
    """
    `scatter` along one dimension and `gather` along another.
    """

    world_size = get_world_size(group)
    if world_size > 1:
        x = UlysseseAlltoAll.apply(x, scatter_dim, gather_dim, group)

    return x


def all_to_all_no_grad(x, scatter_dim, gather_dim, group=None, **kwargs):
    """
    `scatter` along one dimension and `gather` along another. used for distributing input for dit transformer
    """

    world_size = get_world_size(group)
    if world_size == 1:
        return x

    ndim = x.ndim

    dims = list(range(x.dim()))
    dims.remove(scatter_dim)
    dims.insert(0, scatter_dim)
    x = x.permute(dims).contiguous() # N, B, ... if scatter_dim=1
    # print("all_to_all_no_grad, x.shape", x.shape)
    output = torch.empty_like(x) # N, B, ...
    dist.all_to_all_single(output, x, group=group) # world_size * N//world_size, B, D
    # print("all_to_all_no_grad, output.shape", output.shape)

    del x

    new_shape = (world_size, -1) + output.shape[1:]
    # print(new_shape)
    output = output.view(new_shape) # world size, N//world_size, B, ...
    # print("output.shape", output.shape)
    if scatter_dim == 1 and gather_dim == 0: # scatter heads and gather sequence
        # if ndim == 2:
        #     output = output.permute(0, 2, 1).contiguous()
        #     final_shape = (-1, output.shape[2])
        # el
        if ndim == 3:
            output = output.permute(0, 2, 1, 3).contiguous()
            final_shape = (-1, output.shape[2], output.shape[3])
        elif ndim == 4:
            output = output.permute(0, 2, 1, 3, 4).contiguous()
            final_shape = (-1, output.shape[2], output.shape[3], output.shape[4])

    # elif scatter_dim == 1 and gather_dim == 2: # scatter sequence and gather heads
    #     output = output.permute(2, 1, 0, 3, 4).contiguous()
    #     final_shape = (output.shape[0], output.shape[1], -1, output.shape[4])
    else:
        raise ValueError(f"Unsupported scatter/gather combo: {scatter_dim}/{gather_dim}")

    return output.view(final_shape)


class AllGatherOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, group):
        ctx.group = group
        ctx.dim = dim
        ctx.input_shape = x.shape
        # profile_memory("Start All Gather")
        world_size = dist.get_world_size(group)
        # profile_memory("After allocating tensor list in All Gather")

        out_shape = list(x.shape)
        out_shape[dim] *= world_size
        output = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(output, x, group=group)

        return output

    @staticmethod
    def backward(ctx, grad_output):
 
        group = ctx.group
        dim = ctx.dim
        input_shape = ctx.input_shape


        if dim == 0:
            grad_input = torch.empty(input_shape, dtype=grad_output.dtype, device=grad_output.device)
            dist.reduce_scatter_tensor(grad_input, grad_output, group=group)
            return grad_input, None, None

        grad_output_t = grad_output.transpose(0, dim).contiguous()
        transposed_shape = list(input_shape)
        transposed_shape[0], transposed_shape[dim] = transposed_shape[dim], transposed_shape[0]

        grad_input_t = torch.empty(transposed_shape, dtype=grad_output.dtype, device=grad_output.device)
        dist.reduce_scatter_tensor(grad_input_t, grad_output_t, group=group)
        grad_input = grad_input_t.transpose(0, dim).contiguous()

        return grad_input, None, None


def gather_forward(x, dim, group=None):
    if dist.get_world_size(group) > 1:
        return AllGatherOp.apply(x, dim, group)
    return x

def gather_forward_no_grad(x, dim, group):
    world_size = get_world_size(group)
    if world_size == 1:
        return x

    out_shape = list(x.shape)
    out_shape[dim] *= world_size
    output = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(output, x, group=group)
    return output
