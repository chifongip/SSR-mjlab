"""Multi-GPU DDP utilities supporting single-GPU default and torchrun multi-GPU execution."""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass(frozen=True)
class DistContext:
    """Distributed runtime state for single-process or torchrun DDP training."""

    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_distributed: bool = False
    device: str = "cuda:0"

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(device_override: str | None = None) -> DistContext:
    """Initialize torch.distributed when launched via torchrun; otherwise return single-rank context."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_override is not None:
        device = device_override
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(local_rank)
    else:
        device = "cpu"

    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        backend = "nccl" if str(device).startswith("cuda") else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=is_dist,
        device=device,
    )


def broadcast_module(module: nn.Module, ctx: DistContext) -> None:
    """Broadcast all parameters and buffers from rank 0 to all workers."""
    if not ctx.is_distributed or ctx.world_size <= 1:
        return
    for param in module.parameters():
        dist.broadcast(param.data, src=0)
    for buf in module.buffers():
        dist.broadcast(buf.data, src=0)


def all_reduce_grads(module: nn.Module, ctx: DistContext) -> None:
    """Average gradients across all DDP ranks without skipping inactive sub-modules."""
    if not ctx.is_distributed or ctx.world_size <= 1:
        return
    scale = 1.0 / float(ctx.world_size)
    for param in module.parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            # Participate in collective in identical order so conditional branches (e.g. AMP) never deadlock
            buf = torch.zeros_like(param.data)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            buf.mul_(scale)
            param.grad = buf
        else:
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data.mul_(scale)


def all_reduce_mean(value: float, ctx: DistContext) -> float:
    """Compute cross-rank arithmetic mean of a scalar metric."""
    if not ctx.is_distributed or ctx.world_size <= 1:
        return float(value)
    t = torch.tensor([float(value)], device=ctx.device, dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= float(ctx.world_size)
    return float(t.item())


def cleanup_distributed(ctx: DistContext) -> None:
    """Destroy process group cleanly if initialized."""
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
