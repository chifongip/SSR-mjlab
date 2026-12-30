"""Multi-GPU DDP utilities supporting single-GPU default and torchrun multi-GPU execution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
from weakref import WeakKeyDictionary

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


class CoalescedGradAllReducer:
    """Flattens active parameter gradients into one contiguous buffer for a single all_reduce."""

    def __init__(self, params: Iterable[nn.Parameter], ctx: DistContext):
        self.ctx = ctx
        self._params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        self._active = bool(ctx.is_distributed and ctx.world_size > 1 and self._params)
        self._use_avg = bool(self._active and str(ctx.device).startswith("cuda"))
        self._inv_world = 1.0 / float(max(ctx.world_size, 1))
        self._flat_buf: torch.Tensor | None = None
        self._slices: list[torch.Tensor] = []

    def _ensure_buffer(self) -> None:
        if self._flat_buf is not None:
            return
        ref = self._params[0]
        total_numel = sum(p.numel() for p in self._params)
        self._flat_buf = torch.empty(total_numel, device=ref.device, dtype=ref.dtype)
        offset = 0
        self._slices = []
        for p in self._params:
            n = p.numel()
            self._slices.append(self._flat_buf[offset : offset + n].view_as(p))
            offset += n

    def reduce(self) -> None:
        """Average all tracked gradients across ranks in one collective without deadlocking on None grads."""
        if not self._active:
            return
        self._ensure_buffer()
        assert self._flat_buf is not None

        has_grads: list[torch.Tensor] = []
        dst_has: list[torch.Tensor] = []
        missing_params: list[tuple[nn.Parameter, torch.Tensor]] = []
        dst_missing: list[torch.Tensor] = []

        for p, s in zip(self._params, self._slices, strict=True):
            if p.grad is None:
                missing_params.append((p, s))
                dst_missing.append(s)
            else:
                has_grads.append(p.grad.data)
                dst_has.append(s)

        if has_grads:
            torch._foreach_copy_(dst_has, has_grads)
        if dst_missing:
            torch._foreach_zero_(dst_missing)

        if self._use_avg:
            dist.all_reduce(self._flat_buf, op=dist.ReduceOp.AVG)
        else:
            dist.all_reduce(self._flat_buf, op=dist.ReduceOp.SUM)
            self._flat_buf.mul_(self._inv_world)

        if has_grads:
            torch._foreach_copy_(has_grads, dst_has)
        for p, s in missing_params:
            p.grad = s.clone()


_MODULE_REDUCER_CACHE: WeakKeyDictionary[nn.Module, tuple[DistContext, CoalescedGradAllReducer]] = (
    WeakKeyDictionary()
)


def all_reduce_grads(module: nn.Module, ctx: DistContext) -> None:
    """Average gradients across all DDP ranks via a single coalesced collective per module."""
    if not ctx.is_distributed or ctx.world_size <= 1:
        return
    cached = _MODULE_REDUCER_CACHE.get(module)
    if cached is None or cached[0] != ctx:
        reducer = CoalescedGradAllReducer(module.parameters(), ctx)
        _MODULE_REDUCER_CACHE[module] = (ctx, reducer)
    else:
        reducer = cached[1]
    reducer.reduce()


def all_reduce_tensor_mean(tensor: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    """Average a small tensor across all ranks in place and return it."""
    if not ctx.is_distributed or ctx.world_size <= 1:
        return tensor
    if str(ctx.device).startswith("cuda") and tensor.is_cuda:
        dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    else:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= float(ctx.world_size)
    return tensor


def all_reduce_mean(value: float, ctx: DistContext) -> float:
    """Compute cross-rank arithmetic mean of a scalar metric."""
    if not ctx.is_distributed or ctx.world_size <= 1:
        return float(value)
    t = torch.tensor([float(value)], device=ctx.device, dtype=torch.float32)
    all_reduce_tensor_mean(t, ctx)
    return float(t.item())


def cleanup_distributed(ctx: DistContext) -> None:
    """Destroy process group cleanly if initialized."""
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
