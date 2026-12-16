"""FSDP2 (fully_shard) support for the 7B arm (Revision_Analysis_Plan §8: fp32, full sharding).

Design rules (so the 1-3B single-device path stays bit-identical):
  - Every helper is a no-op / identity when the model is NOT sharded.
  - Training loops keep running the SAME code on every rank with the SAME data (batch 1,
    replicated). FSDP then averages identical gradients, which is exact.
  - Anything that needs a *global* quantity over sharded parameters (the SAM gradient norm)
    goes through `global_sq_norm`, which all-reduces the shard-local sums.
  - In-place weight edits (SAM perturb/restore) act on the shard-local tensor
    (`local(p)`), never on DTensor ops.
  - RMU's early-abort forward (exception from a hook) is unsafe under FSDP hooks, so a sharded
    model runs the full forward with the layer stack truncated to layer_id+1 instead.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch
import torch.distributed as dist


def dist_on() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if dist_on() else 0


def world_size() -> int:
    return dist.get_world_size() if dist_on() else 1


def init_dist(backend: str | None = None) -> None:
    """Initialise from torchrun env. nccl on cuda, gloo otherwise."""
    if dist_on():
        return
    if backend is None:
        backend = "nccl" if (torch.cuda.is_available() and os.environ.get("PIPELINE_DEVICE") == "cuda") else "gloo"
    if backend == "nccl":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend)


def is_sharded(model) -> bool:
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        return False
    return isinstance(model, FSDPModule)


def reshard(model) -> None:
    """Free any unsharded parameter copies. REQUIRED after a no-grad/eval forward and before any
    weight update: FSDP2 leaves the root's params unsharded after such a forward, and in-place
    updates to the shards would then be invisible to the next forward (silently stale weights)."""
    if is_sharded(model):
        model.reshard()
        for m in model.modules():
            if is_sharded(m) and m is not model:
                m.reshard()


def local(t):
    """Shard-local tensor of a DTensor, or the tensor itself."""
    return t.to_local() if hasattr(t, "to_local") else t


def layer_list(model):
    """The decoder ModuleList (Llama/Qwen2/Gemma families expose `.model.layers`)."""
    base = model
    for attr in ("base_model", "model"):
        if hasattr(base, attr) and hasattr(getattr(base, attr), "layers"):
            return base, getattr(base, attr), attr
        if hasattr(base, attr):
            base = getattr(base, attr)
    return None, base.model, "model"


def shard_model(model):
    """fully_shard each decoder layer, then the root. fp32 throughout (no MixedPrecision)."""
    from torch.distributed.fsdp import fully_shard
    _, inner, _ = layer_list(model)
    for layer in inner.layers:
        fully_shard(layer)
    fully_shard(model)
    return model


def global_sq_norm(params) -> torch.Tensor:
    """Sum of squared gradients over ALL parameters across ranks (a scalar tensor)."""
    sharded = None
    plain = None
    device = None
    for p in params:
        if p.grad is None:
            continue
        g = local(p.grad)
        device = g.device
        v = (g ** 2).sum()
        if hasattr(p.grad, "to_local"):
            sharded = v if sharded is None else sharded + v
        else:
            plain = v if plain is None else plain + v
    if device is None:
        return torch.zeros(())
    total = torch.zeros((), device=device)
    if sharded is not None:
        if dist_on():
            dist.all_reduce(sharded)
        total = total + sharded
    if plain is not None:
        total = total + plain
    return total


@contextmanager
def truncated_layers(model, n_layers: int):
    """Temporarily keep only the first `n_layers` decoder layers (for RMU under FSDP)."""
    _, inner, _ = layer_list(model)
    full = inner.layers
    inner.layers = torch.nn.ModuleList(list(full)[:n_layers])
    try:
        yield
    finally:
        inner.layers = full


def full_state(model) -> dict:
    """Gather the full (unsharded) fp32 state dict on every rank, on CPU. Test/diagnostic use."""
    out = {}
    for k, v in model.state_dict().items():
        out[k] = (v.full_tensor() if hasattr(v, "full_tensor") else v).detach().cpu().clone()
    return out
