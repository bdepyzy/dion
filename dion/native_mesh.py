"""Experimental native row x column Dion3 update."""

import math
from typing import Generator, List

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from .dion2 import dion2_post_orthogonalize
from .megabatch_base import adjust_lr_rms_norm, adjust_lr_spectral_norm
from .native_ns import native_polar_express_async
from .opt_utils import to_local


def nordion2_update_native_async(
    X: List[DTensor],
    G: List[DTensor],
    M: List[DTensor],
    V: List[DTensor],
    row_axis: int,
    column_axis: int,
    update_args: dict,
) -> Generator[None, None, None]:
    """Run local-selection Dion3 on a row x column process grid."""
    assert update_args["selection_scope"] == "local"
    mesh = X[0].device_mesh
    row_group = mesh.get_group(row_axis)
    column_group = mesh.get_group(column_axis)
    world_size = mesh.size(row_axis)
    padded_local = (X[0].shape[-2] + world_size - 1) // world_size
    k = max(1, math.ceil(update_args["fraction"] * padded_local))

    # Update momentum and select local rows using full-row L1 norms. All ranks
    # select k rows where possible, padding shorter shards for the NS collectives.
    X_local, G_local, M_local, V_local = map(to_local, (X, G, M, V))
    torch._foreach_add_(M_local, [g.to(M_local[0].dtype) for g in G_local])
    stacked = torch.stack(M_local)
    rows = stacked.size(-2)
    k_real = min(k, rows)
    if rows:
        norms = stacked.norm(p=1, dim=-1)
        work = dist.all_reduce(norms, group=column_group, async_op=True)
        yield
        work.wait()
        _, indices = torch.topk(norms, k_real, dim=-1, sorted=False)
    else:
        indices = torch.empty((len(X), 0), dtype=torch.long, device=stacked.device)
    selected = torch.gather(
        stacked, -2, indices.unsqueeze(-1).expand(*indices.shape, stacked.size(-1))
    )
    for momentum, index, values in zip(M_local, indices.unbind(0), selected.unbind(0)):
        momentum.scatter_(
            -2,
            index.unsqueeze(-1).expand(*index.shape, momentum.size(-1)),
            values * update_args["momentum"],
        )
    selected = selected.to(torch.bfloat16)
    if k_real < k:
        selected = torch.nn.functional.pad(selected, (0, 0, 0, k - k_real))

    U = yield from native_polar_express_async(
        selected,
        row_group,
        column_group,
        global_rows=k * world_size,
        global_cols=X[0].shape[-1],
        epsilon=update_args["epsilon"].to(selected.device),
    )

    # Momentum's scatter above applies error feedback only to selected rows.
    # Drop NS padding, then reduce variance and both normalization scales over TP.
    indices_list = list(indices.unbind(0))
    real_k = indices.size(-1)
    U = U[:, :real_k].float()
    indices = indices.unsqueeze(-1)
    V_stacked = torch.stack(V_local)
    V_selected = torch.gather(V_stacked, dim=-2, index=indices).float()
    norm_squared = (U * U).sum(dim=(-2, -1), keepdim=True)
    neuron_squared = (U * U).sum(dim=-1, keepdim=True)
    work = dist.all_reduce(norm_squared, group=column_group, async_op=True)
    yield
    work.wait()
    work = dist.all_reduce(neuron_squared, group=column_group, async_op=True)
    yield
    work.wait()
    V_new = torch.lerp(
        V_selected,
        neuron_squared / selected.size(-1) / mesh.size(column_axis),
        1 - update_args["muon_beta2"].to(U.device),
    )
    normalized = U / (V_new.sqrt() + 1e-8)
    norm_new_squared = (normalized * normalized).sum(dim=(-2, -1), keepdim=True)
    work = dist.all_reduce(norm_new_squared, group=column_group, async_op=True)
    yield
    work.wait()
    normalized *= norm_squared.sqrt() / norm_new_squared.sqrt().clamp(min=1e-8)
    torch._foreach_copy_(
        V_local,
        list(V_stacked.scatter(-2, indices, V_new.to(V_stacked.dtype)).unbind(0)),
    )

    lr, adjust_lr = update_args["lr"], update_args["adjust_lr"]
    if adjust_lr == "spectral_norm":
        adjusted_lr = adjust_lr_spectral_norm(lr, X[0].shape, flatten=False)
    elif adjust_lr == "rms_norm":
        adjusted_lr = adjust_lr_rms_norm(lr, X[0].shape, flatten=False)
    else:
        adjusted_lr = lr
    dion2_post_orthogonalize(
        X=X_local,
        U=list(normalized.unbind(0)),
        indices=indices_list,
        base_lr=lr,
        adjusted_lr=adjusted_lr,
        weight_decay=update_args["weight_decay"],
        select_dim=-2,
    )
    yield
