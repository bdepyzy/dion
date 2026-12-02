"""Distributed Polar Express on a 2D row x column process grid."""

from typing import Generator

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from .polar_express import _POLAR_EXPRESS_COEFFS


def _all_gather_matrix_async(
    tensor: Tensor, group: ProcessGroup, dim: int
) -> Generator[None, None, Tensor]:
    chunks = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    work = dist.all_gather(chunks, tensor.contiguous(), group=group, async_op=True)
    yield
    work.wait()
    return torch.cat(chunks, dim=dim)


def native_polar_express_async(
    X: Tensor,
    row_group: ProcessGroup,
    column_group: ProcessGroup,
    global_rows: int,
    global_cols: int,
    epsilon: Tensor,
) -> Generator[None, None, Tensor]:
    """Return Polar Express output with the same local shards as the input."""
    transposed = global_rows > global_cols
    if transposed:
        X = X.mT.contiguous()
        row_group, column_group = column_group, row_group
    norm_squared = (X * X).sum(dim=(-2, -1), keepdim=True)
    # Stay within one DP replica on a 3D model mesh without needing a
    # flattened process group for the row x column grid.
    work = dist.all_reduce(norm_squared, group=column_group, async_op=True)
    yield
    work.wait()
    work = dist.all_reduce(norm_squared, group=row_group, async_op=True)
    yield
    work.wait()
    X = X / (norm_squared.sqrt() * 1.02 + epsilon)

    for a, b, c in _POLAR_EXPRESS_COEFFS:
        # Form one row block of X @ X.T, then sum TP contributions.
        full_X = yield from _all_gather_matrix_async(X, row_group, dim=-2)
        A = X @ full_X.mT
        work = dist.all_reduce(A, group=column_group, async_op=True)
        yield
        work.wait()

        # A is replicated across columns, so A @ full_A needs no TP collective.
        full_A = yield from _all_gather_matrix_async(A, row_group, dim=-2)
        X = a * X + (b * A + c * (A @ full_A)) @ full_X
    return X.mT.contiguous() if transposed else X
