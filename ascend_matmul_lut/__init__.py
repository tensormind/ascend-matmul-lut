"""Ascend MatMul static tiling lookup-table runtime.

Usage::

    import ascend_matmul_lut as aml
    aml.patch_matmul()          # one line; misses fall back losslessly to torch.matmul

    import torch
    import torch_npu
    y = torch.matmul(x, w)      # hit -> probe kernel; miss -> original torch.matmul
"""
from ._patch import (
    DEFAULT_KERNEL,
    DEFAULT_TABLE,
    is_patched,
    patch_matmul,
    stats,
    table_meta,
    unpatch_matmul,
)

__all__ = [
    "patch_matmul",
    "unpatch_matmul",
    "is_patched",
    "stats",
    "table_meta",
    "DEFAULT_TABLE",
    "DEFAULT_KERNEL",
]
__version__ = "0.1.0"
