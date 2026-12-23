"""Monkeypatch helpers for the Ascend MatMul static LUT runtime."""
import atexit
import json
import os
import threading

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_PKG_DIR, "data")
DEFAULT_TABLE = os.path.join(_DATA_DIR, "tiling_lookup.json")
DEFAULT_KERNEL = os.path.join(_DATA_DIR, "matmul_probe_linked.o")

# Field order must match AscendC TCubeTiling layout used by the probe kernel.
FIELDS = [
    "usedCoreNum", "M", "N", "Ka", "Kb", "singleCoreM", "singleCoreN", "singleCoreK",
    "baseM", "baseN", "baseK", "depthA1", "depthB1", "stepM", "stepN", "isBias",
    "transLength", "iterateOrder", "shareMode", "shareL1Size", "shareL0CSize",
    "shareUbSize", "batchM", "batchN", "singleBatchM", "singleBatchN", "stepKa",
    "stepKb", "depthAL1CacheUB", "depthBL1CacheUB", "dbL0A", "dbL0B", "dbL0C",
    "ALayoutInfoB", "ALayoutInfoS", "ALayoutInfoN", "ALayoutInfoG", "ALayoutInfoD",
    "BLayoutInfoB", "BLayoutInfoS", "BLayoutInfoN", "BLayoutInfoG", "BLayoutInfoD",
    "CLayoutInfoB", "CLayoutInfoS1", "CLayoutInfoN", "CLayoutInfoG", "CLayoutInfoS2",
    "BatchNum", "mxTypePara",
]

_LOCK = threading.RLock()
_STATE = {
    "patched": False,
    "torch": None,
    "ext": None,
    "orig_torch_matmul": None,
    "orig_tensor_matmul": None,
    "orig_tensor_rmatmul": None,
    "orig_tensor_matmul_dunder": None,
    "meta": None,
    "table_path": None,
    "kernel_path": None,
}
_CLEANUP_REGISTERED = False


def _load_entries(table_path, include_fallback_entries):
    with open(table_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_entries = data.get("entries", [])
    entries = []
    seen = set()
    for e in raw_entries:
        if not include_fallback_entries and not e.get("model_nonfallback", False):
            continue
        M, K, N = int(e["M"]), int(e["K"]), int(e["N"])
        if not (0 < M < (1 << 20) and 0 < K < (1 << 20) and 0 < N < (1 << 20)):
            raise ValueError(f"shape out of packed-key range: {M}x{K}x{N}")
        key = (M << 40) | (K << 20) | N
        if key in seen:
            raise ValueError(f"duplicate shape in table: {M}x{K}x{N}")
        seen.add(key)
        tiling = e["tiling"]
        missing = [name for name in FIELDS if name not in tiling]
        if missing:
            raise ValueError(f"tiling missing fields for {M}x{K}x{N}: {missing}")
        tiling_vec = [int(tiling[name]) for name in FIELDS]
        chunks = e.get("chunk_plan") or [[0, N]]
        chunk_vec = [(int(s), int(t)) for s, t in chunks]
        if not chunk_vec or chunk_vec[0][0] != 0 or chunk_vec[-1][1] != N:
            raise ValueError(f"invalid chunk plan for {M}x{K}x{N}: {chunk_vec}")
        entries.append((key, M, K, N, tiling_vec, chunk_vec))
    return data.get("meta", {}), entries


def _patched_tensor_matmul(self, other, *, out=None):
    return _STATE["ext"].matmul(self, other, out)


def _patched_tensor_rmatmul(self, other):
    # Registered only so a @ b / b @ a both route through the LUT when applicable.
    ext = _STATE["ext"]
    if isinstance(other, _STATE["torch"].Tensor):
        return ext.matmul(other, self, None)
    return _STATE["orig_tensor_rmatmul"](self, other)


def _cleanup():
    try:
        if _STATE.get("patched"):
            unpatch_matmul()
        ext = _STATE.get("ext")
        if ext is not None:
            ext.clear_cache()
    except Exception:
        pass


def patch_matmul(table_path=None, kernel_path=None, include_fallback_entries=True):
    """Patch torch.matmul and Tensor matmul/@ to dispatch through the static LUT.

    Parameters
    ----------
    table_path : str, optional
        Path to the JSON lookup table; defaults to the bundled table.
    kernel_path : str, optional
        Path to the linked AscendC kernel object; defaults to the bundled one.
    include_fallback_entries : bool, default True
        Also serve table entries selected from the baseline tiling that still won
        the verified 1v1 check. Set False to serve only model non-fallback entries.

    Returns
    -------
    dict
        Metadata of the loaded table (same as ``table_meta()``).

    Notes
    -----
    Calling ``patch_matmul`` repeatedly is safe (idempotent). Shapes/dtypes/layouts
    not covered by the table, or any shape whose table launch is unavailable,
    fall back to the original ``torch.matmul`` semantics.
    """
    global _CLEANUP_REGISTERED
    with _LOCK:
        if _STATE["patched"]:
            return _STATE["meta"] or {}

        import torch
        import torch_npu  # noqa: F401  (registers the PrivateUse1 NPU backend)

        from . import _C as ext

        table_path = os.path.abspath(table_path or DEFAULT_TABLE)
        kernel_path = os.path.abspath(kernel_path or DEFAULT_KERNEL)
        if not os.path.isfile(table_path):
            raise FileNotFoundError(f"lookup table not found: {table_path}")
        if not os.path.isfile(kernel_path):
            raise FileNotFoundError(f"probe kernel object not found: {kernel_path}")

        meta, entries = _load_entries(table_path, include_fallback_entries)
        ext.configure(kernel_path, entries)

        _STATE["torch"] = torch
        _STATE["ext"] = ext
        _STATE["orig_torch_matmul"] = torch.matmul
        _STATE["orig_tensor_matmul"] = torch.Tensor.matmul
        _STATE["orig_tensor_rmatmul"] = getattr(torch.Tensor, "__rmatmul__", None)
        _STATE["orig_tensor_matmul_dunder"] = torch.Tensor.__matmul__
        _STATE["meta"] = meta
        _STATE["table_path"] = table_path
        _STATE["kernel_path"] = kernel_path

        # Public torch.matmul -> raw CPython fastcall entry point (lowest host
        # overhead). Tensor.matmul / @ get method descriptors created by the
        # extension so instance binding also stays in C++.
        torch.matmul = getattr(ext, "matmul_fast", ext.matmul)
        if hasattr(ext, "tensor_matmul_descriptor"):
            torch.Tensor.matmul = ext.tensor_matmul_descriptor()
            torch.Tensor.__matmul__ = ext.tensor_dunder_matmul_descriptor()
        else:
            torch.Tensor.matmul = _patched_tensor_matmul
            torch.Tensor.__matmul__ = _patched_tensor_matmul
        if _STATE["orig_tensor_rmatmul"] is not None:
            torch.Tensor.__rmatmul__ = _patched_tensor_rmatmul

        _STATE["patched"] = True
        if not _CLEANUP_REGISTERED:
            atexit.register(_cleanup)
            _CLEANUP_REGISTERED = True
        return meta


def unpatch_matmul():
    """Restore the original torch.matmul / Tensor matmul attributes."""
    with _LOCK:
        if not _STATE["patched"]:
            return False
        torch = _STATE["torch"]
        try:
            torch.matmul = _STATE["orig_torch_matmul"]
            torch.Tensor.matmul = _STATE["orig_tensor_matmul"]
            torch.Tensor.__matmul__ = _STATE["orig_tensor_matmul_dunder"]
            if (_STATE["orig_tensor_rmatmul"] is not None
                    and _STATE["orig_tensor_matmul"] is not None
                    and getattr(torch.Tensor, "__rmatmul__", None) is _patched_tensor_rmatmul):
                torch.Tensor.__rmatmul__ = _STATE["orig_tensor_rmatmul"]
        finally:
            _STATE["patched"] = False
        ext = _STATE.get("ext")
        if ext is not None:
            ext.clear_cache()
        return True


def is_patched():
    """Return True if patch_matmul() is currently active."""
    return bool(_STATE["patched"])


def stats():
    """Return native runtime counters (table size, hits, misses, fallbacks, ...)."""
    if _STATE["patched"] and _STATE["ext"] is not None:
        return dict(_STATE["ext"].stats())
    return {}


def table_meta():
    """Return metadata of the currently loaded lookup table."""
    return _STATE["meta"] or {}
