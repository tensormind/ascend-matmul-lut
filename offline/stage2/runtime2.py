"""Runtime (torch_npu + probe kernel) helpers for Stage 2."""
import ctypes, math
import torch, torch_npu
import common2 as c2


def init_lib():
    torch.npu.set_device(0)
    lib = ctypes.CDLL(f'{c2.PROBE_DIR}/libprobe.so')
    lib.probe_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                               ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    lib.probe_load.restype = ctypes.c_int
    lib.probe_launch.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.probe_launch.restype = ctypes.c_int
    bh = ctypes.c_void_p(); fh = ctypes.c_void_p()
    rc = lib.probe_load(f'{c2.PROBE_DIR}/matmul_probe_linked.o'.encode(),
                        b'matmul_probe_kernel', ctypes.byref(bh), ctypes.byref(fh))
    assert rc == 0, rc
    return lib, fh


def chunk_plan(N):
    """Split N into balanced chunks each < 65536 (ND2NZ uint16 src stride)."""
    if N < 65536:
        return [(0, N)]
    k = math.ceil(N / 65280)
    chunk = ((math.ceil(N / k) + 15) // 16) * 16
    chunks = []
    s = 0
    while s < N:
        e = min(N, s + chunk)
        chunks.append((s, e))
        s = e
    assert all((e - s) < 65536 for s, e in chunks)
    return chunks


def make_chunk_tiling(t, Nc):
    d = dict(t)
    d['N'] = Nc
    return [int(d[k]) for k in c2.FIELDS]


def launch_chunk(lib, fh, stream, tiling_vec, used, a, b, c):
    tarr = torch.tensor(tiling_vec, dtype=torch.int32, device='npu')
    e = lib.probe_launch(fh, used, ctypes.c_void_p(stream),
                         ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()),
                         ctypes.c_void_p(c.data_ptr()), ctypes.c_void_p(tarr.data_ptr()))
    return e, tarr
