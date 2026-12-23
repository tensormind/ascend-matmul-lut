"""NPU correctness / fallback / patch-lifecycle / performance test for ascend-matmul-lut.

Run:
    PYTHONPATH=. python tests/test_patch.py
    PYTHONPATH=. python tests/test_patch.py --perf      # representative perf checks
    PYTHONPATH=. python tests/test_patch.py --perf-all  # all 39 table entries
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import ascend_matmul_lut as aml  # noqa: E402


def clear_native_cache():
    ext = aml._patch._STATE.get("ext")
    if ext is not None:
        ext.clear_cache()


def rel_err(y, ref):
    d = y.float() - ref.float()
    return (torch.linalg.vector_norm(d) / torch.linalg.vector_norm(ref.float())).item()


def test_table_hits(entries):
    print(f"[1/6] correctness for all {len(entries)} bundled table entries ...")
    for i, e in enumerate(entries):
        M, K, N = e["M"], e["K"], e["N"]
        torch.manual_seed(1000 + i)
        a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
        b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
        ref = ORIG_MATMUL(a, b)
        out = torch.matmul(a, b)
        torch.npu.synchronize()
        assert out.shape == (M, N), (e["key_str"], out.shape)
        r = rel_err(out, ref)
        assert r < 1e-3, f"{e['key_str']} rel_err={r} chunks={e['n_chunks']}"
        del a, b, ref, out
        clear_native_cache()
        torch.npu.empty_cache()
    print("      all table entries OK")


def test_routes_and_out():
    print("[2/6] torch.matmul / Tensor.matmul / @ / kwargs / out ...")
    M, K, N = 1028, 768, 3584  # bundled V2BB hit
    torch.manual_seed(7)
    a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
    b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
    ref = ORIG_MATMUL(a, b)
    torch.npu.synchronize()
    outs = [
        torch.matmul(a, b),
        a.matmul(b),
        a @ b,
        torch.matmul(input=a, other=b),
    ]
    for out in outs:
        torch.npu.synchronize()
        assert rel_err(out, ref) < 1e-3
    o = torch.empty_like(ref)
    o_ret = torch.matmul(a, b, out=o)
    torch.npu.synchronize()
    assert o_ret.data_ptr() == o.data_ptr()
    assert torch.equal(o, ref)
    o2 = torch.empty_like(ref)
    a.matmul(b, out=o2)
    torch.npu.synchronize()
    assert torch.equal(o2, ref)
    del a, b, ref, outs, o, o2
    clear_native_cache()
    torch.npu.empty_cache()
    print("      routes OK")


def test_fallbacks(entries):
    print("[3/6] lossless fallbacks (miss / dtype / layout / batch / grad / out)...")
    # Table miss shapes: bitwise identical to original torch.matmul.
    for M, K, N in [(17, 33, 19), (128, 256, 128), (64, 512, 768), (4096, 4096, 64)]:
        torch.manual_seed(11)
        a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
        b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
        ref = ORIG_MATMUL(a, b)
        y = torch.matmul(a, b)
        torch.npu.synchronize()
        assert torch.equal(ref, y), f"miss shape {M}x{K}x{N} not bitwise identical"
        del a, b, ref, y

    hit = next(e for e in entries if e["M"] == 3167 and e["K"] == 1536 and e["N"] == 512)
    M, K, N = hit["M"], hit["K"], hit["N"]
    torch.manual_seed(13)
    for dtype in (torch.float16, torch.float32):
        a = torch.randn((M, K), dtype=dtype, device="npu")
        b = torch.randn((K, N), dtype=dtype, device="npu")
        ref = ORIG_MATMUL(a, b)
        y = torch.matmul(a, b)
        torch.npu.synchronize()
        assert torch.equal(ref, y), f"dtype {dtype} fallback mismatch"
        del a, b, ref, y

    # Non-contiguous hit-shaped B must fall back.
    a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
    b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
    bt = b.t().contiguous().t()
    assert not bt.is_contiguous()
    ref = ORIG_MATMUL(a, bt)
    y = torch.matmul(a, bt)
    torch.npu.synchronize()
    assert torch.equal(ref, y)
    del a, b, bt, ref, y

    # Batched / 1D / CPU inputs must fall back.
    a3 = torch.randn((2, 17, 33), dtype=torch.bfloat16, device="npu")
    b3 = torch.randn((2, 33, 19), dtype=torch.bfloat16, device="npu")
    ref3 = ORIG_MATMUL(a3, b3)
    y3 = torch.matmul(a3, b3)
    torch.npu.synchronize()
    assert torch.equal(ref3, y3)
    del a3, b3, ref3, y3

    v = torch.randn((33,), dtype=torch.bfloat16, device="npu")
    b2 = torch.randn((33, 19), dtype=torch.bfloat16, device="npu")
    rv = ORIG_MATMUL(v, b2)
    yv = torch.matmul(v, b2)
    torch.npu.synchronize()
    assert torch.equal(rv, yv)
    del v, b2, rv, yv

    ac = torch.randn((17, 33), dtype=torch.bfloat16)
    bc = torch.randn((33, 19), dtype=torch.bfloat16)
    rc = ORIG_MATMUL(ac, bc)
    yc = torch.matmul(ac, bc)
    assert torch.equal(rc, yc)
    del ac, bc, rc, yc

    # requires_grad + grad mode must fall back and keep autograd link.
    ag = torch.randn((M, K), dtype=torch.bfloat16, device="npu", requires_grad=True)
    bg = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
    yg = torch.matmul(ag, bg)
    torch.npu.synchronize()
    assert yg.requires_grad
    yg.float().sum().backward()
    assert ag.grad is not None
    del ag, bg, yg
    torch.npu.empty_cache()

    # Shape mismatch still raises the same exception type as torch.matmul.
    a = torch.randn((17, 33), dtype=torch.bfloat16, device="npu")
    b = torch.randn((34, 19), dtype=torch.bfloat16, device="npu")
    try:
        ORIG_MATMUL(a, b)
        orig_exc = None
    except Exception as exc:  # noqa: BLE001
        orig_exc = type(exc)
    try:
        torch.matmul(a, b)
        patched_exc = None
    except Exception as exc:  # noqa: BLE001
        patched_exc = type(exc)
    assert orig_exc is not None and patched_exc is orig_exc, (orig_exc, patched_exc)
    del a, b
    clear_native_cache()
    torch.npu.empty_cache()
    print("      fallbacks OK")


def time_block(fn, reps):
    torch.npu.synchronize()
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - t0) / reps / 1000.0


def bench_pair(orig_fn, patched_fn, reps=20, blocks=4):
    for _ in range(2):
        orig_fn()
        patched_fn()
    torch.npu.synchronize()
    ts, ps = [], []
    for b in range(blocks):
        if b % 2 == 0:
            ts.append(time_block(orig_fn, reps))
            ps.append(time_block(patched_fn, reps))
        else:
            ps.append(time_block(patched_fn, reps))
            ts.append(time_block(orig_fn, reps))
    return statistics.median(ts), statistics.median(ps)


def test_perf(entries, all_entries):
    print("[4/6] performance (original torch.matmul vs patched) ...")
    if all_entries:
        chosen = entries
    else:
        # Representative V2BB + 2/3-chunk lm_head shapes.
        picked = {(1818, 2048, 768), (394, 4096, 1024), (3, 768, 151936),
                  (1, 768, 128256), (12, 1536, 65536), (2, 1280, 65536)}
        chosen = [e for e in entries if (e["M"], e["K"], e["N"]) in picked]
    ratios = []
    for e in chosen:
        M, K, N = e["M"], e["K"], e["N"]
        torch.manual_seed(17)
        a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
        b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
        torch.matmul(a, b)  # warm plan / weight chunk cache
        torch.npu.synchronize()
        t_orig, t_patch = bench_pair(lambda: ORIG_MATMUL(a, b), lambda: torch.matmul(a, b))
        ratios.append(t_orig / t_patch)
        print(f"      {M}x{K}x{N} ({e['category']}, {e['n_chunks']}c): "
              f"torch={t_orig:.1f}us patched={t_patch:.1f}us speedup={t_orig / t_patch:.2f}x")
        del a, b
        clear_native_cache()
        torch.npu.empty_cache()
    print(f"      summary n={len(ratios)} mean={statistics.mean(ratios):.3f}x "
          f"median={statistics.median(ratios):.3f}x min={min(ratios):.3f}x")
    assert statistics.median(ratios) > 1.05, "patch should win on verified entries"
    return ratios


def test_stats_and_lifecycle(entries):
    print("[5/6] stats / patch idempotence / unpatch / re-patch ...")
    M, K, N = entries[0]["M"], entries[0]["K"], entries[0]["N"]
    a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
    b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
    before = aml.stats()
    _ = torch.matmul(a, b)
    _ = torch.matmul(a, b)
    torch.npu.synchronize()
    after = aml.stats()
    assert after["dispatched"] >= before["dispatched"] + 1
    assert after["table_size"] == len(entries)
    del a, b
    clear_native_cache()
    torch.npu.empty_cache()

    assert aml.patch_matmul() == aml.table_meta()  # idempotent
    assert aml.is_patched()
    assert aml.unpatch_matmul() is True
    assert aml.is_patched() is False
    assert torch.matmul is ORIG_MATMUL
    assert torch.Tensor.matmul is ORIG_TENSOR_MATMUL
    assert torch.Tensor.__matmul__ is ORIG_TENSOR_DUNDER
    assert aml.unpatch_matmul() is False

    # Re-patch works and resets counters.
    meta = aml.patch_matmul()
    assert meta["entry_count"] == len(entries)
    assert aml.stats()["calls"] == 0
    a = torch.randn((M, K), dtype=torch.bfloat16, device="npu")
    b = torch.randn((K, N), dtype=torch.bfloat16, device="npu")
    ref = ORIG_MATMUL(a, b)
    y = torch.matmul(a, b)
    torch.npu.synchronize()
    assert rel_err(y, ref) < 1e-3
    del a, b, ref, y
    clear_native_cache()
    torch.npu.empty_cache()
    print("      lifecycle OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--perf-all", action="store_true")
    args = parser.parse_args()

    global ORIG_MATMUL, ORIG_TENSOR_MATMUL, ORIG_TENSOR_DUNDER
    torch.npu.set_device(0)
    ORIG_MATMUL = torch.matmul
    ORIG_TENSOR_MATMUL = torch.Tensor.matmul
    ORIG_TENSOR_DUNDER = torch.Tensor.__matmul__

    table_path = os.path.join(ROOT, "ascend_matmul_lut", "data", "tiling_lookup.json")
    with open(table_path, "r", encoding="utf-8") as f:
        entries = json.load(f)["entries"]

    meta = aml.patch_matmul()
    assert meta["entry_count"] == len(entries)
    assert aml.is_patched()
    assert torch.matmul is not ORIG_MATMUL
    print(f"patched: {len(entries)} table entries, kernel loaded lazily")

    test_table_hits(entries)
    test_routes_and_out()
    test_fallbacks(entries)
    if args.perf or args.perf_all:
        test_perf(entries, all_entries=args.perf_all)
    else:
        print("[4/6] performance skipped (use --perf or --perf-all)")
    test_stats_and_lifecycle(entries)

    print("[6/6] final stats:", aml.stats())
    assert aml.stats()["launch_errors"] == 0
    assert aml.stats()["kernel_loaded"] is True
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
