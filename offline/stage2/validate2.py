"""Correctness validation of all 1200 shapes x 48 tilings on the probe kernel."""
import json, math, os, sys, time
import torch, torch_npu
import common2 as c2
import runtime2 as rt

BASE = c2.BASE2
lib, fh = rt.init_lib()
shapes = json.load(open(f'{BASE}/tilings1200.json'))
outdir = f'{BASE}/val2'
os.makedirs(outdir, exist_ok=True)

lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
hi = int(sys.argv[2]) if len(sys.argv) > 2 else len(shapes)
stream = torch.npu.current_stream().npu_stream


def validate_shape(si, s):
    M, K, N = s['M'], s['K'], s['N']
    chunks = rt.chunk_plan(N)
    torch.manual_seed(0)
    a = torch.randn(M, K, dtype=torch.bfloat16, device='npu')
    b = torch.randn(K, N, dtype=torch.bfloat16, device='npu')
    ref = torch.matmul(a, b)
    torch.npu.synchronize()
    if len(chunks) > 1:
        bchunks = [b[:, cs:ce].contiguous() for cs, ce in chunks]
        del b
    else:
        bchunks = [b]
    cchunks = [torch.empty(M, ce - cs, dtype=torch.bfloat16, device='npu') for cs, ce in chunks]
    ref_norm2 = 0.0
    for cs, ce in chunks:
        ref_norm2 += ref[:, cs:ce].float().pow(2).sum().item()
    results = []
    for ti, t in enumerate(s['tilings']):
        t0 = time.time()
        diff2 = 0.0; maxdiff = 0.0; ok = True
        for ci, (cs, ce) in enumerate(chunks):
            Nc = ce - cs
            vec = rt.make_chunk_tiling(t, Nc)
            e, tarr = rt.launch_chunk(lib, fh, stream, vec, t['usedCoreNum'], a, bchunks[ci], cchunks[ci])
            try:
                torch.npu.synchronize()
            except Exception as ex:
                print(f'EXC {si}:{ti} chunk{ci}: {str(ex)[:120]}', flush=True)
                ok = False; break
            d = cchunks[ci].float() - ref[:, cs:ce].float()
            maxdiff = max(maxdiff, d.abs().max().item())
            diff2 += d.pow(2).sum().item()
            del d
        rel = math.sqrt(diff2 / max(ref_norm2, 1e-30))
        good = ok and rel < 1e-2
        results.append({'ti': ti, 'tag': t['_tag'], 'ok': bool(good),
                        'rel': rel, 'maxdiff': maxdiff, 'nchunks': len(chunks),
                        'wall_s': round(time.time() - t0, 4)})
    rec = {'idx': si, 'M': M, 'K': K, 'N': N, 'category': s['category'],
           'split': s['split'], 'chunks': chunks,
           'n_ok': sum(1 for r in results if r['ok']),
           'n_tilings': len(s['tilings']), 'results': results}
    with open(f'{outdir}/shape_{si:04d}.json', 'w') as f:
        json.dump(rec, f, indent=1)
    del a, bchunks, cchunks, ref
    torch.npu.empty_cache()


t_start = time.time()
for si in range(lo, hi):
    vf = f'{outdir}/shape_{si:04d}.json'
    if os.path.exists(vf):
        try:
            old = json.load(open(vf))
            if old.get('n_ok') == old.get('n_tilings') == len(shapes[si]['tilings']):
                if si % 100 == 0:
                    print(f'HAVE shape {si}', flush=True)
                continue
        except Exception:
            pass
    s = shapes[si]
    t0 = time.time()
    print(f'SHAPE {si} {s["M"]}x{s["K"]}x{s["N"]} {s["category"]} split={s["split"]}', flush=True)
    validate_shape(si, s)
    print(f'DONE shape {si} elapsed={time.time()-t0:.2f}s total={time.time()-t_start:.1f}s', flush=True)
print('VALIDATION COMPLETE', flush=True)
