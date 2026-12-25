"""Profile one batch of Stage-2 shapes with torch_npu Level1 text profiler."""
import ctypes, json, os, shutil, sys, time
import torch, torch_npu
from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler
from torch_npu.profiler import _ExperimentalConfig, ProfilerLevel, ExportType
import common2 as c2
import runtime2 as rt

BASE = c2.BASE2
WARM = 2
TRIALS = 3
lo = int(sys.argv[1])
hi = int(sys.argv[2])
OUT = f'/tmp/stage2_prof/b_{lo:04d}_{hi:04d}'
PLAN_DIR = f'{BASE}/profile_batches'
os.makedirs(PLAN_DIR, exist_ok=True)
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT, exist_ok=True)

lib, fh = rt.init_lib()
shapes = json.load(open(f'{BASE}/tilings1200.json'))
shape_slice = shapes[lo:hi]
print(f'batch [{lo},{hi}) nshapes={len(shape_slice)}', flush=True)

# valid tiling indices from validation results
valid = {}
for si in range(lo, hi):
    vf = f'{BASE}/val2/shape_{si:04d}.json'
    vr = json.load(open(vf))
    okt = sorted(r['ti'] for r in vr['results'] if r.get('ok'))
    valid[si] = okt
    assert len(okt) > 0, (si, len(okt))
print('valid counts min/max', min(len(v) for v in valid.values()),
      max(len(v) for v in valid.values()), flush=True)

# Precreate all tiling tensors outside profiler.
tvecs = {}
for si in range(lo, hi):
    s = shapes[si]
    chunks = rt.chunk_plan(s['N'])
    tvecs[si] = {}
    for ti in valid[si]:
        t = s['tilings'][ti]
        arrs = []
        for cs, ce in chunks:
            vec = rt.make_chunk_tiling(t, ce - cs)
            arrs.append((torch.tensor(vec, dtype=torch.int32, device='npu'),
                         int(t['usedCoreNum'])))
        tvecs[si][ti] = arrs
torch.npu.synchronize()
print('tiling tensors ready', flush=True)

row_meta = []
prof = profile(
    activities=[ProfilerActivity.NPU],
    experimental_config=_ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1,
        export_type=[ExportType.Text],
    ),
    on_trace_ready=tensorboard_trace_handler(OUT),
)
t_start = time.time()
with prof:
    for si in range(lo, hi):
        s = shapes[si]
        M, K, N = s['M'], s['K'], s['N']
        chunks = rt.chunk_plan(N)
        a = torch.empty((M, K), dtype=torch.bfloat16, device='npu')
        bchunks = [torch.empty((K, ce - cs), dtype=torch.bfloat16, device='npu') for cs, ce in chunks]
        cchunks = [torch.empty((M, ce - cs), dtype=torch.bfloat16, device='npu') for cs, ce in chunks]
        ap = ctypes.c_void_p(a.data_ptr())
        bp = [ctypes.c_void_p(x.data_ptr()) for x in bchunks]
        cp = [ctypes.c_void_p(x.data_ptr()) for x in cchunks]
        for ti in valid[si]:
            arrs = tvecs[si][ti]
            st = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            for _ in range(WARM):
                for ci in range(len(chunks)):
                    tarr, used = arrs[ci]
                    lib.probe_launch(fh, used, st, ap, bp[ci], cp[ci],
                                     ctypes.c_void_p(tarr.data_ptr()))
                    row_meta.append(None)
            for tr in range(TRIALS):
                for ci in range(len(chunks)):
                    tarr, used = arrs[ci]
                    lib.probe_launch(fh, used, st, ap, bp[ci], cp[ci],
                                     ctypes.c_void_p(tarr.data_ptr()))
                    row_meta.append([si, ti, tr, ci])
            torch.npu.synchronize()
        del a, bchunks, cchunks, ap, bp, cp
        torch.npu.empty_cache()
        if (si - lo + 1) % 10 == 0:
            print(f'batch shape {si} ({si-lo+1}/{len(shape_slice)}) elapsed={time.time()-t_start:.1f}s', flush=True)
    torch.npu.synchronize()

print('capture done elapsed', round(time.time() - t_start, 2), 'launches', len(row_meta), flush=True)
plan = {
    'lo': lo, 'hi': hi, 'warm': WARM, 'trials': TRIALS,
    'valid': {str(k): v for k, v in valid.items()},
    'row_meta': row_meta,
}
with open(f'{PLAN_DIR}/plan_{lo:04d}_{hi:04d}.json', 'w') as f:
    json.dump(plan, f)
print('wrote plan', flush=True)
