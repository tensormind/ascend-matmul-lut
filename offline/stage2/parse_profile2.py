"""Parse Stage-2 profiler batch CSVs into per-shape timing1200.json."""
import glob, json, os, re, statistics, sys
import numpy as np
import pandas as pd
import common2 as c2

BASE = c2.BASE2
shapes = json.load(open(f'{BASE}/tilings1200.json'))
plans = sorted(glob.glob(f'{BASE}/profile_batches/plan_*.json'))
print('plans', len(plans))
assert len(plans) == 12, len(plans)

# row_meta per row -> measured trial sums
sums = {}  # (si,ti,tr) -> us
nrows_total = 0
for pf in plans:
    p = json.load(open(pf))
    lo, hi = p['lo'], p['hi']
    outdir = f'/tmp/stage2_prof/b_{lo:04d}_{hi:04d}'
    csvs = glob.glob(f'{outdir}/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv')
    assert len(csvs) == 1, (outdir, csvs)
    df = pd.read_csv(csvs[0])
    df = df[df['Name'] == 'matmul_probe_kernel'].copy()
    df['Task ID'] = pd.to_numeric(df['Task ID'], errors='coerce')
    df = df.dropna(subset=['Task ID']).sort_values('Task ID')
    meta = p['row_meta']
    assert len(df) == len(meta), (lo, hi, len(df), len(meta))
    names = df['Name'].unique().tolist()
    assert names == ['matmul_probe_kernel'], names
    durs = df['Duration(us)'].to_numpy(dtype=float)
    for m, dur in zip(meta, durs):
        if m is None:
            continue
        si, ti, tr, ci = m
        sums[(si, ti, tr)] = sums.get((si, ti, tr), 0.0) + float(dur)
    nrows_total += len(df)
    print(f'parsed batch [{lo},{hi}) rows={len(df)} measured_launches={sum(1 for x in meta if x is not None)}', flush=True)

assert nrows_total == sum(len(json.load(open(pf))['row_meta']) for pf in plans)

out = []
for si, s in enumerate(shapes):
    M, K, N = s['M'], s['K'], s['N']
    vf = f'{BASE}/val2/shape_{si:04d}.json'
    vr = json.load(open(vf))
    valmap = {r['ti']: r for r in vr['results']}
    chunks = None
    tilings_out = []
    for ti, t in enumerate(s['tilings']):
        if not valmap.get(ti, {}).get('ok'):
            continue
        trials = [sums.get((si, ti, tr), None) for tr in range(3)]
        assert all(x is not None and x > 0 for x in trials), (si, ti, trials)
        med = float(statistics.median(trials))
        # chunk count for reference (same chunk plan for every tiling of this shape)
        nt = len(vr.get('chunks', []))
        rec = {
            'ti': ti, 'tag': t['_tag'],
            'baseM': t['baseM'], 'baseN': t['baseN'], 'baseK': t['baseK'],
            'singleCoreM': t['singleCoreM'], 'singleCoreN': t['singleCoreN'],
            'stepKa': t['stepKa'], 'stepKb': t['stepKb'],
            'dbL0A': t['dbL0A'], 'dbL0B': t['dbL0B'], 'dbL0C': t['dbL0C'],
            'dbr': t['depthA1'] // t['stepKa'],
            'depthA1': t['depthA1'], 'depthB1': t['depthB1'],
            'usedCoreNum': t['usedCoreNum'],
            'nchunks': nt,
            'trial_us': [round(x, 4) for x in trials],
            'min_us': round(min(trials), 4),
            'median_us': round(med, 4),
            'max_us': round(max(trials), 4),
            'mean_us': round(float(np.mean(trials)), 4),
            'tflops': round(2 * M * K * N / (med * 1e6), 3),
            'val_rel': valmap[ti]['rel'],
            'val_maxdiff': valmap[ti]['maxdiff'],
        }
        tilings_out.append(rec)
    baseline_us = tilings_out[0]['median_us']
    oracle_us = min(x['median_us'] for x in tilings_out)
    shape_rec = {
        'idx': si, 'shape_id': s['shape_id'], 'M': M, 'K': K, 'N': N,
        'scenario': s['scenario'], 'category': s['category'], 'split': s['split'],
        'prod_op_path': s['prod_op_path'], 'baseline_tag': s['baseline_tag'],
        'chunks': nt,
        'n_tilings': len(tilings_out),
        'baseline_us': baseline_us,
        'oracle_us': oracle_us,
        'oracle_speedup': round(baseline_us / oracle_us, 4),
        'best_ti': min(tilings_out, key=lambda x: x['median_us'])['ti'],
        'worst_ti': max(tilings_out, key=lambda x: x['median_us'])['ti'],
        'tilings': tilings_out,
    }
    out.append(shape_rec)

json.dump(out, open(f'{BASE}/timing1200.json', 'w'))
print('wrote timing1200.json shapes', len(out), 'configs', sum(x['n_tilings'] for x in out))
print('total kernel rows', nrows_total)
# quick summary
sp = [s['oracle_speedup'] for s in out]
print('oracle speedup min/med/mean/max', round(min(sp), 3), round(float(np.median(sp)), 3),
      round(float(np.mean(sp)), 3), round(max(sp), 3))
baseline_best = sum(1 for s in out if s['best_ti'] == 0)
print('baseline is best on', baseline_best, '/', len(out))
