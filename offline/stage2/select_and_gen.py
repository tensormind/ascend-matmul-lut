"""Select 1200 shapes and generate 48 legal, diverse tilings per shape for Stage 2."""
import json, math, random, collections, time, sys, os
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import common2 as c2

# Upstream 10k-shape inputs (shapes.json / tiling_10k.json / kernel_timing.json)
# are read from TILING_STUDY_ROOT when present (only needed by select_shapes()).
DATA_ROOT = os.environ.get('TILING_STUDY_ROOT', os.path.dirname(BASE))
TARGET = 48
L1_TOTAL = c2.L1_TOTAL
L0A = c2.L0A
L0B = c2.L0B
L0C = c2.L0C
MAX_CORES = c2.MAX_CORES


def mem_bytes(s):
    return 2 * (s['M'] * s['K'] + s['K'] * s['N'] + s['M'] * s['N'])


def category(s, t):
    if s['scenario'] == 'llm_lm_head':
        return 'lm_head'
    if t['op_path'] == 'V2AOE':
        return 'V2'
    return t['op_path']


def select_shapes(n_total=1200, seed=20261223):
    shapes = json.load(open(f'{DATA_ROOT}/shapes.json'))
    tilings = json.load(open(f'{DATA_ROOT}/tiling_10k.json'))
    timing = json.load(open(f'{DATA_ROOT}/kernel_timing.json'))
    assert len(shapes) == len(tilings) == len(timing)

    # eligible pool with valid production-derived baseline
    pools = collections.defaultdict(list)
    for i, (s, t) in enumerate(zip(shapes, tilings)):
        if s['K'] % 16 or s['N'] % 16:
            continue
        if mem_bytes(s) > 500 * 1024 * 1024:
            continue
        if t['singleCoreK'] != s['K']:
            continue
        d, tag = c2.make_prod_baseline(s, t)
        if d is None:
            continue
        pools[category(s, t)].append(i)

    # Category quotas: keep strong representation of all production paths,
    # over-sampling the scarce lm_head shapes.
    quotas = collections.Counter({'V2': 450, 'V2BB': 300, 'V3': 270, 'lm_head': 180})
    assert sum(quotas.values()) == n_total
    rng = random.Random(seed)
    selected = []

    def stratified_pick(idxs, n):
        if len(idxs) <= n:
            return sorted(idxs)
        scored = sorted(idxs, key=lambda i: shapes[i]['M'] * shapes[i]['K'] * shapes[i]['N'])
        out = []
        for k in range(n):
            lo = int(k * len(scored) / n)
            hi = int((k + 1) * len(scored) / n)
            cand = scored[lo:hi]
            # deterministic random pick inside FLOP quantile
            out.append(cand[rng.randrange(len(cand))])
        return out

    for cat in ['V2', 'V2BB', 'V3', 'lm_head']:
        q = min(quotas[cat], len(pools[cat]))
        selected += [(i, cat) for i in stratified_pick(pools[cat], q)]
        print('pool', cat, len(pools[cat]), 'selected', q, flush=True)
    # Top up any shortfall from the full eligible pool.
    if len(selected) < n_total:
        used_ids = {i for i, _ in selected}
        rest = [i for cat in ['V2', 'V2BB', 'V3', 'lm_head'] for i in pools[cat] if i not in used_ids]
        rng.shuffle(rest)
        for i in rest[:n_total - len(selected)]:
            s = shapes[i]; t = tilings[i]
            selected.append((i, category(s, t)))
    assert len(selected) == n_total
    selected.sort(key=lambda x: x[0])

    # Stratified train/val/test split by category x FLOP quartile (70/10/20).
    by_cat = collections.defaultdict(list)
    for si, (i, cat) in enumerate(selected):
        by_cat[cat].append(si)
    split = ['train'] * n_total
    rng2 = random.Random(seed + 1)
    for cat, idxs in by_cat.items():
        scored = sorted(idxs, key=lambda k: shapes[selected[k][0]]['M'] * shapes[selected[k][0]]['K'] * shapes[selected[k][0]]['N'])
        n = len(scored)
        n_val = int(round(n * 0.10))
        n_test = int(round(n * 0.20))
        # assign deterministically within each FLOP stratum
        for k, si in enumerate(scored):
            r = (k * 10) / n
            if k % 10 == 0 and sum(1 for x in scored[:k] if split[x] == 'val') < n_val:
                split[si] = 'val'
            elif (k % 5 == 2 or k % 5 == 4) and sum(1 for x in scored[:k] if split[x] == 'test') < n_test:
                split[si] = 'test'
            else:
                split[si] = 'train'
        # fix counts exactly
        cur = collections.Counter(split[si] for si in scored)
        for want, name in [(n_val, 'val'), (n_test, 'test'), (n - n_val - n_test, 'train')]:
            diff = want - cur[name]
            if diff > 0:
                for si in scored:
                    if diff == 0: break
                    if split[si] != name:
                        cur[split[si]] -= 1
                        split[si] = name; cur[name] += 1; diff -= 1
            elif diff < 0:
                for si in reversed(scored):
                    if diff == 0: break
                    if split[si] == name:
                        cur[name] -= 1; diff += 1; split[si] = 'train' if name != 'train' else 'val'
                        cur[split[si]] += 1

    out = []
    for rank, (i, cat) in enumerate(selected):
        s = shapes[i]; t = tilings[i]; tm = timing[i]
        d, tag = c2.make_prod_baseline(s, t)
        assert d is not None
        out.append({
            'idx': rank, 'shape_id': s['id'], 'pool_index': i,
            'M': s['M'], 'K': s['K'], 'N': s['N'],
            'scenario': s['scenario'], 'category': cat,
            'prod_op_path': t['op_path'], 'split': split[rank],
            'prod_tiling': {k: t.get(k) for k in ['used_core_num','baseM','baseN','baseK','singleCoreM','singleCoreN','singleCoreK','depthA1','depthB1','stepM','stepN','dbL0C']},
            'prod_kernel_op': tm['kernel_op'], 'prod_matmul_us': tm['matmul_us'],
            'prod_total_us': tm['total_us'], 'prod_raw': t.get('raw'),
            'baseline_tiling': d, 'baseline_tag': tag,
            'mem_bytes': mem_bytes(s), 'flops': 2 * s['M'] * s['K'] * s['N'],
        })
    json.dump(out, open(f'{BASE}/shapes1200.json', 'w'), indent=1)
    print('wrote shapes1200.json', len(out))
    print('split', collections.Counter(r['split'] for r in out))
    print('categories', collections.Counter(r['category'] for r in out))
    print('category x split', collections.Counter((r['category'], r['split']) for r in out))
    print('baseline tags', collections.Counter(r['baseline_tag'] for r in out))
    print('max mem MB', max(r['mem_bytes'] for r in out) / 1048576)
    return out


# ---------------- tiling space ----------------
def feasible_base_triples(shape, prod_bk=None):
    M, N, K = shape['M'], shape['N'], shape['K']
    max_bm = min(512, max(64, c2.align16(M)))
    max_bn = min(512, max(64, c2.align16(N)))
    bm_pool = [16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 384, 512]
    bn_pool = [16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512]
    bk_pool = [16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024]
    if prod_bk and prod_bk not in bk_pool and prod_bk <= 1024 and prod_bk % 16 == 0:
        bk_pool.append(prod_bk)
    bms = [x for x in bm_pool if x <= max_bm]
    bns = [x for x in bn_pool if x <= max_bn]
    bks = [x for x in bk_pool if K % x == 0]
    out = []
    for bm in bms:
        for bn in bns:
            if bm * bn * 4 > L0C:
                continue
            for bk in bks:
                if bm * bk * 2 > L0A or bn * bk * 2 > L0B:
                    continue
                out.append((bm, bn, bk))
    return out


def fit_sc(shape, bm, bn, scM=None, scN=None):
    M, N = shape['M'], shape['N']
    scM = max(bm, scM or bm)
    scN = max(bn, scN or bn)
    scM = ((scM + bm - 1) // bm) * bm
    scN = ((scN + bn - 1) // bn) * bn
    for _ in range(40):
        gM = math.ceil(M / scM); gN = math.ceil(N / scN)
        if gM * gN <= 8192:
            return scM, scN
        if gM >= gN:
            scM *= 2
        else:
            scN *= 2
    return None


def primary_for_triple(shape, bm, bn, bk, dbC=1, dbA_pref=None, used=None):
    sc = fit_sc(shape, bm, bn)
    if sc is None:
        return None
    scM, scN = sc
    dbs = [dbA_pref] if dbA_pref in (1, 2) else [2, 1]
    for dbA in dbs:
        pair = c2.best_step_pair(shape, bm, bn, bk, dbA=dbA, dbC=dbC, dbrA=2, dbrB=2)
        if pair is None:
            continue
        d = c2.build(shape, bm, bn, bk, scM, scN, pair[0], pair[1],
                     dbA, dbA, dbC, 2, 2, used)
        if c2.validate(d):
            return d
    return None


def heuristic_score(shape, d):
    M, K, N = shape['M'], shape['K'], shape['N']
    bm, bn, bk = d['baseM'], d['baseN'], d['baseK']
    scM, scN = d['singleCoreM'], d['singleCoreN']
    gM = math.ceil(M / scM); gN = math.ceil(N / scN)
    tiles = gM * gN
    used = d['usedCoreNum']
    waves = math.ceil(tiles / used)
    tail_util = (M * N) / max(1.0, tiles * scM * scN)
    inten = (bm * bn * bk) / max(1.0, bm * bk + bn * bk + bm * bn)
    reuse = 0.15 * math.log2(1 + d['stepKa']) + 0.15 * math.log2(1 + d['stepKb'])
    db_gain = 0.15 if d['dbL0A'] == 2 else 0.0
    l1_gain = 0.10 if d['depthA1'] == 2 * d['stepKa'] else 0.0
    parallel = (M * N) / max(1.0, waves * scM * scN)
    return math.log2(max(parallel * tail_util * inten, 1e-9)) + reuse + db_gain + l1_gain


def pick_step_variant(shape, bm, bn, bk, dbA, dbC, dbrA, dbrB, ref_pair, factor):
    """Closest valid (stepKa, stepKb) to ref_pair * factor."""
    pairs = c2.valid_step_pairs(shape, bm, bn, bk, dbA, dbC, dbrA, dbrB)
    if not pairs:
        return None
    ta = max(1, ref_pair[0] * factor)
    tb = max(1, ref_pair[1] * factor)
    def dist(ab):
        return (abs(math.log2(ab[0] / ta)) + abs(math.log2(ab[1] / tb)),
                -math.log2(ab[0]) - math.log2(ab[1]))
    return min(pairs, key=dist)


def gen_candidates(shape, prod_tiling, baseline, baseline_tag):
    M, K, N = shape['M'], shape['K'], shape['N']
    triples = feasible_base_triples(shape, (prod_tiling or {}).get('baseK'))
    primaries = []
    for (bm, bn, bk) in triples:
        d = primary_for_triple(shape, bm, bn, bk, dbC=1)
        if d is not None:
            primaries.append(d)
    if not primaries:
        # fallback: production base tile with any legal step
        bm = shape['baseline_tiling']['baseM']; bn = shape['baseline_tiling']['baseN']; bk = shape['baseline_tiling']['baseK']
        d = primary_for_triple(shape, bm, bn, bk, dbC=1, used=shape['baseline_tiling']['usedCoreNum'])
        if d is not None:
            primaries.append(d)

    final = []
    fseen = set()
    def add_final(d, tag):
        if d is None or not c2.validate(d):
            return False
        kk = c2.key(d)
        if kk in fseen:
            return False
        fseen.add(kk)
        dd = dict(d); dd['_tag'] = tag
        final.append(dd)
        return True

    # 1) production baseline is always candidate 0
    add_final(baseline, baseline_tag if baseline_tag in ('prod_exact', 'prod_proxy') else 'prod_proxy')

    ranked = sorted(primaries, key=lambda d: heuristic_score(shape, d), reverse=True)
    # 2) top heuristic primaries
    for i, d in enumerate(ranked[:10]):
        add_final(d, 'anchor_top')

    def triple_feat(d):
        return [math.log2(d['baseM'] / 16), math.log2(d['baseN'] / 16),
                math.log2(d['baseK'] / 16), math.log2(d['stepKa'] + d['stepKb'])]

    if ranked:
        # 3) axial anchors
        for axis, name, pickmax in [
            ('baseM', 'anchor_small_bm', False), ('baseM', 'anchor_large_bm', True),
            ('baseN', 'anchor_small_bn', False), ('baseN', 'anchor_large_bn', True),
            ('baseK', 'anchor_small_bk', False), ('baseK', 'anchor_large_bk', True)]:
            cands = sorted(primaries, key=lambda d: (d[axis], -heuristic_score(shape, d)), reverse=pickmax)
            add_final(cands[0], name)
        add_final(ranked[len(ranked) // 2], 'anchor_mid')

        # 4) farthest-point diverse primaries
        chosen = [ranked[0]]
        chosen_f = [triple_feat(ranked[0])]
        while len(chosen) < min(14, len(ranked)):
            best = None; best_score = -1.0; best_f = None
            for d in ranked:
                if any(c2.key(d) == c2.key(c) for c in chosen):
                    continue
                f = triple_feat(d)
                dist = min(sum((a - b) ** 2 for a, b in zip(f, cf)) ** 0.5 for cf in chosen_f)
                val = dist + 0.02 * (heuristic_score(shape, d) - heuristic_score(shape, ranked[0]))
                if val > best_score:
                    best_score = val; best = d; best_f = f
            if best is None:
                break
            chosen.append(best); chosen_f.append(best_f)
        for d in chosen[1:]:
            add_final(d, 'div_base')

    # 5) single-factor variations around top / mid / small references
    refs = []
    if ranked:
        refs.append((ranked[0], 'best'))
        if len(ranked) > 2:
            refs.append((ranked[len(ranked) // 2], 'mid'))
        refs.append((sorted(primaries, key=lambda d: (d['baseM'], d['baseN'], d['baseK']))[0], 'small'))
    for ref, rname in refs:
        bm, bn, bk = ref['baseM'], ref['baseN'], ref['baseK']
        dbA, dbC = ref['dbL0A'], ref['dbL0C']
        dbrA, dbrB = ref['depthA1'] // ref['stepKa'], ref['depthB1'] // ref['stepKb']
        ref_pair = (ref['stepKa'], ref['stepKb'])
        for factor, fname in [(0.5, 'stephalf'), (0.25, 'stepqtr')]:
            pair = pick_step_variant(shape, bm, bn, bk, dbA, dbC, dbrA, dbrB, ref_pair, factor)
            if pair:
                d = c2.build(shape, bm, bn, bk, ref['singleCoreM'], ref['singleCoreN'],
                             pair[0], pair[1], dbA, dbA, dbC, dbrA, dbrB, ref['usedCoreNum'])
                add_final(d, f'{rname}_{fname}')
        # step=1 pair
        pair = pick_step_variant(shape, bm, bn, bk, dbA, dbC, dbrA, dbrB, (1, 1), 1.0)
        if pair and pair == (1, 1):
            d = c2.build(shape, bm, bn, bk, ref['singleCoreM'], ref['singleCoreN'],
                         pair[0], pair[1], dbA, dbA, dbC, dbrA, dbrB, ref['usedCoreNum'])
            add_final(d, f'{rname}_step1')
        # dbr=1 single L1 buffer (keep step if valid with dbr=1, else best)
        pair = pick_step_variant(shape, bm, bn, bk, dbA, dbC, 1, 1, ref_pair, 1.0)
        if pair:
            d = c2.build(shape, bm, bn, bk, ref['singleCoreM'], ref['singleCoreN'],
                         pair[0], pair[1], dbA, dbA, dbC, 1, 1, ref['usedCoreNum'])
            add_final(d, f'{rname}_singlebuf')
        # db1
        d = primary_for_triple(shape, bm, bn, bk, dbC=dbC, dbA_pref=1, used=ref['usedCoreNum'])
        if d:
            d['singleCoreM'], d['singleCoreN'] = ref['singleCoreM'], ref['singleCoreN']
            # primary uses base sc; rebuild with ref sc to keep only db changed
            pair = (d['stepKa'], d['stepKb'])
            d2 = c2.build(shape, bm, bn, bk, ref['singleCoreM'], ref['singleCoreN'],
                          pair[0], pair[1], 1, 1, dbC,
                          d['depthA1'] // d['stepKa'], d['depthB1'] // d['stepKb'], ref['usedCoreNum'])
            add_final(d2, f'{rname}_db1')
        # dbC2
        if dbC == 1:
            d = primary_for_triple(shape, bm, bn, bk, dbC=2, dbA_pref=dbA, used=ref['usedCoreNum'])
            if d:
                pair = (d['stepKa'], d['stepKb'])
                d2 = c2.build(shape, bm, bn, bk, ref['singleCoreM'], ref['singleCoreN'],
                              pair[0], pair[1], dbA, dbA, 2,
                              d['depthA1'] // d['stepKa'], d['depthB1'] // d['stepKb'], ref['usedCoreNum'])
                add_final(d2, f'{rname}_dbC2')
        # scM/scN 2x
        for axis, mult, name in [('M', 2, 'scM2x'), ('N', 2, 'scN2x')]:
            sm = ref['singleCoreM'] * mult if axis == 'M' else ref['singleCoreM']
            sn = ref['singleCoreN'] * mult if axis == 'N' else ref['singleCoreN']
            d = c2.build(shape, bm, bn, bk, sm, sn, ref['stepKa'], ref['stepKb'],
                         dbA, dbA, dbC, dbrA, dbrB, ref['usedCoreNum'])
            add_final(d, f'{rname}_{name}')
        # reduced core count
        total_tiles = math.ceil(M / ref['singleCoreM']) * math.ceil(N / ref['singleCoreN'])
        full = min(MAX_CORES, total_tiles)
        for frac, name in [(0.5, 'cores50'), (0.25, 'cores25')]:
            u = max(1, int(full * frac))
            if u < ref['usedCoreNum']:
                d = dict(ref); d['usedCoreNum'] = u
                add_final(d, f'{rname}_{name}')

    # 6) weighted farthest-point fill from remaining primaries
    if len(final) < TARGET and ranked:
        remaining = [d for d in ranked if c2.key(d) not in fseen]
        all_feats = [triple_feat(d) + [math.log2(max(1, d['usedCoreNum']))] for d in final]
        if all_feats:
            dim = len(all_feats[0])
            mins = [min(f[j] for f in all_feats) for j in range(dim)]
            maxs = [max(f[j] for f in all_feats) for j in range(dim)]
            def norm(f):
                return [(f[j] - mins[j]) / (maxs[j] - mins[j] + 1e-9) for j in range(dim)]
            chosen_f = [norm(f) for f in all_feats]
            while len(final) < TARGET and remaining:
                best_i = -1; best_val = -1e9; best_f = None
                for i, d in enumerate(remaining):
                    f = norm(triple_feat(d) + [math.log2(max(1, d['usedCoreNum']))])
                    dist = min(sum((a - b) ** 2 for a, b in zip(f, cf)) ** 0.5 for cf in chosen_f)
                    val = dist + 0.01 * (heuristic_score(shape, d) - heuristic_score(shape, ranked[0]))
                    if val > best_val:
                        best_val = val; best_i = i; best_f = f
                if best_i < 0:
                    break
                d = remaining.pop(best_i)
                add_final(d, 'fill_div')
                chosen_f.append(norm(best_f))

    # 7) last resort: systematic extra step / single-core variants on feasible triples
    if len(final) < TARGET:
        for (bm, bn, bk) in triples[:80]:
            for dbA in (2, 1):
                pairs = c2.valid_step_pairs(shape, bm, bn, bk, dbA, 1, 2, 2)
                pairs = sorted(pairs, key=lambda ab: (-(ab[0] * ab[1]), ab))
                for pair in pairs[:4]:
                    sc = fit_sc(shape, bm, bn)
                    if sc is None:
                        continue
                    d = c2.build(shape, bm, bn, bk, sc[0], sc[1], pair[0], pair[1],
                                 dbA, dbA, 1, 2, 2, None)
                    add_final(d, 'extra_step')
                    if len(final) >= TARGET:
                        break
                if len(final) >= TARGET:
                    break
            if len(final) >= TARGET:
                break
    # 8) ultimate fallback: vary cores on base/primary configs
    if len(final) < TARGET:
        seeds = list(final) + list(primaries[:20])
        for d0 in seeds:
            for u in range(1, MAX_CORES + 1):
                d = dict(d0); d['usedCoreNum'] = u
                add_final(d, 'extra_core')
                if len(final) >= TARGET:
                    break
            if len(final) >= TARGET:
                break
    assert len(final) >= TARGET, (shape['M'], shape['K'], shape['N'], len(final))
    return final[:TARGET]


def generate_all():
    shapes = json.load(open(f'{BASE}/shapes1200.json'))
    t0 = time.time()
    out = []
    stats = collections.Counter()
    for si, s in enumerate(shapes):
        baseline = dict(s['baseline_tiling'])
        ts = gen_candidates(s, s.get('prod_tiling'), baseline, s['baseline_tag'])
        stats[s['baseline_tag']] += 1
        rec = {
            'idx': s['idx'], 'shape_id': s['shape_id'], 'M': s['M'], 'K': s['K'], 'N': s['N'],
            'scenario': s['scenario'], 'category': s['category'], 'split': s['split'],
            'prod_op_path': s['prod_op_path'],
            'baseline_tag': s['baseline_tag'],
            'ntilings': len(ts), 'tilings': ts,
        }
        out.append(rec)
        if (si + 1) % 50 == 0 or si == 0:
            print(f'gen {si+1}/{len(shapes)} elapsed={time.time()-t0:.1f}s n={len(ts)}', flush=True)
    json.dump(out, open(f'{BASE}/tilings1200.json', 'w'), indent=1)
    print('wrote tilings1200.json', len(out), 'min/max', min(x['ntilings'] for x in out), max(x['ntilings'] for x in out), 'elapsed', time.time() - t0)
    print('baseline tags', stats)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'gen':
        generate_all()
    else:
        select_shapes()
