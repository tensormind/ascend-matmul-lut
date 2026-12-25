"""Shared tiling helpers for Stage-2 (1200 shapes x 48 tilings)."""
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE2 = _HERE
BASE1 = os.environ.get("STAGE1_DIR", os.path.dirname(_HERE))
PROBE_DIR = os.environ.get("MATMUL_PROBE_DIR", os.path.join(os.path.dirname(_HERE), "probe"))

FIELDS = ["usedCoreNum","M","N","Ka","Kb","singleCoreM","singleCoreN","singleCoreK",
 "baseM","baseN","baseK","depthA1","depthB1","stepM","stepN","isBias","transLength",
 "iterateOrder","shareMode","shareL1Size","shareL0CSize","shareUbSize",
 "batchM","batchN","singleBatchM","singleBatchN","stepKa","stepKb",
 "depthAL1CacheUB","depthBL1CacheUB","dbL0A","dbL0B","dbL0C",
 "ALayoutInfoB","ALayoutInfoS","ALayoutInfoN","ALayoutInfoG","ALayoutInfoD",
 "BLayoutInfoB","BLayoutInfoS","BLayoutInfoN","BLayoutInfoG","BLayoutInfoD",
 "CLayoutInfoB","CLayoutInfoS1","CLayoutInfoN","CLayoutInfoG","CLayoutInfoS2",
 "BatchNum","mxTypePara"]

L1_TOTAL = 512 * 1024
L1_HALF = 256 * 1024
L0A = 64 * 1024
L0B = 64 * 1024
L0C = 128 * 1024
MAX_CORES = 20


def align16(x):
    return ((x + 15) // 16) * 16


def build(shape, baseM, baseN, baseK, scM, scN, stepKa, stepKb,
          dbA, dbB, dbC, dbrA, dbrB, used=None):
    M, K, N = shape['M'], shape['K'], shape['N']
    gridM = math.ceil(M / scM)
    gridN = math.ceil(N / scN)
    total = gridM * gridN
    if used is None:
        used = min(MAX_CORES, total)
    used = max(1, min(int(used), MAX_CORES))
    d = {k: 0 for k in FIELDS}
    d.update(
        usedCoreNum=used, M=M, N=N, Ka=K, Kb=K,
        singleCoreM=scM, singleCoreN=scN, singleCoreK=K,
        baseM=baseM, baseN=baseN, baseK=baseK,
        depthA1=dbrA * stepKa, depthB1=dbrB * stepKb,
        stepM=1, stepN=1, stepKa=stepKa, stepKb=stepKb,
        dbL0A=dbA, dbL0B=dbB, dbL0C=dbC,
        iterateOrder=0, batchM=1, batchN=1, singleBatchM=1, singleBatchN=1,
    )
    return d


def validate(d):
    """Legality rules for the MDL probe kernel (see Stage-1 report)."""
    try:
        M, N, K = d['M'], d['N'], d['Ka']
        bm, bn, bk = d['baseM'], d['baseN'], d['baseK']
        scM, scN, scK = d['singleCoreM'], d['singleCoreN'], d['singleCoreK']
        if min(bm, bn, bk, scM, scN, scK) <= 0:
            return False
        if bm % 16 or bn % 16 or bk % 16:
            return False
        if K % bk != 0:
            return False
        if scM % bm != 0 or scN % bn != 0:
            return False
        if scK != K:
            return False
        if d['stepM'] != 1 or d['stepN'] != 1:
            return False
        if d['stepKa'] <= 0 or d['stepKb'] <= 0:
            return False
        kblk = K // bk
        if d['stepKa'] > kblk or d['stepKb'] > kblk:
            return False
        if kblk % d['stepKa'] != 0 or kblk % d['stepKb'] != 0:
            return False
        okA = kblk // d['stepKa']; okB = kblk // d['stepKb']
        if okA % okB != 0 and okB % okA != 0:
            return False
        for depth, step in ((d['depthA1'], d['stepKa']), (d['depthB1'], d['stepKb'])):
            if depth % step != 0:
                return False
            if depth // step not in (1, 2):
                return False
        if d['dbL0A'] not in (1, 2) or d['dbL0B'] not in (1, 2) or d['dbL0C'] not in (1, 2):
            return False
        if d['dbL0A'] != d['dbL0B']:
            return False
        f = 2 if d['dbL0A'] == 2 else 1
        if bm * bk * 2 * f > L0A:
            return False
        if bn * bk * 2 * f > L0B:
            return False
        if bm * bn * 4 * (2 if d['dbL0C'] == 2 else 1) > L0C:
            return False
        l1 = bm * bk * 2 * d['depthA1'] + bn * bk * 2 * d['depthB1']
        if l1 > L1_TOTAL:
            return False
        if d['usedCoreNum'] < 1 or d['usedCoreNum'] > MAX_CORES:
            return False
        total_tiles = math.ceil(M / scM) * math.ceil(N / scN)
        if total_tiles > 8192:
            return False
        return True
    except Exception:
        return False


def key(d):
    return tuple(d[k] for k in ['usedCoreNum','singleCoreM','singleCoreN','baseM','baseN',
                                'baseK','depthA1','depthB1','stepKa','stepKb',
                                'dbL0A','dbL0B','dbL0C'])


def _divisors(n):
    out = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            if i * i != n:
                out.append(n // i)
        i += 1
    return sorted(out)


def valid_step_pairs(shape, bm, bn, bk, dbA, dbC, dbrA, dbrB):
    """All (stepKa, stepKb) that divide kblk, are comparable (outer loops divide),
    and fit L1/L0 budgets."""
    K = shape['K']
    if K % bk or bm % 16 or bn % 16 or bk % 16:
        return []
    f = 2 if dbA == 2 else 1
    if bm * bk * 2 * f > L0A or bn * bk * 2 * f > L0B:
        return []
    if bm * bn * 4 * (2 if dbC == 2 else 1) > L0C:
        return []
    kblk = K // bk
    divs = [x for x in _divisors(kblk) if x <= max(1, 512)]  # step > 512 unrealistic
    out = []
    for a in divs:
        for b in divs:
            if a % b != 0 and b % a != 0:
                continue
            dA = dbrA * a; dB = dbrB * b
            l1 = bm * bk * 2 * dA + bn * bk * 2 * dB
            if l1 > L1_TOTAL:
                continue
            out.append((a, b))
    return out


def best_step_pair(shape, bm, bn, bk, dbA=2, dbC=1, dbrA=2, dbrB=2):
    """Pick valid pair maximizing log-product (tie: balance, smaller L1)."""
    pairs = valid_step_pairs(shape, bm, bn, bk, dbA, dbC, dbrA, dbrB)
    if not pairs:
        return None
    def score(ab):
        a, b = ab
        l1 = bm * bk * 2 * dbrA * a + bn * bk * 2 * dbrB * b
        return (math.log2(a) + math.log2(b), -abs(math.log2(a) - math.log2(b)), -l1)
    return max(pairs, key=score)


def make_prod_baseline(shape, t):
    """Map a production tiling record to a legal probe tiling.
    V3: use raw TCubeTiling when fully legal; otherwise production-derived proxy.
    V2/V2BB/V2AOE: preserve baseM/N/K, singleCoreM/N (floored to base multiple),
    used_core_num, dbL0C; choose maximal legal K-step/double-buffer proxy.
    Returns (dict, tag) or (None, reason)."""
    M, K, N = shape['M'], shape['K'], shape['N']
    if shape['K'] % 16 or shape['N'] % 16:
        return None, 'align'
    if t['op_path'] == 'V3':
        raw = t.get('raw') or {}
        if raw and raw.get('singleCoreK') == K:
            d = {k: int(raw.get(k, 0)) for k in FIELDS}
            d.update(M=M, N=N, Ka=K, Kb=K, batchM=1, batchN=1,
                     singleBatchM=1, singleBatchN=1)
            d['usedCoreNum'] = min(MAX_CORES, d['usedCoreNum'] or MAX_CORES)
            if validate(d):
                return d, 'prod_exact'
    bm, bn, bk = t.get('baseM'), t.get('baseN'), t.get('baseK')
    if None in (bm, bn, bk):
        return None, 'none'
    if bm % 16 or bn % 16 or bk % 16:
        return None, 'align16'
    if K % bk:
        return None, 'Kmod'
    scM, scN = t.get('singleCoreM'), t.get('singleCoreN')
    if not scM or not scN:
        return None, 'nosc'
    if scM % bm:
        scM = max(bm, (scM // bm) * bm)
    if scN % bn:
        scN = max(bn, (scN // bn) * bn)
    used = t.get('used_core_num') or min(MAX_CORES, math.ceil(M / scM) * math.ceil(N / scN))
    used = max(1, min(int(used), MAX_CORES))
    dbCs = []
    if t.get('dbL0C') in (1, 2):
        dbCs.append(int(t['dbL0C']))
    if 1 not in dbCs:
        dbCs.append(1)
    # If production sc yields too many tiles, grow single-core tile until <=8192.
    for _ in range(8):
        if math.ceil(M / scM) * math.ceil(N / scN) <= 8192:
            break
        if scM <= M:
            scM = min(align16(M), scM * 2)
        if scN <= N:
            scN = min(align16(N), scN * 2)
    for dbC in dbCs:
        for dbA in (2, 1):
            pair = best_step_pair(shape, bm, bn, bk, dbA=dbA, dbC=dbC, dbrA=2, dbrB=2)
            if pair is None:
                continue
            d = build(shape, bm, bn, bk, scM, scN, pair[0], pair[1],
                      dbA, dbA, dbC, 2, 2, used)
            if validate(d):
                tag = 'prod_exact' if t.get('op_path') == 'V3' and False else 'prod_proxy'
                return d, tag
    return None, 'proxyfail'
