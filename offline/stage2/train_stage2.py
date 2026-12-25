"""Train LightGBM LambdaRank and speedup-regression models on Stage-2 data."""
import json, math, os, time, collections
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE = os.path.dirname(os.path.abspath(__file__))
PEAK_FLOPS = 273.7e12
PEAK_BW = 1.27e12

shapes = json.load(open(f'{BASE}/shapes1200.json'))
timing = json.load(open(f'{BASE}/timing1200.json'))
shape_map = {s['idx']: s for s in shapes}
assert len(timing) == 1200


def log2p(x, eps=1e-9):
    return math.log2(max(float(x), eps))


def align16(x):
    return ((int(x) + 15) // 16) * 16


def tiling_feats(d, M, K, N):
    bm, bn, bk = int(d['baseM']), int(d['baseN']), int(d['baseK'])
    scM, scN = int(d['singleCoreM']), int(d['singleCoreN'])
    used = int(d['usedCoreNum'])
    ska, skb = int(d['stepKa']), int(d['stepKb'])
    dbA = int(d['dbL0A']); dbB = int(d['dbL0B']); dbC = int(d['dbL0C'])
    depthA1, depthB1 = int(d['depthA1']), int(d['depthB1'])
    dbrA = depthA1 / max(1, ska); dbrB = depthB1 / max(1, skb)
    gridM = math.ceil(M / scM); gridN = math.ceil(N / scN)
    tiles = gridM * gridN
    waves = math.ceil(tiles / max(1, used))
    tail_util = (M * N) / max(1.0, tiles * scM * scN)
    occ = tiles / max(1.0, waves * used)
    kblk = K // bk
    outerKa = kblk / max(1, ska); outerKb = kblk / max(1, skb)
    f = 2.0 if dbA == 2 else 1.0
    l1 = bm * bk * 2 * depthA1 + bn * bk * 2 * depthB1
    l0a = bm * bk * 2 * f; l0b = bn * bk * 2 * f
    l0c = bm * bn * 4 * (2 if dbC == 2 else 1)
    flops = 2.0 * M * K * N
    base_area = bm * bn; base_vol = bm * bn * bk
    base_ai = base_vol / max(1.0, bm * bk + bn * bk + bm * bn)
    panel_bytes = tiles * 2.0 * (scM * K + K * scN + scM * scN)
    base_bytes = tiles * (scM / bm) * (scN / bn) * 2.0 * (bm * K + K * bn + bm * bn)
    intensity_panel = flops / max(1.0, panel_bytes)
    intensity_base = flops / max(1.0, base_bytes)
    roof_panel = (flops / PEAK_FLOPS) / max(1e-18, panel_bytes / PEAK_BW)
    roof_base = (flops / PEAK_FLOPS) / max(1e-18, base_bytes / PEAK_BW)
    return {
        'baseM': bm, 'baseN': bn, 'baseK': bk,
        'log2_baseM': log2p(bm), 'log2_baseN': log2p(bn), 'log2_baseK': log2p(bk),
        'log2_baseArea': log2p(base_area), 'log2_baseVolume': log2p(base_vol),
        'log2_baseAI': log2p(base_ai),
        'singleCoreM': scM, 'singleCoreN': scN,
        'log2_scM': log2p(scM), 'log2_scN': log2p(scN),
        'scM_over_baseM': scM / bm, 'scN_over_baseN': scN / bn,
        'scM_over_M': scM / M, 'scN_over_N': scN / N,
        'usedCoreNum': used, 'used_frac': used / 20.0,
        'gridM': gridM, 'gridN': gridN, 'tiles': tiles, 'log2_tiles': log2p(tiles),
        'waves': waves, 'log2_waves': log2p(waves),
        'tail_util': tail_util, 'occupancy': occ,
        'kblk': kblk, 'log2_kblk': log2p(kblk),
        'stepKa': ska, 'stepKb': skb,
        'log2_stepKa': log2p(ska), 'log2_stepKb': log2p(skb),
        'log2_stepSum': log2p(ska + skb),
        'depthA1': depthA1, 'depthB1': depthB1,
        'log2_depthA1': log2p(depthA1), 'log2_depthB1': log2p(depthB1),
        'dbrA': dbrA, 'dbrB': dbrB,
        'dbL0A': dbA, 'dbL0B': dbB, 'dbL0C': dbC,
        'outerKa': outerKa, 'outerKb': outerKb,
        'outer_min': min(outerKa, outerKb), 'outer_ratio': max(outerKa, outerKb) / max(1e-9, min(outerKa, outerKb)),
        'L1_bytes': l1, 'log2_L1': log2p(l1), 'L1_util': l1 / (512 * 1024),
        'L0A_bytes': l0a, 'L0A_util': l0a / (64 * 1024),
        'L0B_bytes': l0b, 'L0B_util': l0b / (64 * 1024),
        'L0C_bytes': l0c, 'L0C_util': l0c / (128 * 1024),
        'reuse_A': scN / bn, 'reuse_B': scM / bm,
        'subblocks': (scM // bm) * (scN // bn),
        'log2_panel_bytes': log2p(panel_bytes),
        'log2_intensity_panel': log2p(intensity_panel),
        'log2_intensity_base': log2p(intensity_base),
        'roof_panel': roof_panel, 'roof_base': roof_base,
        'log2_flops_per_core': log2p(flops / used),
        'tiles_per_core': tiles / used,
    }


def build_features():
    rows = []
    shape_feature_keys = ['M', 'K', 'N', 'log2_M', 'log2_K', 'log2_N', 'log2_MK', 'log2_KN',
                          'log2_MN', 'log2_flops', 'log2_mem', 'log2_AI', 'M_mod16',
                          'N_mod16', 'M_pad_ratio', 'N_pad_ratio', 'log2_M_over_N',
                          'log2_K_over_N', 'log2_K_over_M']
    base_keys = ['baseM', 'baseN', 'baseK', 'log2_baseM', 'log2_baseN', 'log2_baseK',
                 'log2_baseArea', 'log2_baseVolume', 'log2_baseAI', 'singleCoreM', 'singleCoreN',
                 'usedCoreNum', 'log2_tiles', 'waves', 'tail_util', 'log2_stepKa', 'log2_stepKb',
                 'depthA1', 'depthB1', 'dbL0A', 'dbL0C', 'L1_util', 'L0A_util', 'L0C_util',
                 'log2_intensity_panel', 'roof_panel']
    for sr in timing:
        si = sr['idx']
        sh = shape_map[si]
        M, K, N = sr['M'], sr['K'], sr['N']
        flops = 2.0 * M * K * N
        mem = 2.0 * (M * K + K * N + M * N)
        sf = {
            'M': M, 'K': K, 'N': N,
            'log2_M': log2p(M), 'log2_K': log2p(K), 'log2_N': log2p(N),
            'log2_MK': log2p(M * K), 'log2_KN': log2p(K * N), 'log2_MN': log2p(M * N),
            'log2_flops': log2p(flops), 'log2_mem': log2p(mem),
            'log2_AI': log2p(flops / mem),
            'M_mod16': M % 16, 'N_mod16': N % 16,
            'M_pad_ratio': align16(M) / M, 'N_pad_ratio': align16(N) / N,
            'log2_M_over_N': log2p((M + 1) / (N + 1)),
            'log2_K_over_N': log2p(K / N), 'log2_K_over_M': log2p(K / M),
        }
        bd = sh['baseline_tiling']
        bf = tiling_feats(bd, M, K, N)
        base_feats = {f'base_{k}': bf[k] for k in base_keys}
        for ti, t in enumerate(sr['tilings']):
            cf = tiling_feats(t, M, K, N)
            row = {'idx': si, 'ti': ti, 'shape_id': sr['shape_id'],
                   'split': sr['split'], 'category': sr['category'],
                   'scenario': sr['scenario'], 'prod_op_path': sr['prod_op_path'],
                   'baseline_us': sr['baseline_us'], 'time_us': t['median_us'],
                   'oracle_us': sr['oracle_us'], 'trial_cv': (max(t['trial_us']) - min(t['trial_us'])) / t['median_us'],
                   'val_rel': t['val_rel'], 'val_maxdiff': t['val_maxdiff']}
            row.update(sf)
            row.update(cf)
            row.update(base_feats)
            # relative-to-baseline features
            row['delta_bM'] = cf['log2_baseM'] - bf['log2_baseM']
            row['delta_bN'] = cf['log2_baseN'] - bf['log2_baseN']
            row['delta_bK'] = cf['log2_baseK'] - bf['log2_baseK']
            row['delta_area'] = cf['log2_baseArea'] - bf['log2_baseArea']
            row['ratio_used'] = cf['usedCoreNum'] / bf['usedCoreNum']
            row['ratio_scM'] = cf['singleCoreM'] / bf['singleCoreM']
            row['ratio_scN'] = cf['singleCoreN'] / bf['singleCoreN']
            row['delta_stepKa'] = cf['log2_stepKa'] - bf['log2_stepKa']
            row['delta_stepKb'] = cf['log2_stepKb'] - bf['log2_stepKb']
            row['delta_L1_util'] = cf['L1_util'] - bf['L1_util']
            row['delta_tiles'] = cf['log2_tiles'] - bf['log2_tiles']
            row['delta_roof'] = log2p(cf['roof_panel']) - log2p(bf['roof_panel'])
            row['speedup'] = sr['baseline_us'] / t['median_us']
            row['log2_speedup'] = math.log2(row['speedup'])
            sp = row['speedup']
            if sp < 1.0: rel = 0
            elif sp < 1.05: rel = 1
            elif sp < 1.15: rel = 2
            elif sp < 1.30: rel = 3
            elif sp < 1.60: rel = 4
            elif sp < 2.0: rel = 5
            elif sp < 3.0: rel = 6
            elif sp < 5.0: rel = 7
            else: rel = 8
            row['relevance'] = rel
            rows.append(row)
    df = pd.DataFrame(rows)
    # categorical codes (consistent across splits)
    for col in ['scenario', 'category', 'prod_op_path']:
        cats = sorted(df[col].astype(str).unique())
        cmap = {v: i for i, v in enumerate(cats)}
        df[col + '_code'] = df[col].astype(str).map(cmap).astype('int32')
    return df


def evaluate_predictions(df, pred_col, split_name, guard_margin=None):
    """df is one split with predictions; pick top-1 per shape (max prediction).

    If guard_margin is not None, fall back to baseline (ti=0) unless the best
    candidate's score exceeds baseline's score by strictly more than guard_margin.
    """
    picked = []
    for si, g in df.groupby('idx', sort=True):
        base_row = g[g['ti'] == 0].iloc[0]
        best_row = g.loc[g[pred_col].idxmax()]
        if guard_margin is not None and best_row['ti'] != 0:
            if best_row[pred_col] - base_row[pred_col] <= guard_margin:
                best_row = base_row
        base = g['baseline_us'].iloc[0]
        oracle = g['oracle_us'].iloc[0]
        chosen = best_row['time_us']
        sp = base / chosen
        oracle_sp = base / oracle
        picked.append({
            'idx': int(si), 'category': g['category'].iloc[0],
            'scenario': g['scenario'].iloc[0], 'M': int(g['M'].iloc[0]),
            'K': int(g['K'].iloc[0]), 'N': int(g['N'].iloc[0]),
            'chosen_ti': int(best_row['ti']), 'chosen_us': float(chosen),
            'baseline_us': float(base), 'oracle_us': float(oracle),
            'speedup': float(sp), 'oracle_speedup': float(oracle_sp),
            'regret': float(sp - 1.0),
            'beat_baseline': bool(chosen < base),
            'neg_opt': bool(chosen > base),
            'neg_opt_2pct': bool(chosen > base * 1.02),
            'exact_oracle': bool(chosen <= oracle * (1 + 1e-6)),
            'oracle_capture': float(sp / oracle_sp),
        })
    p = pd.DataFrame(picked)
    metrics = {
        'split': split_name,
        'n_shapes': int(len(p)),
        'top1_mean_speedup': float(p['speedup'].mean()),
        'top1_geomean_speedup': float(np.exp(np.log(p['speedup']).mean())),
        'top1_median_speedup': float(p['speedup'].median()),
        'top1_p10_speedup': float(p['speedup'].quantile(0.10)),
        'top1_p25_speedup': float(p['speedup'].quantile(0.25)),
        'top1_p75_speedup': float(p['speedup'].quantile(0.75)),
        'top1_p90_speedup': float(p['speedup'].quantile(0.90)),
        'top1_min_speedup': float(p['speedup'].min()),
        'top1_max_speedup': float(p['speedup'].max()),
        'neg_opt_rate': float(p['neg_opt'].mean()),
        'neg_opt_rate_2pct': float(p['neg_opt_2pct'].mean()),
        'beat_baseline_rate': float((p['speedup'] > 1.01).mean()),
        'exact_oracle_rate': float(p['exact_oracle'].mean()),
        'oracle_mean_speedup': float(p['oracle_speedup'].mean()),
        'oracle_median_speedup': float(p['oracle_speedup'].median()),
        'oracle_geomean_speedup': float(np.exp(np.log(p['oracle_speedup']).mean())),
        'mean_oracle_capture': float(p['oracle_capture'].mean()),
        'median_oracle_capture': float(p['oracle_capture'].median()),
        'mean_regret': float(p['regret'].mean()),
        'num_neg_opt': int(p['neg_opt'].sum()),
        'num_shapes': int(len(p)),
    }
    by_cat = {}
    for cat, g in p.groupby('category'):
        by_cat[cat] = {
            'n_shapes': int(len(g)),
            'top1_mean_speedup': float(g['speedup'].mean()),
            'top1_geomean_speedup': float(np.exp(np.log(g['speedup']).mean())),
            'top1_median_speedup': float(g['speedup'].median()),
            'neg_opt_rate': float(g['neg_opt'].mean()),
            'neg_opt_rate_2pct': float(g['neg_opt_2pct'].mean()),
            'oracle_mean_speedup': float(g['oracle_speedup'].mean()),
            'beat_baseline_rate': float((g['speedup'] > 1.01).mean()),
            'mean_oracle_capture': float(g['oracle_capture'].mean()),
        }
    metrics['by_category'] = by_cat
    return p, metrics


def main():
    t0 = time.time()
    df = build_features()
    print('dataframe', df.shape, 'elapsed', round(time.time() - t0, 1), flush=True)
    # Feature columns: drop targets / identifiers / metadata / label columns
    drop_cols = {'idx', 'ti', 'shape_id', 'split', 'category', 'scenario', 'prod_op_path',
                 'baseline_us', 'time_us', 'oracle_us', 'trial_cv', 'val_rel', 'val_maxdiff',
                 'speedup', 'log2_speedup', 'relevance',
                 'category_code', 'scenario_code', 'prod_op_path_code'}
    # Use categorical codes explicitly (also keep raw categorical excluded above)
    cat_cols = ['scenario_code', 'category_code', 'prod_op_path_code']
    feature_cols = [c for c in df.columns if c not in drop_cols and c not in cat_cols] + cat_cols
    print('n_features', len(feature_cols), 'cats', cat_cols, flush=True)

    split_dfs = {sp: df[df['split'] == sp].sort_values(['idx', 'ti']).reset_index(drop=True)
                 for sp in ['train', 'val', 'test']}
    for sp, d in split_dfs.items():
        assert len(d) % 48 == 0, (sp, len(d))
        print(sp, len(d), 'rows', len(d) // 48, 'shapes', flush=True)
    train, val, test = split_dfs['train'], split_dfs['val'], split_dfs['test']
    group_tr = (train.groupby('idx').size()).to_numpy()
    group_va = (val.groupby('idx').size()).to_numpy()

    dtr = lgb.Dataset(train[feature_cols], label=train['relevance'], group=group_tr,
                      categorical_feature=cat_cols, free_raw_data=False)
    dva = lgb.Dataset(val[feature_cols], label=val['relevance'], group=group_va,
                      reference=dtr, categorical_feature=cat_cols, free_raw_data=False)
    params_rank = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 3],
        'lambdarank_truncation_level': 48,
        'learning_rate': 0.03,
        'num_leaves': 63,
        'min_data_in_leaf': 40,
        'feature_fraction': 0.85,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l2': 1.0,
        'num_threads': 8,
        'verbosity': -1,
        'seed': 42,
    }
    print('training lambdarank...', flush=True)
    rank_model = lgb.train(
        params_rank, dtr, num_boost_round=3000,
        valid_sets=[dtr, dva], valid_names=['train', 'val'],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)],
    )
    rank_best = int(rank_model.best_iteration or rank_model.current_iteration())
    print('rank best_iter', rank_best, flush=True)

    # Regression on log2 speedup
    dtr_r = lgb.Dataset(train[feature_cols], label=train['log2_speedup'], group=group_tr,
                        categorical_feature=cat_cols, free_raw_data=False)
    dva_r = lgb.Dataset(val[feature_cols], label=val['log2_speedup'], group=group_va,
                        reference=dtr_r, categorical_feature=cat_cols, free_raw_data=False)
    params_reg = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.03,
        'num_leaves': 63,
        'min_data_in_leaf': 40,
        'feature_fraction': 0.85,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l2': 1.0,
        'num_threads': 8,
        'verbosity': -1,
        'seed': 42,
    }
    print('training regression...', flush=True)
    reg_model = lgb.train(
        params_reg, dtr_r, num_boost_round=3000,
        valid_sets=[dtr_r, dva_r], valid_names=['train', 'val'],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)],
    )
    reg_best = int(reg_model.best_iteration or reg_model.current_iteration())
    print('reg best_iter', reg_best, flush=True)

    results = {
        'n_shapes_total': 1200, 'n_configs_total': int(len(df)),
        'split_sizes': {sp: int(len(d) // 48) for sp, d in split_dfs.items()},
        'n_features': len(feature_cols), 'feature_cols': feature_cols,
        'categorical_cols': cat_cols,
        'relevance_bins': '0:<1.0x, 1:[1.0,1.05), 2:[1.05,1.15), 3:[1.15,1.3), 4:[1.3,1.6), 5:[1.6,2.0), 6:[2.0,3.0), 7:[3.0,5.0), 8:>=5.0',
        'lambdarank_params': params_rank, 'lambdarank_best_iter': rank_best,
        'regression_params': params_reg, 'regression_best_iter': reg_best,
    }

    # Feature importance
    for name, m in [('lambdarank', rank_model), ('regression', reg_model)]:
        imp_gain = m.feature_importance(importance_type='gain')
        imp_split = m.feature_importance(importance_type='split')
        order = np.argsort(imp_gain)[::-1]
        imp_list = [{'feature': feature_cols[i], 'gain': float(imp_gain[i]),
                     'split': int(imp_split[i])} for i in order]
        results[f'{name}_importance'] = imp_list[:40]
        pd.DataFrame(imp_list).to_csv(f'{BASE}/feature_importance_{name}.csv', index=False)

    # Predictions and evaluation
    preds = {}
    for name, m in [('lambdarank', rank_model), ('regression', reg_model)]:
        for sp, d in split_dfs.items():
            preds[(name, sp)] = m.predict(d[feature_cols], num_iteration=m.best_iteration)
        rowpred = {}
        for sp in ['train', 'val', 'test']:
            dd = split_dfs[sp].copy()
            dd[f'pred_{name}'] = preds[(name, sp)]
            rowpred[sp] = dd
        # rank model chooses max score; regression chooses max predicted log speedup
        for sp in ['val', 'test']:
            p, metrics = evaluate_predictions(rowpred[sp], f'pred_{name}', sp)
            results[f'{name}_{sp}_metrics'] = metrics
            if sp == 'test':
                p.to_csv(f'{BASE}/test_predictions_{name}.csv', index=False)
                rowpred[sp][['idx', 'ti', f'pred_{name}', 'speedup', 'log2_speedup', 'time_us', 'baseline_us']].to_csv(
                    f'{BASE}/test_config_preds_{name}.csv', index=False)
        # regression diagnostics
        if name == 'regression':
            for sp in ['train', 'val', 'test']:
                d = split_dfs[sp]
                predv = preds[(name, sp)]
                y = d['log2_speedup'].to_numpy()
                err = predv - y
                results[f'{name}_{sp}_regression'] = {
                    'rmse_log2_speedup': float(np.sqrt(np.mean(err ** 2))),
                    'mae_log2_speedup': float(np.mean(np.abs(err))),
                    'r2_log2_speedup': float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
                    'corr': float(np.corrcoef(predv, y)[0, 1]),
                }
        # Baseline-guarded policy: fall back to baseline unless best candidate's
        # score exceeds baseline's own score by a validation-calibrated margin.
        pred_col = f'pred_{name}'
        val_df = rowpred['val']; test_df = rowpred['test']
        neg_margins = []
        for si, g in val_df.groupby('idx'):
            b = g[g['ti'] == 0].iloc[0]
            best = g.loc[g[pred_col].idxmax()]
            if best['ti'] != 0 and best['time_us'] > b['baseline_us']:
                neg_margins.append(float(best[pred_col] - b[pred_col]))
        guard_margin_raw = max(neg_margins) if neg_margins else 0.0
        # 1.5x safety factor: validation has only 120 shapes and timing CV has ~2% tail,
        # so a small extra margin reduces tail risk without materially changing Top-1.
        guard_margin = guard_margin_raw * 1.5
        gv, gm_val = evaluate_predictions(val_df, pred_col, 'val', guard_margin=guard_margin)
        gt, gm_test = evaluate_predictions(test_df, pred_col, 'test', guard_margin=guard_margin)
        # count fallbacks directly on test
        n_fb = 0
        for si, g in test_df.groupby('idx'):
            b = g[g['ti'] == 0].iloc[0]
            best = g.loc[g[pred_col].idxmax()]
            if best['ti'] == 0 or best[pred_col] - b[pred_col] <= guard_margin:
                n_fb += 1
        results[f'{name}_guarded'] = {
            'rule': 'choose baseline unless best_score - baseline_score > margin; margin = 1.5 * max margin among negative val selections',
            'guard_margin': guard_margin,
            'val_metrics': gm_val,
            'test_metrics': gm_test,
            'test_fallback_to_baseline_count': n_fb,
            'test_fallback_to_baseline_rate': n_fb / 240.0,
        }
        gt.to_csv(f'{BASE}/test_predictions_{name}_guarded.csv', index=False)
        print(f"{name} guarded margin={guard_margin:.4f} test={gm_test['top1_mean_speedup']:.4f} "
              f"neg={gm_test['neg_opt_rate']:.4f} fallbacks={n_fb}", flush=True)
        print(f'{name} test metrics', results[f'{name}_test_metrics'], flush=True)

    # Baseline/oracle dataset stats (all 1200 and test)
    test_shape = timing and [s for s in timing if s['split'] == 'test']
    results['test_dataset_stats'] = {
        'n_shapes': len(test_shape),
        'baseline_is_oracle_count': int(sum(1 for s in test_shape if s['best_ti'] == 0)),
        'oracle_mean_speedup': float(np.mean([s['oracle_speedup'] for s in test_shape])),
        'oracle_median_speedup': float(np.median([s['oracle_speedup'] for s in test_shape])),
        'oracle_geomean_speedup': float(np.exp(np.mean(np.log([s['oracle_speedup'] for s in test_shape])))),
        'oracle_max_speedup': float(max(s['oracle_speedup'] for s in test_shape)),
        'oracle_gt1_10_count': int(sum(1 for s in test_shape if s['oracle_speedup'] > 1.10)),
    }
    # Random candidate and always-baseline context on test
    test_rows = split_dfs['test']
    per_shape_random = []
    per_shape_rand_neg = []
    rng = np.random.default_rng(0)
    for si, g in test_rows.groupby('idx'):
        sps = (g['baseline_us'].iloc[0] / g['time_us']).to_numpy()
        per_shape_random.append(float(np.mean(sps)))
        per_shape_rand_neg.append(float(np.mean(sps < 1.0)))
    results['test_random_candidate_context'] = {
        'mean_speedup_uniform_random': float(np.mean(per_shape_random)),
        'geomean_speedup_uniform_random': float(np.exp(np.mean(np.log(per_shape_random)))),
        'neg_opt_rate_uniform_random': float(np.mean(per_shape_rand_neg)),
    }
    # Dataset timing quality summary
    cvs = df['trial_cv'].to_numpy()
    results['timing_quality'] = {
        'trial_cv_median_pct': float(np.median(cvs) * 100),
        'trial_cv_mean_pct': float(np.mean(cvs) * 100),
        'trial_cv_p90_pct': float(np.percentile(cvs, 90) * 100),
        'trial_cv_max_pct': float(np.max(cvs) * 100),
        'max_val_rel': float(df['val_rel'].max()),
        'max_val_maxdiff': float(df['val_maxdiff'].max()),
        'exact_zero_rel_configs': int((df['val_rel'] == 0).sum()),
    }
    # Combined overview counts
    results['relevance_counts'] = {str(int(k)): int(v) for k, v in df['relevance'].value_counts().sort_index().items()}
    results['elapsed_train_s'] = float(time.time() - t0)

    json.dump(results, open(f'{BASE}/stage2_results.json', 'w'), indent=1)
    rank_model.save_model(f'{BASE}/model_lambdarank.txt')
    reg_model.save_model(f'{BASE}/model_regression.txt')
    print('wrote stage2_results.json and models', flush=True)

    # concise printout
    for name in ['lambdarank', 'regression']:
        m = results[f'{name}_test_metrics']
        print(f"\n== {name} TEST ==")
        for k in ['top1_mean_speedup', 'top1_geomean_speedup', 'top1_median_speedup',
                  'neg_opt_rate', 'neg_opt_rate_2pct', 'beat_baseline_rate',
                  'exact_oracle_rate', 'mean_oracle_capture', 'oracle_mean_speedup']:
            print(f'{k}: {m[k]:.4f}')
        for cat, cm in m['by_category'].items():
            print(cat, cm)


if __name__ == '__main__':
    main()
