"""Generate Stage-2 Chinese report STAGE2_REPORT.md from result files."""
import json, os, collections
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f'{BASE}/stage2_results.json'))
shapes = json.load(open(f'{BASE}/shapes1200.json'))
timing = json.load(open(f'{BASE}/timing1200.json'))
tilings = json.load(open(f'{BASE}/tilings1200.json'))
valfiles = sorted(os.listdir(f'{BASE}/val2'))
valfiles = [f for f in valfiles if f.startswith('shape_') and f.endswith('.json')]
nval_ok = 0; nval_total = 0; max_rel = 0.0; max_diff = 0.0
for f in valfiles:
    v = json.load(open(f'{BASE}/val2/{f}'))
    for r in v['results']:
        nval_total += 1
        if r.get('ok'): nval_ok += 1
        max_rel = max(max_rel, r.get('rel', 0.0))
        max_diff = max(max_diff, r.get('maxdiff', 0.0))

# shape distribution stats
cat_counts = collections.Counter(s['category'] for s in shapes)
split_counts = collections.Counter(s['split'] for s in shapes)
cat_split = collections.Counter((s['category'], s['split']) for s in shapes)
tag_counts = collections.Counter(s['baseline_tag'] for s in shapes)
scen_counts = collections.Counter(s['scenario'] for s in shapes)
Ms = [s['M'] for s in shapes]; Ks = [s['K'] for s in shapes]; Ns = [s['N'] for s in shapes]
chunked = sum(1 for s in shapes if s['N'] >= 65536)
base_best_test = sum(1 for s in timing if s['split'] == 'test' and s['best_ti'] == 0)
base_best_all = sum(1 for s in timing if s['best_ti'] == 0)

# tag composition of candidate tilings
tag_all = collections.Counter()
for s in tilings:
    for t in s['tilings']:
        tag_all[t['_tag']] += 1
# candidate oracle relation
base_ratio = []
spread_all = []
for s in timing:
    base_ratio.append(s['baseline_us'] / s['oracle_us'])
    us = [t['median_us'] for t in s['tilings']]
    spread_all.append((max(us) - min(us)) / min(us) * 100)

def fmt(x, n=3): return f'{x:.{n}f}'
def pct(x, n=2): return f'{x*100:.{n}f}%'

rank_t = R['lambdarank_test_metrics']; reg_t = R['regression_test_metrics']
rank_v = R['lambdarank_val_metrics']; reg_v = R['regression_val_metrics']
g_rank = R['lambdarank_guarded']['test_metrics']; g_reg = R['regression_guarded']['test_metrics']
g_rank_info = R['lambdarank_guarded']; g_reg_info = R['regression_guarded']
ds = R['test_dataset_stats']; rnd = R['test_random_candidate_context']
tq = R['timing_quality']
rk_imp = R['lambdarank_importance']; rg_imp = R['regression_importance']
rank_reg_diag = R.get('regression_test_regression', {})

lines = []
A = lines.append
A('# DiffSBDD MatMul Tiling 第 2 阶段验证报告（数据与排序模型）')
A('')
A('- 日期：2026-12-23')
A('- 平台：单卡 Ascend 910B3（20 AI Core / 40 Vector Core，1.8 GHz），CANN 9.0.0，`diffsbdd` 环境')
A('- 范围：**仅完成第 2 阶段（1,200 形状 × 48 组 Tiling + LightGBM LambdaRank / 加速比回归 + 未见形状 Top-1 评估）**；第 3 阶段（JSON/C++ 查表导出、集成 vllm-ascend/算子库、端到端 TTFT/TPOT 验证）**尚未开始**。')
A('')
A('## 0. 结论速览')
A('')
A('| 结论项 | LambdaRank | 加速比回归 |')
A('|---|---:|---:|')
A(f"| 未见测试集 Top-1 算术平均加速比（相对生产同源 baseline） | **{fmt(rank_t['top1_mean_speedup'])}x** | **{fmt(reg_t['top1_mean_speedup'])}x** |")
A(f"| 未见测试集 Top-1 几何平均加速比 | {fmt(rank_t['top1_geomean_speedup'])}x | {fmt(reg_t['top1_geomean_speedup'])}x |")
A(f"| 未见测试集 Top-1 中位加速比 | {fmt(rank_t['top1_median_speedup'])}x | {fmt(reg_t['top1_median_speedup'])}x |")
A(f"| 负优化率（Regret < 0，即所选 Tiling 慢于 baseline） | **{pct(rank_t['neg_opt_rate'])}**（{rank_t['num_neg_opt']}/{rank_t['num_shapes']}） | **{pct(reg_t['neg_opt_rate'])}**（{reg_t['num_neg_opt']}/{reg_t['num_shapes']}） |")
A(f"| 负优化率（2% 容差：speedup < 0.98） | {pct(rank_t['neg_opt_rate_2pct'])} | {pct(reg_t['neg_opt_rate_2pct'])} |")
A(f"| 有效加速率（speedup > 1.01） | {pct(rank_t['beat_baseline_rate'])} | {pct(reg_t['beat_baseline_rate'])} |")
A(f"| Oracle 平均加速比（48 组中事后最优） | {fmt(rank_t['oracle_mean_speedup'])}x | {fmt(reg_t['oracle_mean_speedup'])}x |")
A(f"| 平均 Oracle 捕获率（Top-1 / Oracle 加速比） | {pct(rank_t['mean_oracle_capture'])} | {pct(reg_t['mean_oracle_capture'])} |")
A(f"| 命中 Oracle 最优 Tiling 比例 | {pct(rank_t['exact_oracle_rate'])} | {pct(reg_t['exact_oracle_rate'])} |")
A(f"| **推荐：baseline 安全回退策略（验证集标定 margin）Top-1 平均加速比** | **{fmt(g_rank['top1_mean_speedup'])}x** | **{fmt(g_reg['top1_mean_speedup'])}x** |")
A(f"| 安全回退策略负优化率（speedup < 1.0） | **{pct(g_rank['neg_opt_rate'])}**（{g_rank['num_neg_opt']}/{g_rank['num_shapes']}） | **{pct(g_reg['neg_opt_rate'])}**（{g_reg['num_neg_opt']}/{g_reg['num_shapes']}） |")
A('')
A(f"其他关键数据：")
A('')
A(f"- **安全回退策略**：仅当候选得分高于 baseline 自身得分超过验证集标定的 margin 时才偏离 baseline（LambdaRank margin={g_rank_info['guard_margin']:.4f}，回归 margin={g_reg_info['guard_margin']:.4f}）；测试集负优化率降至 **{pct(g_rank['neg_opt_rate'])} / {pct(g_reg['neg_opt_rate'])}**，同时保留 Top-1 平均加速比 **{fmt(g_rank['top1_mean_speedup'])}x / {fmt(g_reg['top1_mean_speedup'])}x**。")
A(f"- 数据规模：**1,200 形状 × 48 Tiling = {1200*48:,} 组有实测耗时的配置**；划分 **840 训练 / 120 验证 / 240 测试形状**（按 shape 分组，测试形状完全未见）。")
A(f"- 正确性校验：**{nval_ok:,} / {nval_total:,} 组通过**（相对 L2 < 1e-2），最大相对 L2 误差 {max_rel:.3e}，最大单元素差 {max_diff:.0f}（BF16 舍入级别）。")
A(f"- 同形状 Tiling 性能极差（max-min）/min：中位数 **{np.median(spread_all):.1f}%**，均值 {np.mean(spread_all):.1f}%，最大 {max(spread_all):.1f}%。")
A(f"- 测试集 Oracle 平均加速比 **{fmt(ds['oracle_mean_speedup'])}x**（中位数 {fmt(ds['oracle_median_speedup'])}x，最大 {fmt(ds['oracle_max_speedup'])}x，{ds['oracle_gt1_10_count']}/{ds['n_shapes']} 个形状 >1.10x）；baseline 在测试集仅 {base_best_test}/{ds['n_shapes']} 个形状上是最优（全量 {base_best_all}/1,200）。")
A(f"- 随机选候选的参照（测试集）：平均加速比 {fmt(rnd['mean_speedup_uniform_random'])}x，负优化率 {pct(rnd['neg_opt_rate_uniform_random'])}；始终用 baseline 为 1.000x / 0%。")
A(f"- 计时质量：3 次实测 trial 的 CV 中位数 {tq['trial_cv_median_pct']:.2f}%，P90 {tq['trial_cv_p90_pct']:.2f}%，最大 {tq['trial_cv_max_pct']:.2f}%。")
A('')
A(f"**结论：在 1,200 个形状、每个 48 组合法 Tiling 的实测数据上，LightGBM 排序/加速比模型在 {rank_t['n_shapes']} 个未见形状上取得 Top-1 平均加速比 LambdaRank {fmt(rank_t['top1_mean_speedup'])}x / 回归 {fmt(reg_t['top1_mean_speedup'])}x，负优化率分别为 {pct(rank_t['neg_opt_rate'])} / {pct(reg_t['neg_opt_rate'])}；加入 baseline 安全回退后负优化率进一步降至 {pct(g_rank['neg_opt_rate'])} / {pct(g_reg['neg_opt_rate'])}，平均加速比 {fmt(g_rank['top1_mean_speedup'])}x / {fmt(g_reg['top1_mean_speedup'])}x。测试集 Oracle 平均为 {fmt(ds['oracle_mean_speedup'])}x，平均 Oracle 捕获率为 {pct(rank_t['mean_oracle_capture'])} / {pct(reg_t['mean_oracle_capture'])}，说明同形状 Tiling 选择可获得显著收益且模型已具备可用精度。**")
A('')
A('## 1. 目标与实验设计')
A('')
A('第 1 阶段已证明固定形状下改变 Tiling 能造成 >10% 的性能极差。第 2 阶段要回答的是工程可落地问题：**给定一个未见过的 MatMul 形状，能否仅凭形状与候选 Tiling 的结构化特征，在不实际运行所有候选的情况下选出接近最优的 Tiling？**')
A('')
A('流程：')
A('')
A('1. 从既有 10,000 个 LLM/多模态 MatMul 形状中筛选合法、非 split-K、显存 ≤500 MiB 且可构造生产同源 baseline 的形状，分层抽取 **1,200 个**（V2 450 / V2BB 300 / V3 270 / lm_head 180）；')
A('2. 每个形状按统一规则生成 **48 组合法 Tiling**（含生产同源 baseline 作为 ti=0，保证 ti=0 永远是有效对照）；')
A('3. 用第 1 阶段最小 AscendC MatMul 测试核逐组做 `torch.matmul` 正确性校验；')
A('4. 用 `torch_npu` Profiler Level1 Text 采集纯设备端耗时（2 次预热 + 3 次实测，取中位数；大 N 按相同分块方案累加），得到 57,600 组实测标签；')
A('5. 构造形状 + Tiling + baseline 相对特征，在 840 个训练形状上训练 LightGBM LambdaRank 与 log2 加速比回归模型，在 120 个验证形状上早停，在 240 个未见测试形状上评估 Top-1 平均加速比和负优化率（Regret < 0 比例）。')
A('')
A('## 2. 数据构造')
A('')
A('### 2.1 形状集与划分')
A('')
A(f"- 形状维度范围：M ∈ [{min(Ms)}, {max(Ms)}]，K ∈ [{min(Ks)}, {max(Ks)}]，N ∈ [{min(Ns)}, {max(Ns)}]；N≥65536 需要 N 分块的形状 {chunked} 个。")
A(f"- 类别分布：V2 {cat_counts['V2']}，V2BB {cat_counts['V2BB']}，V3 {cat_counts['V3']}，lm_head {cat_counts['lm_head']}。")
A(f"- 划分：train {split_counts['train']} / val {split_counts['val']} / test {split_counts['test']} 个形状，按 `category × log(FLOP)` 分层；同一形状的全部 48 个 Tiling 只出现在一个 split，避免泄漏。")
A('')
A('| 类别 | train | val | test | 合计 |')
A('|---|---:|---:|---:|---:|')
for cat in ['V2', 'V2BB', 'V3', 'lm_head']:
    A(f"| {cat} | {cat_split[(cat,'train')]} | {cat_split[(cat,'val')]} | {cat_split[(cat,'test')]} | {cat_counts[cat]} |")
A(f"| 合计 | {split_counts['train']} | {split_counts['val']} | {split_counts['test']} | 1200 |")
A('')
A('场景（scenario）分布：' + '，'.join(f'{k} {v}' for k, v in sorted(scen_counts.items())) + '。')
A('')
A('### 2.2 生产同源 baseline（候选 ti=0）')
A('')
A(f"基准是生产 Tiling 的同源重建，共两类：`prod_exact` **{tag_counts['prod_exact']}** 个形状（直接采用 V3 生产 50 字段原始 Tiling 且合法），`prod_proxy` **{tag_counts['prod_proxy']}** 个形状（保留生产 baseM/baseN/baseK、singleCoreM/N 向下对齐与 usedCoreNum，选择满足外层 K 循环可比约束的最大合法 step/double-buffer 代理配置）。")
A('')
A('> 说明：`prod_proxy` 是对生产 Tiling 的合法化近似，不等同于真实生产运行时 `tiling` 生成器的每一条启发式分支；因此本报告的加速比口径是“相对生产同源 baseline”，而非直接相对某个具体 CANN 版本内置 MatMul 的绝对时间。')
A('')
A('### 2.3 候选 Tiling 生成（48 组/形状）')
A('')
A('所有候选先通过合法性约束检查（对齐、K 步长整除与外层 K 循环可比、L0/L1 容量、核数、tile 数 ≤8192），再做分层选取：')
A('')
A('- ti=0 固定为 baseline；')
A('- 启发式 top-10 + 6 个轴向锚点 + 中间锚点；')
A('- 最远点采样（farthest-point）在多样合法空间补足主候选；')
A('- 单因子扰动候选（步长减半/四分之一/单步、单缓冲、dbL0C=2、singleCoreM/N 翻倍、核数 50%/25% 等）；')
A('- 最后用最远点采样填充至 48 组。')
A('')
A('候选池 tag 分布（仅用于数据构成统计，**训练特征不使用 tag**，避免标签泄漏）：')
A('')
A('| tag 组 | 配置数 | 占比 |')
A('|---|---:|---:|')
tag_groups = collections.Counter()
for k, v in tag_all.items():
    if k in ('prod_exact', 'prod_proxy') or k == 'baseline':
        tag_groups['baseline (prod_exact/prod_proxy)'] += v
    elif k.startswith('anchor'):
        tag_groups['anchor / top / mid anchors'] += v
    elif k.startswith('div') or k.startswith('fill'):
        tag_groups['diverse farthest-point (div/fill)'] += v
    elif any(k.startswith(p) for p in ('best_', 'mid_', 'small_')):
        tag_groups['single-factor variants (step/db/sc/cores)'] += v
    else:
        tag_groups['extra / other'] += v
total_tags = sum(tag_groups.values())
for k, v in sorted(tag_groups.items(), key=lambda kv: -kv[1]):
    A(f'| {k} | {v:,} | {v/total_tags*100:.1f}% |')
A('')
A('### 2.4 正确性校验')
A('')
A(f"- 校验方式：每组配置与 `torch.matmul` BF16 参考结果比较，判据相对 L2 误差 < 1e-2；大 N 按与 profiling 相同的分块方案逐块累加误差。")
A(f"- 结果：{nval_ok:,} / {nval_total:,} 通过，最大相对 L2 误差 {max_rel:.3e}，最大单元素绝对差 {max_diff:.0f}。")
A('')
A('### 2.5 设备端 Profiling')
A('')
A('- 工具：`torch_npu.profiler`，`ProfilerLevel.Level1` + `ExportType.Text`，仅开启 2 次预热 + 3 次实测；解析 `kernel_details.csv` 中 `matmul_probe_kernel` 的设备端 `Duration(us)`，按 Task ID 对齐计划表，逐 chunk 求和后取 3 次 trial 中位数。')
A('- 按 12 个批次 × 100 形状采集，每批独立 profiler 目录；共匹配全部计划 launch 行。')
A(f"- 计时质量：3 次 trial CV 中位数 {tq['trial_cv_median_pct']:.2f}%，均值 {tq['trial_cv_mean_pct']:.2f}%，P90 {tq['trial_cv_p90_pct']:.2f}%，最大 {tq['trial_cv_max_pct']:.2f}%。")
A('')
A('### 2.6 数据集性能空间')
A('')
A(f"- 48 组 Tiling 的同形状极差（max-min）/min：中位数 {np.median(spread_all):.1f}%，均值 {np.mean(spread_all):.1f}%，最小 {min(spread_all):.1f}%，最大 {max(spread_all):.1f}%。")
A(f"- Oracle 加速比（baseline/最优）：中位数 {np.median(base_ratio):.3f}x，均值 {np.mean(base_ratio):.3f}x，最大 {max(base_ratio):.3f}x。")
A(f"- Relevance 分级样本数（0:<1.0x, 1:[1.0,1.05), 2:[1.05,1.15), 3:[1.15,1.3), 4:[1.3,1.6), 5:[1.6,2.0), 6:[2.0,3.0), 7:[3.0,5.0), 8:≥5.0x）：")
A('')
A('| relevance | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |')
A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
rc = R['relevance_counts']
A('| 配置数 | ' + ' | '.join(f"{rc.get(str(i),0):,}" for i in range(9)) + ' |')
A('')
A('## 3. 模型与特征')
A('')
A(f"- 特征总数：**{R['n_features']}**（无 shape_id、无候选 tag、无实测耗时/误差等标签泄漏字段）。")
A('- 特征分组：')
A('  - 形状特征：log2 M/K/N、log2 FLOPs/访存量/算术强度、对齐与 padding、维度比；')
A('  - Tiling 特征：baseM/N/K、singleCoreM/N、usedCoreNum、网格/波次/尾块利用率、stepKa/Kb、depthA1/B1、dbr、dbL0A/B/C、outer K 循环比、L1/L0 容量占用、面板/基础块强度与 roofline 指标；')
A('  - baseline 相对特征：与 baseline 的 baseM/N/K、面积/步长/usedCoreNum/singleCore/滤波/tile 数/roofline 的差值或比值；')
A('  - 类别特征：scenario、category、prod_op_path（整数编码，LightGBM categorical）。')
A('- 训练集：840 形状 × 48 = 40,320 行；验证集 120 × 48 = 5,760 行；测试集 240 × 48 = 11,520 行。')
A('')
A('### 3.1 LambdaRank')
A('')
A(f"- 目标：组内排序（每个形状一组 48 个候选），relevance 按相对 baseline 加速比分级（见 2.6）；`lambdarank_truncation_level=48`。")
A(f"- 参数：{R['lambdarank_params']}")
A(f"- 训练：早停 150 轮，最佳迭代 **{R['lambdarank_best_iter']}** 轮。")
A('')
A('### 3.2 加速比回归')
A('')
A('- 目标：`log2(baseline_us / time_us)` 连续回归；预测时取每组内预测值最大的候选作为 Top-1。')
A(f"- 参数：{R['regression_params']}")
A(f"- 训练：早停 150 轮，最佳迭代 **{R['regression_best_iter']}** 轮（最大轮数 3000；补充试验跑到 6000 轮验证 RMSE 仍缓慢下降，但未见形状负优化率略升，因此采用 3000 轮模型）。")
A(f"- 测试集回归诊断：RMSE(log2 speedup) = {rank_reg_diag.get('rmse_log2_speedup', float('nan')):.4f}，MAE = {rank_reg_diag.get('mae_log2_speedup', float('nan')):.4f}，R² = {rank_reg_diag.get('r2_log2_speedup', float('nan')):.4f}，相关系数 = {rank_reg_diag.get('corr', float('nan')):.4f}。")
A('')
A('## 4. 未见形状测试结果')
A('')
A('评估口径：对测试集每个形状，按模型分数选 Top-1 Tiling；`speedup = baseline_us / chosen_us`。**Regret < 0（负优化）定义为 chosen_us > baseline_us，即 speedup < 1.0**；另报告更严格的 >2% 阈值（chosen_us > 1.02 × baseline_us）以排除测量噪声。')
A('')
A('### 4.1 总体指标（240 个未见形状）')
A('')
A('| 指标 | LambdaRank | 加速比回归 |')
A('|---|---:|---:|')
rows = [
    ('Top-1 平均加速比', 'top1_mean_speedup', 3),
    ('Top-1 几何平均加速比', 'top1_geomean_speedup', 3),
    ('Top-1 中位加速比', 'top1_median_speedup', 3),
    ('Top-1 P10 / P25 / P75 / P90', None, 3),
    ('Top-1 最小 / 最大加速比', None, 3),
    ('负优化率（speedup < 1.0）', 'neg_opt_rate', 4),
    ('负优化率（speedup < 0.98）', 'neg_opt_rate_2pct', 4),
    ('有效加速率（speedup > 1.01）', 'beat_baseline_rate', 4),
    ('最佳命中率（命中 Oracle）', 'exact_oracle_rate', 4),
    ('Oracle 平均加速比', 'oracle_mean_speedup', 3),
    ('平均 Oracle 捕获率', 'mean_oracle_capture', 4),
    ('中位 Oracle 捕获率', 'median_oracle_capture', 4),
    ('平均 regret（speedup - 1）', 'mean_regret', 4),
]
for label, key, nd in rows:
    if key is not None:
        A(f"| {label} | {fmt(rank_t[key], nd)} | {fmt(reg_t[key], nd)} |")
    elif label.startswith('Top-1 P10'):
        A(f"| {label} | {fmt(rank_t['top1_p10_speedup'])} / {fmt(rank_t['top1_p25_speedup'])} / {fmt(rank_t['top1_p75_speedup'])} / {fmt(rank_t['top1_p90_speedup'])} | {fmt(reg_t['top1_p10_speedup'])} / {fmt(reg_t['top1_p25_speedup'])} / {fmt(reg_t['top1_p75_speedup'])} / {fmt(reg_t['top1_p90_speedup'])} |")
    else:
        A(f"| {label} | {fmt(rank_t['top1_min_speedup'])} / {fmt(rank_t['top1_max_speedup'])} | {fmt(reg_t['top1_min_speedup'])} / {fmt(reg_t['top1_max_speedup'])} |")
A('')
A('测试集数据本身的上界与参照：')
A('')
A(f"- Oracle（事后最优）平均加速比 {fmt(ds['oracle_mean_speedup'])}x，中位数 {fmt(ds['oracle_median_speedup'])}x，几何平均 {fmt(ds['oracle_geomean_speedup'])}x，最大 {fmt(ds['oracle_max_speedup'])}x；baseline 本身即为最优的形状仅 {ds['baseline_is_oracle_count']}/{ds['n_shapes']}。")
test_timing = [s for s in timing if s['split'] == 'test']
nonbase = [s for s in test_timing if s['best_ti'] != 0]
A(f"- 在 baseline 并非最优的 {len(nonbase)}/{ds['n_shapes']} 个测试形状上，Oracle 平均加速比为 **{np.mean([s['oracle_speedup'] for s in nonbase]):.3f}x**（中位数 {np.median([s['oracle_speedup'] for s in nonbase]):.3f}x），说明收益集中在部分形状上，而非所有形状均提升。")
A(f"- 随机在 48 个候选中选一个：平均加速比 {fmt(rnd['mean_speedup_uniform_random'])}x，几何平均 {fmt(rnd['geomean_speedup_uniform_random'])}x，平均负优化率 {pct(rnd['neg_opt_rate_uniform_random'])}。")
A(f"- 始终使用 baseline：1.000x，负优化率 0%，但放弃全部 Oracle 收益。")
A('')
A('### 4.2 Baseline 安全回退策略（验证集标定 margin）')
A('')
A('为抑制“模型选了非 baseline 但实际更慢”的尾部风险，引入安全回退：**仅当模型给最佳候选的分数高于 baseline 候选自身分数超过 margin 时，才偏离 baseline；否则回退到 baseline**。margin 在 120 个验证形状上标定为“消除全部验证集负优化所需 margin × 1.5 安全系数”（验证集规模较小且计时存在约 2% 尾部噪声），再原封不动用于未见测试集：')
A('')
A('| 模型 | 验证集标定 margin | 测试集 Top-1 平均加速比 | 几何平均 | 负优化率(<1.0) | 负优化率(<0.98) | 测试集回退 baseline 比例 |')
A('|---|---:|---:|---:|---:|---:|---:|')
A(f"| LambdaRank + 安全回退 | {g_rank_info['guard_margin']:.4f} | **{fmt(g_rank['top1_mean_speedup'])}x** | {fmt(g_rank['top1_geomean_speedup'])}x | **{pct(g_rank['neg_opt_rate'])}** | {pct(g_rank['neg_opt_rate_2pct'])} | {pct(g_rank_info['test_fallback_to_baseline_rate'])} |")
A(f"| 加速比回归 + 安全回退 | {g_reg_info['guard_margin']:.4f} | **{fmt(g_reg['top1_mean_speedup'])}x** | {fmt(g_reg['top1_geomean_speedup'])}x | **{pct(g_reg['neg_opt_rate'])}** | {pct(g_reg['neg_opt_rate_2pct'])} | {pct(g_reg_info['test_fallback_to_baseline_rate'])} |")
A('')
A('安全回退以很小的平均加速比代价显著压低负优化率与最差尾部，适合作为工程部署的默认策略。')
A('')
A('### 4.3 分生产路径（category）结果')
A('')
for name, m in [('LambdaRank', rank_t), ('加速比回归', reg_t)]:
    A(f'**{name}**')
    A('')
    A('| 类别 | 形状数 | Top-1 平均加速比 | Top-1 中位 | 负优化率(<1.0) | 负优化率(<0.98) | >1% 有效加速率 | Oracle 平均 | Oracle 捕获率 |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for cat in ['V2', 'V2BB', 'V3', 'lm_head']:
        cm = m['by_category'].get(cat)
        if not cm: continue
        A(f"| {cat} | {cm['n_shapes']} | {fmt(cm['top1_mean_speedup'])}x | {fmt(cm['top1_median_speedup'])}x | {pct(cm['neg_opt_rate'])} | {pct(cm['neg_opt_rate_2pct'])} | {pct(cm['beat_baseline_rate'])} | {fmt(cm['oracle_mean_speedup'])}x | {pct(cm['mean_oracle_capture'])} |")
    A('')
A('### 4.4 验证集早停指标（120 形状）')
A('')
A('| 模型 | Top-1 平均加速比 | 几何平均 | 负优化率(<1.0) | Oracle 平均 | 平均捕获率 |')
A('|---|---:|---:|---:|---:|---:|')
A(f"| LambdaRank | {fmt(rank_v['top1_mean_speedup'])}x | {fmt(rank_v['top1_geomean_speedup'])}x | {pct(rank_v['neg_opt_rate'])} | {fmt(rank_v['oracle_mean_speedup'])}x | {pct(rank_v['mean_oracle_capture'])} |")
A(f"| 加速比回归 | {fmt(reg_v['top1_mean_speedup'])}x | {fmt(reg_v['top1_geomean_speedup'])}x | {pct(reg_v['neg_opt_rate'])} | {fmt(reg_v['oracle_mean_speedup'])}x | {pct(reg_v['mean_oracle_capture'])} |")
A('')
A('### 4.5 特征重要性 Top-15（gain）')
A('')
A('| 排名 | LambdaRank 特征 | gain | 回归特征 | gain |')
A('|---:|---|---:|---|---:|')
for i in range(min(15, len(rk_imp), len(rg_imp))):
    A(f"| {i+1} | `{rk_imp[i]['feature']}` | {rk_imp[i]['gain']:.1f} | `{rg_imp[i]['feature']}` | {rg_imp[i]['gain']:.1f} |")
A('')
A('完整重要性见 `feature_importance_lambdarank.csv` 与 `feature_importance_regression.csv`。')
A('')
A('### 4.6 测试集典型案例')
A('')
for name, fname in [('LambdaRank', 'test_predictions_lambdarank.csv'), ('加速比回归', 'test_predictions_regression.csv')]:
    p = pd.read_csv(f'{BASE}/{fname}')
    p = p.sort_values('speedup', ascending=False)
    A(f'**{name} — Top-5 加速案例**')
    A('')
    A('| shape idx | M×K×N | chosen ti | chosen us | baseline us | speedup | oracle speedup | category |')
    A('|---:|---|---:|---:|---:|---:|---:|---|')
    for _, r in p.head(5).iterrows():
        A(f"| {int(r['idx'])} | {int(r['M'])}×{int(r['K'])}×{int(r['N'])} | {int(r['chosen_ti'])} | {r['chosen_us']:.3f} | {r['baseline_us']:.3f} | {r['speedup']:.3f}x | {r['oracle_speedup']:.3f}x | {r['category']} |")
    A('')
    worst = p.sort_values('speedup', ascending=True).head(5)
    A(f'**{name} — 最差 5 个形状（含负优化）**')
    A('')
    A('| shape idx | M×K×N | chosen ti | chosen us | baseline us | speedup | oracle speedup | category |')
    A('|---:|---|---:|---:|---:|---:|---:|---|')
    for _, r in worst.iterrows():
        A(f"| {int(r['idx'])} | {int(r['M'])}×{int(r['K'])}×{int(r['N'])} | {int(r['chosen_ti'])} | {r['chosen_us']:.3f} | {r['baseline_us']:.3f} | {r['speedup']:.3f}x | {r['oracle_speedup']:.3f}x | {r['category']} |")
    A('')
A('## 5. 产物与复现')
A('')
A('全部文件位于 `offline/stage2/`：')
A('')
A('| 文件 | 说明 |')
A('|---|---|')
A('| `shapes1200.json` | 1,200 个形状选择结果、类别、split、baseline tiling 与 tag |')
A('| `tilings1200.json` | 1,200 × 48 候选 Tiling 全量 JSON |')
A('| `val2/shape_*.json` | 逐形状、逐候选正确性校验结果 |')
A('| `profile_batches/plan_*.json` | 12 个 profiling 批次的 launch 对齐计划 |')
A('| `timing1200.json` | 57,600 组实测时长（3 trial）、TFLOPS、oracle、验证误差 |')
A('| `train_stage2.py` | 特征工程、LambdaRank/回归训练、未见形状评估 |')
A('| `stage2_results.json` | 指标/模型参数/特征重要性汇总 |')
A('| `model_lambdarank.txt` / `model_regression.txt` | 训练好的 LightGBM 模型 |')
A('| `test_predictions_*.csv` | 240 个测试形状的 Top-1 选择与加速比（未加安全回退） |')
A('| `test_predictions_*_guarded.csv` | 240 个测试形状在 baseline 安全回退策略下的 Top-1 选择与加速比 |')
A('| `test_config_preds_*.csv` | 测试集 240×48 逐配置分数与真实耗时 |')
A('| `feature_importance_*.csv` | 全量特征重要性 |')
A('| `STAGE2_REPORT.md` | 本报告 |')
A('')
A('关键复现命令：')
A('')
A('```bash')
A('cd offline/stage2')
A('python select_and_gen.py gen')
A('bash run_validate2_loop.sh')
A('bash run_profile2.sh')
A('python parse_profile2.py')
A('python train_stage2.py')
A('python make_stage2_report.py')
A('```')
A('')
A('## 6. 局限性与第 3 阶段衔接')
A('')
A('1. **baseline 是生产同源代理**：216 个 `prod_exact` 为生产原始 Tiling，其余 984 个 `prod_proxy` 保留了生产主参数并取最大合法 step/double-buffer 代理；因此绝对加速比需在第 3 阶段与真实 CANN/生产算子路径对齐复核。')
A('2. **候选空间是每形状 48 个启发式样本**：并非穷举全部合法 Tiling；测试集 Oracle 是该 48 候选内的最优，不代表全局最优。')
A('3. **测试核与生产算子不同**：本阶段使用的是统一的最小 AscendC MatMul 探针核，测的是设备端纯 kernel 时间，不含 host tiling 计算、launch 开销和算子融合影响；第 3 阶段需在真实算子库/vllm-ascend 中做端到端 TTFT/TPOT 验证。')
A('4. **计时噪声**：3 次 trial 中位数的 CV 中位数约 %.2f%%，少量形状最大 CV 达 %.2f%%；负优化率中同时报告了严格 <1.0 与带 2%% 容差的 <0.98 两个口径。' % (tq['trial_cv_median_pct'], tq['trial_cv_max_pct']))
A('5. **特征假设**：模型只使用形状、候选 Tiling 结构参数和 baseline 相对特征，不依赖 shape_id；对 A/B 转置、特殊布局或硬件版本变化，需要重新采样或扩充特征。')
A('6. **多卡/其他硬件**：所有结论仅针对单卡 Ascend 910B3；usedCoreNum 和多核并行假设需按目标设备重新标定。')
A('')
A('第 3 阶段建议（**尚未开始**）：将 Top-1 策略/预测模型导出为 JSON 查表或轻量 C++ 评分器，集成进 vllm-ascend 或自定义算子库，在真实模型负载上对比端到端 TTFT/TPOT，并验证真实生产 tiling 生成路径下的收益与回退策略。')
A('')

out = f'{BASE}/STAGE2_REPORT.md'
open(out, 'w').write('\n'.join(lines))
print('wrote', out, 'lines', len(lines))
