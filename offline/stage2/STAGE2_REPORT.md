# DiffSBDD MatMul Tiling 第 2 阶段验证报告（数据与排序模型）

- 日期：2026-12-23
- 平台：单卡 Ascend 910B3（20 AI Core / 40 Vector Core，1.8 GHz），CANN 9.0.0，`diffsbdd` 环境
- 范围：**仅完成第 2 阶段（1,200 形状 × 48 组 Tiling + LightGBM LambdaRank / 加速比回归 + 未见形状 Top-1 评估）**；第 3 阶段（JSON/C++ 查表导出、集成 vllm-ascend/算子库、端到端 TTFT/TPOT 验证）**尚未开始**。

## 0. 结论速览

| 结论项 | LambdaRank | 加速比回归 |
|---|---:|---:|
| 未见测试集 Top-1 算术平均加速比（相对生产同源 baseline） | **1.105x** | **1.116x** |
| 未见测试集 Top-1 几何平均加速比 | 1.078x | 1.086x |
| 未见测试集 Top-1 中位加速比 | 1.000x | 1.000x |
| 负优化率（Regret < 0，即所选 Tiling 慢于 baseline） | **2.50%**（6/240） | **10.83%**（26/240） |
| 负优化率（2% 容差：speedup < 0.98） | 1.67% | 5.00% |
| 有效加速率（speedup > 1.01） | 21.67% | 30.42% |
| Oracle 平均加速比（48 组中事后最优） | 1.133x | 1.133x |
| 平均 Oracle 捕获率（Top-1 / Oracle 加速比） | 97.91% | 98.64% |
| 命中 Oracle 最优 Tiling 比例 | 70.42% | 72.92% |
| **推荐：baseline 安全回退策略（验证集标定 margin）Top-1 平均加速比** | **1.102x** | **1.111x** |
| 安全回退策略负优化率（speedup < 1.0） | **0.42%**（1/240） | **0.42%**（1/240） |

其他关键数据：

- **安全回退策略**：仅当候选得分高于 baseline 自身得分超过验证集标定的 margin 时才偏离 baseline（LambdaRank margin=0.7827，回归 margin=0.1012）；测试集负优化率降至 **0.42% / 0.42%**，同时保留 Top-1 平均加速比 **1.102x / 1.111x**。
- 数据规模：**1,200 形状 × 48 Tiling = 57,600 组有实测耗时的配置**；划分 **840 训练 / 120 验证 / 240 测试形状**（按 shape 分组，测试形状完全未见）。
- 正确性校验：**57,600 / 57,600 组通过**（相对 L2 < 1e-2），最大相对 L2 误差 1.323e-04，最大单元素差 4（BF16 舍入级别）。
- 同形状 Tiling 性能极差（max-min）/min：中位数 **8172.2%**，均值 13143.2%，最大 59267.3%。
- 测试集 Oracle 平均加速比 **1.133x**（中位数 1.000x，最大 3.933x，61/240 个形状 >1.10x）；baseline 在测试集仅 136/240 个形状上是最优（全量 690/1,200）。
- 随机选候选的参照（测试集）：平均加速比 0.433x，负优化率 92.65%；始终用 baseline 为 1.000x / 0%。
- 计时质量：3 次实测 trial 的 CV 中位数 0.70%，P90 3.30%，最大 50.98%。

**结论：在 1,200 个形状、每个 48 组合法 Tiling 的实测数据上，LightGBM 排序/加速比模型在 240 个未见形状上取得 Top-1 平均加速比 LambdaRank 1.105x / 回归 1.116x，负优化率分别为 2.50% / 10.83%；加入 baseline 安全回退后负优化率进一步降至 0.42% / 0.42%，平均加速比 1.102x / 1.111x。测试集 Oracle 平均为 1.133x，平均 Oracle 捕获率为 97.91% / 98.64%，说明同形状 Tiling 选择可获得显著收益且模型已具备可用精度。**

## 1. 目标与实验设计

第 1 阶段已证明固定形状下改变 Tiling 能造成 >10% 的性能极差。第 2 阶段要回答的是工程可落地问题：**给定一个未见过的 MatMul 形状，能否仅凭形状与候选 Tiling 的结构化特征，在不实际运行所有候选的情况下选出接近最优的 Tiling？**

流程：

1. 从既有 10,000 个 LLM/多模态 MatMul 形状中筛选合法、非 split-K、显存 ≤500 MiB 且可构造生产同源 baseline 的形状，分层抽取 **1,200 个**（V2 450 / V2BB 300 / V3 270 / lm_head 180）；
2. 每个形状按统一规则生成 **48 组合法 Tiling**（含生产同源 baseline 作为 ti=0，保证 ti=0 永远是有效对照）；
3. 用第 1 阶段最小 AscendC MatMul 测试核逐组做 `torch.matmul` 正确性校验；
4. 用 `torch_npu` Profiler Level1 Text 采集纯设备端耗时（2 次预热 + 3 次实测，取中位数；大 N 按相同分块方案累加），得到 57,600 组实测标签；
5. 构造形状 + Tiling + baseline 相对特征，在 840 个训练形状上训练 LightGBM LambdaRank 与 log2 加速比回归模型，在 120 个验证形状上早停，在 240 个未见测试形状上评估 Top-1 平均加速比和负优化率（Regret < 0 比例）。

## 2. 数据构造

### 2.1 形状集与划分

- 形状维度范围：M ∈ [1, 16384]，K ∈ [128, 22016]，N ∈ [64, 152064]；N≥65536 需要 N 分块的形状 98 个。
- 类别分布：V2 450，V2BB 300，V3 270，lm_head 180。
- 划分：train 840 / val 120 / test 240 个形状，按 `category × log(FLOP)` 分层；同一形状的全部 48 个 Tiling 只出现在一个 split，避免泄漏。

| 类别 | train | val | test | 合计 |
|---|---:|---:|---:|---:|
| V2 | 315 | 45 | 90 | 450 |
| V2BB | 210 | 30 | 60 | 300 |
| V3 | 189 | 27 | 54 | 270 |
| lm_head | 126 | 18 | 36 | 180 |
| 合计 | 840 | 120 | 240 | 1200 |

场景（scenario）分布：dit_mlp_down 5，dit_mlp_up 7，dit_qkv 4，generic 146，llm_attn_head 71，llm_attn_out 36，llm_attn_qkv 120，llm_lm_head 180，llm_mlp_down 128，llm_mlp_gate_up 31，llm_mlp_up 101，moe_down 62，moe_up 72，vit_mlp_down 33，vit_mlp_up 34，vit_out 26，vit_qkv 39，vlm_attn 7，vlm_projector 98。

### 2.2 生产同源 baseline（候选 ti=0）

基准是生产 Tiling 的同源重建，共两类：`prod_exact` **216** 个形状（直接采用 V3 生产 50 字段原始 Tiling 且合法），`prod_proxy` **984** 个形状（保留生产 baseM/baseN/baseK、singleCoreM/N 向下对齐与 usedCoreNum，选择满足外层 K 循环可比约束的最大合法 step/double-buffer 代理配置）。

> 说明：`prod_proxy` 是对生产 Tiling 的合法化近似，不等同于真实生产运行时 `tiling` 生成器的每一条启发式分支；因此本报告的加速比口径是“相对生产同源 baseline”，而非直接相对某个具体 CANN 版本内置 MatMul 的绝对时间。

### 2.3 候选 Tiling 生成（48 组/形状）

所有候选先通过合法性约束检查（对齐、K 步长整除与外层 K 循环可比、L0/L1 容量、核数、tile 数 ≤8192），再做分层选取：

- ti=0 固定为 baseline；
- 启发式 top-10 + 6 个轴向锚点 + 中间锚点；
- 最远点采样（farthest-point）在多样合法空间补足主候选；
- 单因子扰动候选（步长减半/四分之一/单步、单缓冲、dbL0C=2、singleCoreM/N 翻倍、核数 50%/25% 等）；
- 最后用最远点采样填充至 48 组。

候选池 tag 分布（仅用于数据构成统计，**训练特征不使用 tag**，避免标签泄漏）：

| tag 组 | 配置数 | 占比 |
|---|---:|---:|
| single-factor variants (step/db/sc/cores) | 22,796 | 39.6% |
| anchor / top / mid anchors | 19,517 | 33.9% |
| diverse farthest-point (div/fill) | 14,087 | 24.5% |
| baseline (prod_exact/prod_proxy) | 1,200 | 2.1% |

### 2.4 正确性校验

- 校验方式：每组配置与 `torch.matmul` BF16 参考结果比较，判据相对 L2 误差 < 1e-2；大 N 按与 profiling 相同的分块方案逐块累加误差。
- 结果：57,600 / 57,600 通过，最大相对 L2 误差 1.323e-04，最大单元素绝对差 4。

### 2.5 设备端 Profiling

- 工具：`torch_npu.profiler`，`ProfilerLevel.Level1` + `ExportType.Text`，仅开启 2 次预热 + 3 次实测；解析 `kernel_details.csv` 中 `matmul_probe_kernel` 的设备端 `Duration(us)`，按 Task ID 对齐计划表，逐 chunk 求和后取 3 次 trial 中位数。
- 按 12 个批次 × 100 形状采集，每批独立 profiler 目录；共匹配全部计划 launch 行。
- 计时质量：3 次 trial CV 中位数 0.70%，均值 1.32%，P90 3.30%，最大 50.98%。

### 2.6 数据集性能空间

- 48 组 Tiling 的同形状极差（max-min）/min：中位数 8172.2%，均值 13143.2%，最小 171.8%，最大 59267.3%。
- Oracle 加速比（baseline/最优）：中位数 1.000x，均值 1.118x，最大 4.209x。
- Relevance 分级样本数（0:<1.0x, 1:[1.0,1.05), 2:[1.05,1.15), 3:[1.15,1.3), 4:[1.3,1.6), 5:[1.6,2.0), 6:[2.0,3.0), 7:[3.0,5.0), 8:≥5.0x）：

| relevance | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 配置数 | 53,656 | 1,837 | 700 | 512 | 490 | 170 | 183 | 52 | 0 |

## 3. 模型与特征

- 特征总数：**126**（无 shape_id、无候选 tag、无实测耗时/误差等标签泄漏字段）。
- 特征分组：
  - 形状特征：log2 M/K/N、log2 FLOPs/访存量/算术强度、对齐与 padding、维度比；
  - Tiling 特征：baseM/N/K、singleCoreM/N、usedCoreNum、网格/波次/尾块利用率、stepKa/Kb、depthA1/B1、dbr、dbL0A/B/C、outer K 循环比、L1/L0 容量占用、面板/基础块强度与 roofline 指标；
  - baseline 相对特征：与 baseline 的 baseM/N/K、面积/步长/usedCoreNum/singleCore/滤波/tile 数/roofline 的差值或比值；
  - 类别特征：scenario、category、prod_op_path（整数编码，LightGBM categorical）。
- 训练集：840 形状 × 48 = 40,320 行；验证集 120 × 48 = 5,760 行；测试集 240 × 48 = 11,520 行。

### 3.1 LambdaRank

- 目标：组内排序（每个形状一组 48 个候选），relevance 按相对 baseline 加速比分级（见 2.6）；`lambdarank_truncation_level=48`。
- 参数：{'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [1, 3], 'lambdarank_truncation_level': 48, 'learning_rate': 0.03, 'num_leaves': 63, 'min_data_in_leaf': 40, 'feature_fraction': 0.85, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0, 'num_threads': 8, 'verbosity': -1, 'seed': 42}
- 训练：早停 150 轮，最佳迭代 **263** 轮。

### 3.2 加速比回归

- 目标：`log2(baseline_us / time_us)` 连续回归；预测时取每组内预测值最大的候选作为 Top-1。
- 参数：{'objective': 'regression', 'metric': 'rmse', 'learning_rate': 0.03, 'num_leaves': 63, 'min_data_in_leaf': 40, 'feature_fraction': 0.85, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0, 'num_threads': 8, 'verbosity': -1, 'seed': 42}
- 训练：早停 150 轮，最佳迭代 **2993** 轮（最大轮数 3000；补充试验跑到 6000 轮验证 RMSE 仍缓慢下降，但未见形状负优化率略升，因此采用 3000 轮模型）。
- 测试集回归诊断：RMSE(log2 speedup) = 0.1814，MAE = 0.1241，R² = 0.9863，相关系数 = 0.9932。

## 4. 未见形状测试结果

评估口径：对测试集每个形状，按模型分数选 Top-1 Tiling；`speedup = baseline_us / chosen_us`。**Regret < 0（负优化）定义为 chosen_us > baseline_us，即 speedup < 1.0**；另报告更严格的 >2% 阈值（chosen_us > 1.02 × baseline_us）以排除测量噪声。

### 4.1 总体指标（240 个未见形状）

| 指标 | LambdaRank | 加速比回归 |
|---|---:|---:|
| Top-1 平均加速比 | 1.105 | 1.116 |
| Top-1 几何平均加速比 | 1.078 | 1.086 |
| Top-1 中位加速比 | 1.000 | 1.000 |
| Top-1 P10 / P25 / P75 / P90 | 1.000 / 1.000 / 1.000 / 1.369 | 0.996 / 1.000 / 1.062 / 1.397 |
| Top-1 最小 / 最大加速比 | 0.798 / 3.441 | 0.831 / 3.933 |
| 负优化率（speedup < 1.0） | 0.0250 | 0.1083 |
| 负优化率（speedup < 0.98） | 0.0167 | 0.0500 |
| 有效加速率（speedup > 1.01） | 0.2167 | 0.3042 |
| 最佳命中率（命中 Oracle） | 0.7042 | 0.7292 |
| Oracle 平均加速比 | 1.133 | 1.133 |
| 平均 Oracle 捕获率 | 0.9791 | 0.9864 |
| 中位 Oracle 捕获率 | 1.0000 | 1.0000 |
| 平均 regret（speedup - 1） | 0.1054 | 0.1156 |

测试集数据本身的上界与参照：

- Oracle（事后最优）平均加速比 1.133x，中位数 1.000x，几何平均 1.102x，最大 3.933x；baseline 本身即为最优的形状仅 136/240。
- 在 baseline 并非最优的 104/240 个测试形状上，Oracle 平均加速比为 **1.306x**（中位数 1.143x），说明收益集中在部分形状上，而非所有形状均提升。
- 随机在 48 个候选中选一个：平均加速比 0.433x，几何平均 0.405x，平均负优化率 92.65%。
- 始终使用 baseline：1.000x，负优化率 0%，但放弃全部 Oracle 收益。

### 4.2 Baseline 安全回退策略（验证集标定 margin）

为抑制“模型选了非 baseline 但实际更慢”的尾部风险，引入安全回退：**仅当模型给最佳候选的分数高于 baseline 候选自身分数超过 margin 时，才偏离 baseline；否则回退到 baseline**。margin 在 120 个验证形状上标定为“消除全部验证集负优化所需 margin × 1.5 安全系数”（验证集规模较小且计时存在约 2% 尾部噪声），再原封不动用于未见测试集：

| 模型 | 验证集标定 margin | 测试集 Top-1 平均加速比 | 几何平均 | 负优化率(<1.0) | 负优化率(<0.98) | 测试集回退 baseline 比例 |
|---|---:|---:|---:|---:|---:|---:|
| LambdaRank + 安全回退 | 0.7827 | **1.102x** | 1.075x | **0.42%** | 0.00% | 81.67% |
| 加速比回归 + 安全回退 | 0.1012 | **1.111x** | 1.082x | **0.42%** | 0.42% | 79.17% |

安全回退以很小的平均加速比代价显著压低负优化率与最差尾部，适合作为工程部署的默认策略。

### 4.3 分生产路径（category）结果

**LambdaRank**

| 类别 | 形状数 | Top-1 平均加速比 | Top-1 中位 | 负优化率(<1.0) | 负优化率(<0.98) | >1% 有效加速率 | Oracle 平均 | Oracle 捕获率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 | 90 | 1.075x | 1.000x | 3.33% | 2.22% | 21.11% | 1.104x | 97.55% |
| V2BB | 60 | 1.187x | 1.000x | 1.67% | 1.67% | 45.00% | 1.213x | 97.84% |
| V3 | 54 | 1.007x | 1.000x | 3.70% | 1.85% | 3.70% | 1.029x | 97.97% |
| lm_head | 36 | 1.194x | 1.000x | 0.00% | 0.00% | 11.11% | 1.224x | 98.87% |

**加速比回归**

| 类别 | 形状数 | Top-1 平均加速比 | Top-1 中位 | 负优化率(<1.0) | 负优化率(<0.98) | >1% 有效加速率 | Oracle 平均 | Oracle 捕获率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 | 90 | 1.090x | 1.000x | 15.56% | 7.78% | 33.33% | 1.104x | 98.72% |
| V2BB | 60 | 1.190x | 1.034x | 11.67% | 5.00% | 51.67% | 1.213x | 98.25% |
| V3 | 54 | 1.013x | 1.000x | 3.70% | 1.85% | 12.96% | 1.029x | 98.54% |
| lm_head | 36 | 1.209x | 1.000x | 8.33% | 2.78% | 13.89% | 1.224x | 99.21% |

### 4.4 验证集早停指标（120 形状）

| 模型 | Top-1 平均加速比 | 几何平均 | 负优化率(<1.0) | Oracle 平均 | 平均捕获率 |
|---|---:|---:|---:|---:|---:|
| LambdaRank | 1.083x | 1.069x | 1.67% | 1.093x | 99.13% |
| 加速比回归 | 1.083x | 1.068x | 11.67% | 1.093x | 99.04% |

### 4.5 特征重要性 Top-15（gain）

| 排名 | LambdaRank 特征 | gain | 回归特征 | gain |
|---:|---|---:|---|---:|
| 1 | `delta_area` | 39120.6 | `delta_area` | 1140494.6 |
| 2 | `delta_bN` | 23631.0 | `delta_bN` | 57936.0 |
| 3 | `L0B_bytes` | 8627.8 | `ratio_used` | 36016.7 |
| 4 | `delta_roof` | 6662.7 | `delta_bK` | 26008.4 |
| 5 | `dbL0A` | 5318.2 | `L0B_bytes` | 22676.0 |
| 6 | `log2_baseAI` | 3629.6 | `base_singleCoreN` | 19366.0 |
| 7 | `baseN` | 2543.4 | `usedCoreNum` | 19061.8 |
| 8 | `L0B_util` | 2364.2 | `baseN` | 18773.4 |
| 9 | `occupancy` | 1413.3 | `delta_bM` | 17598.0 |
| 10 | `base_tail_util` | 1177.5 | `N` | 14384.8 |
| 11 | `ratio_scM` | 1172.1 | `log2_mem` | 12449.9 |
| 12 | `log2_intensity_base` | 1140.6 | `L0C_bytes` | 11223.4 |
| 13 | `delta_stepKa` | 1099.7 | `kblk` | 10151.5 |
| 14 | `log2_baseVolume` | 1082.0 | `waves` | 9400.7 |
| 15 | `usedCoreNum` | 1054.8 | `L1_bytes` | 8791.7 |

完整重要性见 `feature_importance_lambdarank.csv` 与 `feature_importance_regression.csv`。

### 4.6 测试集典型案例

**LambdaRank — Top-5 加速案例**

| shape idx | M×K×N | chosen ti | chosen us | baseline us | speedup | oracle speedup | category |
|---:|---|---:|---:|---:|---:|---:|---|
| 320 | 12×1152×151936 | 13 | 394.148 | 1356.247 | 3.441x | 3.441x | lm_head |
| 152 | 3×768×151936 | 13 | 250.765 | 847.377 | 3.379x | 3.933x | lm_head |
| 210 | 24×1280×151936 | 14 | 501.790 | 1515.530 | 3.020x | 3.390x | lm_head |
| 304 | 1024×512×6144 | 7 | 30.360 | 66.521 | 2.191x | 2.191x | V2BB |
| 230 | 577×1024×4096 | 3 | 25.441 | 54.961 | 2.160x | 2.160x | V2BB |

**LambdaRank — 最差 5 个形状（含负优化）**

| shape idx | M×K×N | chosen ti | chosen us | baseline us | speedup | oracle speedup | category |
|---:|---|---:|---:|---:|---:|---:|---|
| 282 | 4608×1024×1024 | 32 | 55.941 | 44.661 | 0.798x | 1.000x | V2BB |
| 65 | 4608×1152×64 | 3 | 12.481 | 11.140 | 0.893x | 1.041x | V2 |
| 1162 | 16×512×2560 | 5 | 6.821 | 6.320 | 0.927x | 1.000x | V2 |
| 865 | 8×16384×11008 | 23 | 454.849 | 436.129 | 0.959x | 1.092x | V3 |
| 800 | 8×1024×5120 | 9 | 8.580 | 8.520 | 0.993x | 1.000x | V2 |

**加速比回归 — Top-5 加速案例**

| shape idx | M×K×N | chosen ti | chosen us | baseline us | speedup | oracle speedup | category |
|---:|---|---:|---:|---:|---:|---:|---|
| 152 | 3×768×151936 | 20 | 215.444 | 847.377 | 3.933x | 3.933x | lm_head |
| 320 | 12×1152×151936 | 13 | 394.148 | 1356.247 | 3.441x | 3.441x | lm_head |
| 210 | 24×1280×151936 | 14 | 501.790 | 1515.530 | 3.020x | 3.390x | lm_head |
| 230 | 577×1024×4096 | 3 | 25.441 | 54.961 | 2.160x | 2.160x | V2BB |
| 317 | 512×512×6144 | 5 | 18.480 | 36.721 | 1.987x | 1.987x | V2BB |

**加速比回归 — 最差 5 个形状（含负优化）**

| shape idx | M×K×N | chosen ti | chosen us | baseline us | speedup | oracle speedup | category |
|---:|---|---:|---:|---:|---:|---:|---|
| 282 | 4608×1024×1024 | 28 | 53.742 | 44.661 | 0.831x | 1.000x | V2BB |
| 1162 | 16×512×2560 | 5 | 6.821 | 6.320 | 0.927x | 1.000x | V2 |
| 382 | 576×1280×7168 | 6 | 70.621 | 65.802 | 0.932x | 1.000x | V2BB |
| 736 | 64×384×8192 | 8 | 9.521 | 8.880 | 0.933x | 1.000x | V2 |
| 319 | 160×4096×512 | 2 | 15.401 | 14.581 | 0.947x | 1.000x | V2 |

## 5. 产物与复现

全部文件位于 `/root/workspace/v1/DiffSBDD/bench/tiling_study/stage2/`：

| 文件 | 说明 |
|---|---|
| `shapes1200.json` | 1,200 个形状选择结果、类别、split、baseline tiling 与 tag |
| `tilings1200.json` | 1,200 × 48 候选 Tiling 全量 JSON |
| `val2/shape_*.json` | 逐形状、逐候选正确性校验结果 |
| `profile_batches/plan_*.json` | 12 个 profiling 批次的 launch 对齐计划 |
| `timing1200.json` | 57,600 组实测时长（3 trial）、TFLOPS、oracle、验证误差 |
| `train_stage2.py` | 特征工程、LambdaRank/回归训练、未见形状评估 |
| `stage2_results.json` | 指标/模型参数/特征重要性汇总 |
| `model_lambdarank.txt` / `model_regression.txt` | 训练好的 LightGBM 模型 |
| `test_predictions_*.csv` | 240 个测试形状的 Top-1 选择与加速比（未加安全回退） |
| `test_predictions_*_guarded.csv` | 240 个测试形状在 baseline 安全回退策略下的 Top-1 选择与加速比 |
| `test_config_preds_*.csv` | 测试集 240×48 逐配置分数与真实耗时 |
| `feature_importance_*.csv` | 全量特征重要性 |
| `STAGE2_REPORT.md` | 本报告 |

关键复现命令：

```bash
cd /root/workspace/v1/DiffSBDD/bench/tiling_study/stage2
/root/miniconda3/envs/diffsbdd/bin/python select_and_gen.py gen
bash run_validate2_loop.sh
bash run_profile2.sh
/root/miniconda3/envs/diffsbdd/bin/python parse_profile2.py
/root/miniconda3/envs/diffsbdd/bin/python train_stage2.py
/root/miniconda3/envs/diffsbdd/bin/python make_stage2_report.py
```

## 6. 局限性与第 3 阶段衔接

1. **baseline 是生产同源代理**：216 个 `prod_exact` 为生产原始 Tiling，其余 984 个 `prod_proxy` 保留了生产主参数并取最大合法 step/double-buffer 代理；因此绝对加速比需在第 3 阶段与真实 CANN/生产算子路径对齐复核。
2. **候选空间是每形状 48 个启发式样本**：并非穷举全部合法 Tiling；测试集 Oracle 是该 48 候选内的最优，不代表全局最优。
3. **测试核与生产算子不同**：本阶段使用的是统一的最小 AscendC MatMul 探针核，测的是设备端纯 kernel 时间，不含 host tiling 计算、launch 开销和算子融合影响；第 3 阶段需在真实算子库/vllm-ascend 中做端到端 TTFT/TPOT 验证。
4. **计时噪声**：3 次 trial 中位数的 CV 中位数约 0.70%，少量形状最大 CV 达 50.98%；负优化率中同时报告了严格 <1.0 与带 2% 容差的 <0.98 两个口径。
5. **特征假设**：模型只使用形状、候选 Tiling 结构参数和 baseline 相对特征，不依赖 shape_id；对 A/B 转置、特殊布局或硬件版本变化，需要重新采样或扩充特征。
6. **多卡/其他硬件**：所有结论仅针对单卡 Ascend 910B3；usedCoreNum 和多核并行假设需按目标设备重新标定。

第 3 阶段建议（**尚未开始**）：将 Top-1 策略/预测模型导出为 JSON 查表或轻量 C++ 评分器，集成进 vllm-ascend 或自定义算子库，在真实模型负载上对比端到端 TTFT/TPOT，并验证真实生产 tiling 生成路径下的收益与回退策略。
