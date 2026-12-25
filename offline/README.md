# Offline decision flow (Stage 2)

本目录保存 `ascend-matmul-lut` 的离线决策流程实现：给定 MatMul 形状，生成 48 组候选 Tiling，并用 LightGBM 模型决定最终 Tiling。

> 说明：运行时包 `ascend_matmul_lut/` 只做静态 JSON 查表与无损回退；对于表外的新形状，需离线运行本目录流程生成并验证 Tiling，再写入 LUT 表。

## 目录结构

```text
offline/stage2/
├── common2.py                 # Tiling 构造、合法性约束、生产同源 baseline
├── select_and_gen.py          # 候选 Tiling 生成（48 组/形状）
├── train_stage2.py            # 特征构造 + LightGBM LambdaRank / 回归模型训练与评估
├── model_lambdarank.txt       # 训练好的 LambdaRank 模型
├── model_regression.txt       # 训练好的加速比回归模型
├── shapes1200.json            # 1200 个形状及其 baseline_tiling / split
├── timing1200.json            # 1200 × 48 候选的设备端耗时与标签（训练数据）
├── stage2_results.json        # 评估结果汇总
├── feature_importance_*.csv   # 特征重要性
├── test_predictions_*.csv     # 未见形状 Top-1 选择结果
├── STAGE2_REPORT.md           # Stage-2 完整实验报告
├── validate2.py               # 候选正确性验证（NPU + probe 核）
├── profile_batch.py           # torch_npu profiler 采集设备端耗时（NPU + probe 核）
├── parse_profile2.py          # 解析 profiler CSV，生成 timing1200.json
├── runtime2.py                # probe 核加载与 chunk 启动辅助
├── make_stage2_report.py      # 根据结果文件生成报告
└── run_*.sh                   # NPU 批量验证/采集脚本
```

## 离线决策流程

### 1. 新形状的候选 Tiling 生成

核心在 `select_and_gen.py`：

- `feasible_base_triples(shape, prod_bk=None)`：枚举满足对齐、L0A/L0B/L0C 容量和 K 整除约束的 `baseM/baseN/baseK`；
- `fit_sc()` / `primary_for_triple()`：确定 `singleCoreM/singleCoreN` 并构造主候选；
- `heuristic_score()`：候选启发式排序；
- `pick_step_variant()`：生成 `stepKa/stepKb` 扰动；
- `gen_candidates(shape, prod_tiling, baseline, baseline_tag)`：组合生成 48 组候选：
  1. `ti=0`：生产同源 baseline；
  2. 启发式 top-10；
  3. 轴向/中间锚点；
  4. farthest-point 多样性采样；
  5. step / buffer / cores 等单因子扰动；
  6. farthest-point 补足到 48 组。

合法性校验与 Tiling 字段构造在 `common2.py`：`build()`、`validate()`、`valid_step_pairs()`、`best_step_pair()`、`make_prod_baseline()`。

### 2. LightGBM 决策

核心在 `train_stage2.py`：

- `tiling_feats(d, M, K, N)`：形状、Tiling 结构、容量/roofline 等特征；
- `build_features()`：生成 1200 × 48 训练样本；
- 两个模型：
  - LambdaRank（组内排序，`model_lambdarank.txt`）；
  - 加速比回归（预测 `log2(baseline_us / time_us)`，`model_regression.txt`）；
- `evaluate_predictions()`：每个形状取预测分数最高的候选作为 Top-1，并支持 baseline 安全回退（未明显优于 baseline 时退回 `ti=0`）。

给定新形状时，先通过 `gen_candidates()` 得到候选列表，再用与 `train_stage2.py` 一致的 `tiling_feats()` / 形状特征构造特征，加载上述 LightGBM 模型打分并取 Top-1。

### 3. 复现命令

```bash
cd offline/stage2

# 重新生成 48 组候选（读取 shapes1200.json，输出 tilings1200.json）
python select_and_gen.py gen

# 重新训练 / 评估两个 LightGBM 模型（读取 shapes1200.json + timing1200.json）
python train_stage2.py
```

依赖：`numpy`、`pandas`、`lightgbm`。`select_shapes()` 需要上游 10k 形状数据（`shapes.json` / `tiling_10k.json` / `kernel_timing.json`），可通过环境变量 `TILING_STUDY_ROOT` 指定目录。

`validate2.py` / `profile_batch.py` 需要 Ascend NPU 与 probe 动态库/设备核，可通过 `MATMUL_PROBE_DIR` 指定 probe 目录（默认 `offline/probe`，仓库未包含探针二进制）。

## 产物说明

- 已包含：代码、两个 LightGBM 模型、`shapes1200.json`、`timing1200.json`、报告及小型结果 CSV/JSON。
- 未包含（体积大且可由流程重新生成）：`tilings1200.json`、`val2/`、`profile_batches/`、日志文件；`make_stage2_report.py` 需要这些完整产物才能重新生成报告。
