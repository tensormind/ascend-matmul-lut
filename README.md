# ascend-matmul-lut

Ascend 910B BF16 MatMul 静态 Tiling 查表运行时：**JSON 查表 + 极简 C++/pybind11 扩展 + AscendC 探针核**。
面向已验证的 V2BB / lm_head 形状，命中时用表内 `TCubeTiling` 直接下发 ND-BF16 MatMul 核（消除真实 `torch.matmul` 路径上的 `TransData` / 部分 host 开销）；未命中或任何不支持的输入都会**无损回退**到原始 `torch.matmul`。

## 特性

- **一行接入**：`pip install` 后 `patch_matmul()` 即可生效，无需改模型代码。
- **静态 JSON 查表**：39 条经真实 CANN 设备时间 + 两轮独立端到端 wall 验证（均 ≥1.05×）的表项；查找在 C++ `unordered_map` 中完成。
- **未命中无损回退**：形状不在表内、非 BF16、非连续、非 NPU、带梯度、非 2D、`out=` 形式等全部走原生 `at::matmul`。`torch.matmul` / `Tensor.matmul` / `@` 均通过 CPython fastcall + 方法描述符进入 C++，未命中路径无 Python 包装层开销。
- **C++ 热路径**：查表、入参校验、输出分配、probe 核启动、N 分块缓存与拼接全部在扩展内完成。
- **N ≥ 65536 分块**：按表内 `chunk_plan` 将 B 按列切为连续块（按静态权重缓存一次），逐块启动后拼接输出，规避 ND2NZ 16-bit stride 溢出。
- **单卡单流**：自动读取当前 torch_npu stream；切换 stream 无需手动绑定（每次命中查询当前 stream）。
- **可诊断**：`stats()` 返回 `calls / table_hits / dispatched / misses / fallbacks / launch_errors / kernel_loaded / kernel_error`。

## 安装

环境要求：Ascend 910B + CANN（默认 `/usr/local/Ascend/cann-9.0.0`，可用 `ASCEND_HOME_PATH` 覆盖）、`torch`、`torch_npu`、`pybind11`、`setuptools`。

```bash
# 方式 1：在已安装 torch / torch_npu 的源码环境中就地构建安装（无需联网构建隔离）
pip install --no-build-isolation .

# 方式 2：先构建 wheel 再安装（同样无需联网构建隔离）
pip wheel --no-build-isolation . -w dist
pip install dist/ascend_matmul_lut-0.1.0-*.whl
```

说明：本包是平台相关扩展（aarch64 + CANN + torch_npu），需在目标 NPU 环境构建/安装。`setup.py` 会在构建时定位 `torch_npu` 与 CANN 头文件/库。

## 使用

```python
import torch
import torch_npu
import ascend_matmul_lut as aml

aml.patch_matmul()                 # 一行生效（重复调用幂等）

a = torch.randn((3, 768), dtype=torch.bfloat16, device="npu")
b = torch.randn((768, 151936), dtype=torch.bfloat16, device="npu")
y = torch.matmul(a, b)             # 命中表项 -> probe 核；未命中 -> 原始 torch.matmul
y2 = a @ b                         # Tensor.matmul / @ 同样生效

print(aml.stats())                 # 查看命中/回退计数

aml.unpatch_matmul()               # 可选：恢复原始 torch.matmul
```

### 可选参数

```python
aml.patch_matmul(
    table_path="/path/to/tiling_lookup.json",   # 默认使用包内 data/tiling_lookup.json
    kernel_path="/path/to/matmul_probe_linked.o",  # 默认使用包内 data/matmul_probe_linked.o
    include_fallback_entries=True,              # False 时仅启用 model_nonfallback 表项
)
```

返回值为 JSON 表 `meta`；`aml.table_meta()` 可随时查看。

## 表项与收益范围

包内 `data/tiling_lookup.json` 共 39 条（13 V2BB + 26 lm_head），全部经真实 CANN profiler 对比（`MatMulV2/V3 + TransData` 总设备时间 ≥1.05×）与两轮独立端到端 wall 对比（均 ≥1.05×）筛选；表外形状不接管。

- 本 C++ 包实测（`PYTHONPATH=. python tests/test_patch.py --perf-all`，端到端含查表、输出分配、分块 `torch.cat`、host 下发；Ascend 910B3 单卡）：39 条命中均值 **2.12×**、中位数 **1.97×**、最小 **1.10×**、最大约 3.9×。其中 V2BB 约 1.1–1.7×，lm_head 约 1.1–3.9×。
- 未命中路径与原始 `torch.matmul` 结果逐位一致；单次 host dispatch 额外开销约 0.5 µs，稳态吞吐在测量噪声内与原始路径一致。
- lm_head 收益很大一部分来自消除真实 `torch.matmul` 前的 `TransData`；若生产权重已预转换为 NZ 或使用融合算子，应改按“仅 MatMul”收益（约 1.2×）评估，并在目标图中重测。
- 自定义核仅覆盖 BF16 2D 连续 ND 输入；不参与 autograd（带梯度时自动回退）。其他数据类型/布局/算子（`torch.mm`、`torch.bmm`、`F.linear` 等）不受影响。

## 包结构

```
ascend_matmul_lut/
├── pyproject.toml / setup.py / MANIFEST.in
├── csrc/
│   ├── lut_ext.cpp            # C++/pybind11 扩展：查表、ACL 加载/启动、分块缓存、回退
│   └── matmul_probe.cpp       # AscendC 探针核源码（审计用；运行时用预编译 .o）
├── ascend_matmul_lut/
│   ├── __init__.py
│   ├── _patch.py              # patch_matmul / unpatch_matmul / JSON 载入
│   └── data/
│       ├── tiling_lookup.json         # 39 条静态 tiling 表
│       └── matmul_probe_linked.o      # 已编译链接的 AscendC 设备核
├── offline/
│   ├── README.md              # Stage-2 离线决策流程说明
│   └── stage2/
│       ├── select_and_gen.py  # 新形状候选 Tiling 生成（48 组/形状）
│       ├── common2.py         # Tiling 构造 / 合法性约束 / baseline
│       ├── train_stage2.py    # 特征构造 + LightGBM 训练与决策
│       ├── model_lambdarank.txt / model_regression.txt
│       ├── shapes1200.json / timing1200.json
│       └── STAGE2_REPORT.md
└── tests/test_patch.py        # NPU 正确性 / 命中回退 / 性能冒烟测试
```

## 离线决策（Stage 2）

仓库的 `offline/stage2/` 保存了运行时 LUT 上游的离线决策流程：

1. `select_and_gen.py` 中的 `gen_candidates()` 为新形状生成 48 组合法候选 Tiling；
2. `train_stage2.py` 提取特征并用 `model_lambdarank.txt` / `model_regression.txt` 对候选打分、选择 Top-1（支持 baseline 安全回退）；
3. 选定配置经 Stage-3 验证后写入 `ascend_matmul_lut/data/tiling_lookup.json`。

详见 [offline/README.md](offline/README.md)。

## 测试

```bash
PYTHONPATH=. python tests/test_patch.py
```

测试会验证：所有 39 条表项命中正确性、表外形状回退与原始 `torch.matmul` 逐位一致、`@` / `.matmul()` / kwargs 路由、`out=` 回退、非 BF16 / 非连续 / batched / CPU / requires_grad 回退、异常类型、重复 patch/unpatch、以及性能对比。可加 `--perf`（代表性形状）或 `--perf-all`（全部 39 条）。
