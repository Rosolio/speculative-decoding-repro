# 投机解码从零复现（Speculative Decoding Reproduction）

> 大模型技术基础课程大作业 · 复现论文提出的推理加速算法

## 组员与分工

| 姓名 | 学号 | GitHub / 提交账号 | 负责模块 | 主要提交内容 |
|---|---|---|---|---|
| 韩瑞 | 241250087 | `RuiHan-Wlyy` | 核心算法：拒绝采样验证、修正分布推导、CUDA Graphs 优化 | `specdec/core.py`、`specdec/graph.py`、`tests/test_core.py`、`tests/test_graph.py` |
| 玉单扬 | 241250083 | `NikohNikonbbl`（提交作者 `1 <1692166267@qq.com>`） | 推理引擎与验收整合：KV Cache 管理、基线/投机解码器、默认入口对齐 | `specdec/engine.py`、`tests/test_engine.py`、默认入口与复测 |
| 吴雨泽 | 241250085 | `—` | 实验体系：无损验证、分布检验、加速比测量 | `experiments/`、`results/` |
| 邢高锦 | 241250096 | `Rosolio` | 系统集成与文档：demo、README、复现脚本与仓库管理 | `demo.py`、`README.md` |

## 1. 选题背景

大语言模型采用自回归方式逐个生成 token。在 batch size 较小（如单用户对话）时，解码阶段 GPU 的算术强度极低，性能瓶颈是**显存带宽**而不是算力——每一步只能产出 1 个 token，大模型的大部分计算单元处于空闲状态。

**投机解码（Speculative Decoding）** 的思想：用一个廉价的小模型（draft model）先"猜"出 γ 个候选 token，再用大模型（target model）**一次并行前向**同时验证全部候选。由于大模型验证 γ+1 个位置的耗时与生成 1 个 token 几乎相同，只要猜中的比例足够高，就能成倍减少大模型的前向次数，同时**不改变输出分布（lossless）**。

本项目**以一篇论文为主复现对象**：

- **主复现论文**：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023. https://arxiv.org/abs/2211.17192

该算法由 Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023（https://arxiv.org/abs/2302.01318 ）在同期独立提出，两文的核心流程（draft 起草 → target 并行验证 → 接受/拒绝规则）一致，实现上为同一套算法。本项目以 Leviathan 的 Algorithm 1 为实现与验证主线，Chen 作为算法共同来源在推导处一并引用；全部代码从零实现，不调用任何现成投机解码库。

## 2. 复现目标与边界

**复现内容**

1. 逐条实现 Leviathan et al. 的 Algorithm 1：draft 起草 → target 并行验证 → 按 `min(1, p/q)` 概率接受 → 拒绝时从 `norm(max(0, p−q))` 重采样；
2. 从零实现带 KV Cache 的标准自回归解码器作为对照组；
3. 实现投机解码正确的 **KV Cache 回滚**（部分接受时裁剪缓存）；
4. 完整实验体系：贪心无损性验证、采样分布等价性检验（卡方）、加速比与接受率测量、理论公式对照。

**与原文实验设置的偏差（低算力适配）**

原论文以 T5-XL/XXL（最高 11B）在 WMT En→De 翻译任务上验证；本项目受消费级显卡 8 GB 显存限制，开发与验收在 **RTX 5060（8 GB）** 与 **RTX 4060 Laptop（8 GB）** 两张显卡上完成，改用 Qwen2.5-0.5B/1.5B 与通用英文文本，复现算法的核心性质（无损性、接受率、加速比）及论文的期望加速比公式对照，不追求复现论文的具体翻译指标。各节实验均明确标注所用显卡型号。

**明确不做**（超出低算力约束或需要额外训练）

- Medusa / EAGLE / LayerSkip 等需要训练额外头或微调模型的方法；
- 训练或预训练任何模型（本项目只做推理算法复现，模型直接使用开源预训练权重）。

## 3. 方法设计

### 3.1 算法总览

```text
输入: 已提交前缀 s, 草稿长度 γ, target 模型 p, draft 模型 q

每轮:
  1. 起草: 用 q 自回归生成 γ 个候选 x_1..x_γ,
           同时记录每步分布 q_1..q_γ = q(· | s, x_<i)
  2. 验证: 用 p 对 [pending, x_1..x_γ] 做一次并行前向,
           得到 p_1..p_{γ+1}
  3. 判定: for i = 1..γ:
             r ~ U(0,1)
             if r < min(1, p_i(x_i) / q_i(x_i)):  接受 x_i
             else: 从 norm(max(0, p_i − q_i)) 重采样得到替代 token, 结束本轮
           若全部接受: 从 p_{γ+1} 采样一个 bonus token
  4. 回滚: 把两个模型的 KV Cache 裁剪到"已提交序列长度 − 1",
           最后一个 token (pending) 留待下一轮
```

**为什么无损**：对任意 token v，它在单轮中的输出概率为

`P(v) = q(v)·min(1, p(v)/q(v)) + (1 − Σ_u q(u)·min(1, p(u)/q(u))) · norm(max(0, p−q))(v) = p(v)`

即每一轮输出的第一个 token 严格服从 target 分布；由归纳法，整条输出序列与标准解码同分布。贪心（temperature=0）时可进一步特化为确定性规则：草稿 token 等于 target argmax 才接受，否则以 target argmax 替代，输出与基线**逐 token 完全一致**。

### 3.2 KV Cache 不变式与回滚

两个模型维护相同的缓存不变式：**cache 保存已提交序列的前 `committed−1` 个 token，最后一个 token（pending）不入缓存**，留到下一轮与草稿一起前向。这样：

- target 对 `[pending, x_1..x_γ]` 的一次前向恰好产出 `p_1..p_{γ+1}`（验证与"预填下一个位置"合二为一）；
- 接受 `n` 个草稿后，把 cache 裁剪到 `committed+n` 个位置即可回滚；
- 全部接受时，draft 模型补喂最后一个被接受的草稿 token，恢复不变式。

`specdec/engine.py:crop_cache` 兼容不同 transformers 版本的 `Cache` API（`crop` 方法 / `DynamicLayer` / 旧版 `key_cache`）。

### 3.3 关键实现细节

- 温度缩放同时作用于 draft 采样与 p/q 分布（不这样做会破坏无损性）；
- 概率比值与 softmax 一律在 fp32 下计算，避免 bf16 下的数值问题；
- 贪心与采样两条路径分别实现（论文推导的采样规则在 T→0 时退化为确定性规则）。

### 3.4 代码结构

```text
.
├── specdec/
│   ├── core.py        # 数学核心：接受概率、修正分布、验证逻辑（纯张量，可单测）
│   ├── engine.py      # 推理引擎：模型加载、KV Cache、基线解码、投机解码
│   ├── graph.py        # Qwen2 单卡 CUDA Graphs 和静态 KV Cache
│   ├── metrics.py     # 理论公式：期望产出 token 数、期望加速比
│   └── utils.py       # 设备/精度/随机数工具
├── experiments/
│   ├── run_equivalence_greedy.py    # 实验一：贪心逐 token 无损性验证
│   ├── run_equivalence_sampling.py  # 实验二：首 token 分布卡方检验
│   ├── run_speedup.py               # 实验三：接受率 / 加速比 / 理论对照
│   ├── run_graph_speedup.py        # 同后端加速比和重复计时
│   ├── check_graph_correctness.py  # 贪心、首 token 采样与缓存复核
│   ├── check_precision.py          # 计算精度、输入宽度与分组对照
│   ├── check_fp32.py               # 普通引擎 FP32 分设备复核
│   └── prompts.py                   # 固定提示词集合
├── tests/
│   ├── test_core.py     # 数学性质单元测试（含 2 万轮统计检验）
│   ├── test_graph.py    # 图重放、缓存回滚及多轮采样验证
│   └── test_engine.py   # 缓存回滚、贪心等价、随机模型对照测试
├── demo.py              # 单提示词演示
├── results/             # 实验产物输出目录
├── requirements.txt
└── pyproject.toml
```

## 4. 环境依赖与运行

### 4.1 安装

```bash
# Python >= 3.10
# RTX 50 系（Blackwell，如 RTX 5060）需要 CUDA 12.8+ 的 torch 轮子：
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

设备与精度自动选择：CUDA → bf16；Apple MPS → fp16；CPU → fp32（可用 `--device` / `--dtype` 覆盖）。默认模型对（0.5B + 1.5B，bf16）峰值显存约 5–6 GB，RTX 5060（8 GB）与 RTX 4060 Laptop（8 GB）均可直接运行。

首次运行会自动从 HuggingFace 下载模型（不会入库）：

- draft：`Qwen/Qwen2.5-0.5B`，target：`Qwen/Qwen2.5-1.5B`（同族共享词表，Apache-2.0）

### 4.2 单元测试（无需下载大模型）

```bash
pytest tests/test_core.py -q           # 纯数学测试
pytest tests/test_engine.py -q         # 引擎测试（随机初始化小模型 + gpt2 词表）
pytest tests/test_engine.py -q --run-slow   # 追加真实模型对（gpt2 → gpt2-medium，FP32 关 TF32）验证
```

### 4.3 Demo

```bash
python demo.py --prompt "The capital of France is" \
    --gamma 4 --temperature 0.8 --max-new-tokens 96 --check-equivalence
```

在单卡 CUDA + Qwen2 全注意力（`--attn sdpa`）下默认启用 **CUDA Graphs**（可用 `--no-cuda-graphs` 切回动态 KV Cache）；其他设备或模型自动使用动态 KV Cache。输出两段生成文本、耗时、tokens/s、加速比与接受率，可选做贪心无损性抽查。

### 4.4 复现实验

```bash
# 实验一：贪心无损性（默认 FP32 关 TF32；8 GB 显存下自动 CPU 起草 + GPU 验证）
python -m experiments.run_equivalence_greedy --gamma 4 --max-new-tokens 64

# 实验二：分布等价性（trials 越大检验越稳）
python -m experiments.run_equivalence_sampling --trials 300

# 实验三：加速比（温度 0.8，γ=1..5，8 条提示词各生成 128 token；兼容条件满足时默认启用 CUDA Graphs）
python -m experiments.run_speedup --gammas 1 2 3 4 5 --temperature 0.8 --max-new-tokens 128
```

实验产物写入 `results/`：`equivalence_greedy.json`、`equivalence_sampling.json`、`speedup.json/md/png`。如需复现低精度差异或动态缓存消融对照，可分别传入 `--dtype bfloat16` 与 `--no-cuda-graphs`。

### 4.5 CUDA Graphs 优化版

该路径适用于单张 NVIDIA GPU 上使用 SDPA 的 Qwen2 全注意力模型，每次处理一条提示词。下列命令在 Transformers 4.57.6 和 PyTorch 2.11.0+cu128 下验证。兼容条件满足时，`demo.py` 与 `experiments/run_speedup.py` 已默认启用该路径（传 `--no-cuda-graphs` 可切回动态 KV Cache）：

```bash
python demo.py --cuda-graphs --gamma 2 --temperature 0.8 --max-new-tokens 96 --check-equivalence
python -m experiments.run_graph_speedup --gammas 1 2 3 4 5 --temperature 0.8 --max-new-tokens 128
python -m experiments.run_graph_speedup --gammas 2 --repeats 3 --temperature 0.8 --max-new-tokens 128 --out results/graph_repeat.json
python -m experiments.check_graph_correctness --gamma 2 --temperature 0.8 --trials 300 --seed 0
```

## 5. 实验结果

以下默认入口验收结果运行于 Windows、RTX 4060 Laptop GPU（8 GB）、Python 3.12.10、PyTorch 2.11.0+cu128、Transformers 4.57.6，使用 Qwen2.5-0.5B 起草、Qwen2.5-1.5B 验证。采样与测速在 CUDA 上使用 BF16、随机种子为 0；贪心无损性验证与 GPT-2 慢测试默认使用 FP32 并关闭 TF32。文末 5.4 节保留 RTX 5060（8 GB）上的动态缓存消融与跨卡对照数据。

### 5.1 单元测试与贪心解码

默认测试与慢测试均通过：`pytest tests/ -q` 为 **14 passed, 1 skipped**；`pytest tests/ -q --run-slow` 为 **15 passed**（其中 `pytest tests/test_engine.py -q --run-slow` 的 `gpt2 → gpt2-medium` FP32 关 TF32 对照为 **6 passed**）。

贪心无损性实验对 8 条固定提示词各生成 64 个 token，设 γ=4、温度为 0。仅当一条提示词的全部输出 token 一致时才计为通过。

| 运行配置 | 完全一致的提示词 | 平均草稿接受率 |
|---|---:|---:|
| 默认 FP32（自动 CPU 起草、GPU 验证，关 TF32） | **8/8** | 65.76% |
| CUDA BF16 对比（`--dtype bfloat16`） | 3/8 | 61.09%（RTX 5060） |

在默认 FP32 下 8 条提示词全部逐 token 一致（见 [equivalence_greedy.json](results/equivalence_greedy.json) 与 [equivalence_greedy_fp32.json](results/equivalence_greedy_fp32.json)）。BF16 下两张显卡（RTX 4060 与 RTX 5060）均为 3/8 一致，差异与低精度下不同前向计算形状引起的微小数值误差相符；复核同时改变了草稿设备，因此不参与测速。

`demo.py`（γ=4，温度 0.8，96 tokens，默认启用 CUDA Graphs，建图 1.30s）实测：基线 1.51s（63.5 tok/s），投机 0.94s（102.6 tok/s），**加速 1.62×**（接受率 0.84，平均每轮 4.36 token），32 token 贪心检查 **PASS**。

### 5.2 首 token 分布检验

温度为 0.8，γ=1，每条提示词各采样 300 次。按脚本的显著性水平 0.01，分别将两种方法的首 token 频数与目标模型的理论分布做卡方拟合优度检验。基线采样时将概率张量放到随机数生成器所在设备，避免将 CUDA 生成器传给 CPU 采样操作。

| 提示词 | 投机解码 p 值 | 基线 p 值 |
|---|---:|---:|
| The capital of France is | 0.4241 | 0.0905 |
| Once upon a time, in a small village by the sea, | 0.5714 | 0.6213 |
| The theory of general relativity describes how | 0.2040 | 0.1193 |

[六项检验](results/equivalence_sampling.json)均未发现显著偏差（全部 p > 0.01）。

关于覆盖范围：`γ=1` 已完整覆盖拒绝采样与修正分布重采样的核心路径；`γ > 1` 的多步验证、部分接受回滚与续写采样路径同时由以下检查覆盖：

- `tests/test_core.py`：`γ=2`、20,000 轮玩具分布统计检验（首 token 最大绝对偏差 `< 0.02`）；
- `tests/test_engine.py`：`γ=2`、400 次端到端卡方检验（覆盖拒绝采样与 KV Cache 回滚全链路）；
- `tests/test_graph.py`：`γ=3`、4 个随机种子各 32 token 续写与无缓存逐步重算逐 token 一致（覆盖全部接受、部分接受与首个拒绝）；
- [CORRECTNESS.md](CORRECTNESS.md)：RTX 5060 上 CUDA Graphs `γ=2`、300 次首 token 卡方检验在 α=0.01 下 3/3 通过。

### 5.3 默认入口加速比（CUDA Graphs，RTX 4060 Laptop 8 GB）

运行 `python -m experiments.run_speedup --gammas 1 2 3 4 5 --temperature 0.8 --max-new-tokens 128`（自动启用 `GraphDecoder`，建图耗时 1.47s，`capacity=192`，预热后计时），温度 0.8 下 8 条提示词各生成 128 个 token，基线总耗时 15.86s（64.56 tok/s）。

| γ | 接受率 α | 基线 tok/s | 投机 tok/s | 实测加速比 | 理论加速比 | 成本比 c |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 79.90% | 64.56 | 76.41 | 1.184× | 1.287× | 0.3981 |
| 2 | 74.70% | 64.56 | 82.51 | **1.278×** | **1.290×** | 0.3934 |
| 3 | 63.65% | 64.56 | 78.40 | 1.214× | 1.054× | 0.3941 |
| 4 | 58.55% | 64.56 | 75.47 | 1.169× | 0.867× | 0.3980 |
| 5 | 54.47% | 64.56 | 74.04 | 1.147× | 0.723× | 0.3918 |

启用 CUDA Graphs 后，draft 单步相对 target 并行验证的成本比 `c` 降至约 `0.395`，全部 `γ=1..5` 均实现稳定正加速。最优档 `γ=2` 单轮实测 **`1.278×`**，与论文理论公式预测的 **`1.290×`** 高度吻合。详见 [speedup.json](results/speedup.json)。

为排除单次计时波动，在 **RTX 4060 Laptop（8 GB）** 上对 `γ=2` 另做三轮交替重复计时（温度 0.8，每轮 8 条提示词 × 128 token，每种方法合计 3,072 token，建图耗时 1.33s）：三轮加速比分别为 `1.276×`、`1.268×`、`1.275×`，**均值 `1.273 ± 0.004×`**（合并吞吐量由 64.66 提升至 82.30 tok/s，平均接受率 74.70%）。原始记录见 [graph_repeat_4060.json](results/graph_repeat_4060.json)。

![加速比与接受率](results/speedup.png)

**为什么加速比低于原论文的 2–3×？**

原论文（Leviathan et al.）使用 `T5-small (60M) → T5-XXL (11B)`，目标与草稿参数量相差 **50–180 倍**，成本比 `c` 仅为小个位数百分比，因此理论与实测加速比可达 2–3×。本项目受 8 GB 显存限制采用 `Qwen2.5-0.5B → Qwen2.5-1.5B`（参数量仅差 **3 倍**），即便使用 CUDA Graphs 消除调度开销后成本比仍为 `c ≈ 0.393`。将 `α ≈ 0.747, γ = 2, c ≈ 0.393` 代入论文期望加速比公式 `(1 − α^{γ+1}) / ((1 − α)(γc + 1))`，理论上限本身约为 **`1.29×`**。因此，实测 `1.273 ± 0.004×` 已接近该模型对的理论上限，差距来自**模型规模比例**而非算法实现问题。

### 5.4 消融与跨卡对照（动态缓存基线 & RTX 5060 实测）

为定位小模型（0.5B/1.5B）在消费级显卡上的真实瓶颈，项目同时保留了动态 KV Cache 引擎与 RTX 5060（8 GB）上的对照结果。

**动态缓存基线（RTX 5060，温度 0.8，8 条提示词 × 128 token，基线 41.69 tok/s）**：

| γ | 接受率 | 投机 tok/s | 实测加速比 | 理论加速比 |
|---:|---:|---:|---:|---:|
| 1 | 78.57% | 29.48 | 0.707× | 0.839× |
| 2 | 75.07% | 32.49 | 0.779× | 0.823× |
| 3 | 61.67% | 29.42 | 0.706× | 0.547× |
| 4 | 59.55% | 29.44 | 0.706× | 0.488× |
| 5 | 47.49% | 25.14 | 0.603× | 0.360× |

普通动态缓存路径下，Python 调度与缓存回滚开销使草稿单步耗时高达目标验证的 90.5%，理论上限本身低于 1×（γ=2 实测 0.779×）。

**CUDA Graphs 同后端对照（RTX 5060，基线与投机均使用 CUDA Graphs，交替计时）**：

| γ | 基线 tok/s | 投机 tok/s | 加速比 |
|---:|---:|---:|---:|
| 1 | 81.24 | 97.65 | 1.202× |
| 2 | 81.24 | 98.81 | **1.216×** |
| 3 | 81.24 | 97.62 | 1.202× |
| 4 | 81.24 | 93.28 | 1.148× |
| 5 | 81.24 | 87.97 | 1.083× |

γ=2 时在 RTX 5060 上另做三轮复测（每种方法共 3,072 个 token），吞吐量由 80.55 提升至 96.21 tok/s，**加速比为 1.194×**（该轮建图耗时 15.79s）。详见[单轮对照](results/graph_speedup.json)、[三轮复测](results/graph_repeat.json)与[正确性复核报告](CORRECTNESS.md)。

![动态缓存与 CUDA Graphs 的同后端加速比](results/graph_speedup.png)

## 6. 仓库与复现说明

- 所有实验脚本均为可独立复现的命令入口（见第 4 节），`pytest tests/ -q --run-slow` 与 `demo.py` 默认即可通过；
- 仓库不包含任何模型权重与下载缓存（已由 `.gitignore` 排除），`results/` 仅保留实验汇总 JSON/PNG 文件；
- 全部推理与验证逻辑均为从零实现，未调用 HuggingFace `assisted_decoding` / vLLM 等现成投机解码库。

## 7. 参考资料

1. （主复现论文）Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. https://arxiv.org/abs/2211.17192
2. （同期独立提出，算法共同来源）Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. https://arxiv.org/abs/2302.01318
3. Xiaoxuan Liu et al. *SpecInfer: Accelerating Generative LLM Serving with Tree-based Speculative Inference and Verification*. 2023. https://arxiv.org/abs/2305.09781 （树形草稿扩展，未复现，作为相关工作）
4. Tianle Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. 2024. https://arxiv.org/abs/2401.10774 （需训练额外头，未复现，作为相关工作）
5. HuggingFace Transformers 文档：Assisted Generation（参考实现，本项目未调用其投机解码功能）. https://huggingface.co/docs/transformers/main/en/assisted_decoding

## 8. 开源声明与许可证

- 本项目代码以 [MIT License](LICENSE) 开源；
- 使用了开源预训练模型 [Qwen2.5-0.5B / Qwen2.5-1.5B](https://huggingface.co/Qwen)（Apache-2.0）与 [GPT-2](https://huggingface.co/openai-community/gpt2)（MIT），仅用于推理实验，权重在运行时自动下载、不入库；
- 依赖库 Transformers、PyTorch 均为 Apache-2.0 / BSD 风格许可证；
- 投机解码算法实现参考上述论文，未复制任何现有实现代码。
