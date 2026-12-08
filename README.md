# 投机解码从零复现（Speculative Decoding Reproduction）

> 大模型技术基础课程大作业 · 复现论文提出的推理加速算法

## 组员与分工

| 姓名 | 学号 | 负责模块 | 主要提交内容 |
|---|---|---|---|
| 韩瑞 | 241250087 | 核心算法：拒绝采样验证、修正分布推导 | `specdec/core.py`、`tests/test_core.py` |
| 玉单扬 | 241250083 | 推理引擎：KV Cache 管理、基线/投机解码器 | `specdec/engine.py`、`tests/test_engine.py` |
| 吴雨泽 | 241250085 | 实验体系：无损验证、分布检验、加速比测量 | `experiments/`、`results/` |
| 邢高锦 | 241250096 | 系统集成与文档：demo、README、复现脚本与仓库管理 | `demo.py`、`README.md` |

> 建议各成员用自己的 GitHub 账号提交各自负责的模块，便于在提交历史中体现分工；如需调整分工请同步修改本表。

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

原论文以 T5-XL/XXL 在 WMT En→De 翻译任务上验证；本项目在单卡 RTX 5060（Blackwell 架构，8GB 显存）的低算力约束下，改用 Qwen2.5-0.5B/1.5B 与通用英文文本，复现算法的核心性质（无损性、接受率、加速比）及论文的期望加速比公式对照，不追求复现论文的具体翻译指标。实际运行环境见第 5 节。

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
│   ├── metrics.py     # 理论公式：期望产出 token 数、期望加速比
│   └── utils.py       # 设备/精度/随机数工具
├── experiments/
│   ├── run_equivalence_greedy.py    # 实验一：贪心逐 token 无损性验证
│   ├── run_equivalence_sampling.py  # 实验二：首 token 分布卡方检验
│   ├── run_speedup.py               # 实验三：接受率 / 加速比 / 理论对照
│   └── prompts.py                   # 固定提示词集合
├── tests/
│   ├── test_core.py     # 数学性质单元测试（含 2 万轮统计检验）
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

设备与精度自动选择：CUDA → bf16；Apple MPS → fp16；CPU → fp32（可用 `--device` / `--dtype` 覆盖）。默认模型对（0.5B + 1.5B，bf16）峰值显存约 5–6GB，RTX 5060（8GB）可直接运行。

首次运行会自动从 HuggingFace 下载模型（不会入库）：

- draft：`Qwen/Qwen2.5-0.5B`，target：`Qwen/Qwen2.5-1.5B`（同族共享词表，Apache-2.0）

### 4.2 单元测试（无需下载大模型）

```bash
pytest tests/test_core.py -q           # 纯数学测试
pytest tests/test_engine.py -q         # 引擎测试（随机初始化小模型 + gpt2 词表）
pytest tests/test_engine.py -q --run-slow   # 追加真实模型对（gpt2 → gpt2-medium）验证
```

### 4.3 Demo

```bash
python demo.py --prompt "The capital of France is" \
    --gamma 4 --temperature 0.8 --max-new-tokens 96 --check-equivalence
```

输出两段生成文本、耗时、tokens/s、加速比与接受率，可选做贪心无损性抽查。

### 4.4 复现实验

```bash
# 实验一：贪心无损性
python -m experiments.run_equivalence_greedy --gamma 4 --max-new-tokens 64

# 实验二：分布等价性（trials 越大检验越稳）
python -m experiments.run_equivalence_sampling --trials 300

# 实验三：加速比（温度 0.8，γ=1..5，8 条提示词各生成 128 token）
python -m experiments.run_speedup --gammas 1 2 3 4 5 --temperature 0.8 --max-new-tokens 128
```

实验产物写入 `results/`：`equivalence_greedy.json`、`equivalence_sampling.json`、`speedup.json/md/png`。

## 5. 实验结果

> 以下为模板，运行实验后将真实数据与截图填入；建议保留 `results/speedup.png` 一并提交。

### 5.1 贪心无损性验证

| 提示词数 | 生成长度 | γ | 逐 token 一致 | 平均接受率 |
|---|---|---|---|---|
| 8 | 64 | 4 | 8/8 PASS（待运行确认） | 待填写 |

结论：待填写。

### 5.2 采样分布等价性（χ² 检验，α=0.05 水平）

| 提示词 | 投机解码 p 值 | 基线解码 p 值 | 结论 |
|---|---|---|---|
| 待填写 | 待填写 | 待填写 | 两解码器首 token 分布均与 target 分布不可区分 |

### 5.3 加速比（实测环境：NVIDIA RTX 5060 8GB，bf16；软件版本以实际运行记录为准）

| γ | 接受率 α | 基线 tok/s | 投机 tok/s | 实测加速比 | 理论加速比 |
|---|---|---|---|---|---|
| 1 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |
| 2 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |
| 3 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |
| 4 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |
| 5 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |

![加速比与接受率](results/speedup.png)

分析（待填写）：例如加速比随 γ 先升后降的原因（接受率衰减 vs 每轮验证成本上升）、实测与理论偏差分析、draft/target 规模差的影响等。

## 6. 分工与提交说明

- 主分支保持可运行：提交前跑通 `pytest tests/test_core.py tests/test_engine.py -q` 与 `demo.py`；
- 仓库不包含任何模型权重与数据集缓存（`.gitignore` 已覆盖），`results/` 只保留小型 JSON/PNG 结果文件；
- 建议各成员用自己的 GitHub 账号提交自己负责的模块与实验。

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
