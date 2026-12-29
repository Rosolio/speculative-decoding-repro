# AGENTS.md — 项目速览与复现指引

本文件面向协作成员与编码助手（AI Agent）：给出最短上手路径、命令清单、代码地图与核心不变量。
人类读者请优先看 [README.md](README.md)。

## 1. 项目是什么

从零复现投机解码（Speculative Decoding）推理加速算法，主论文为
Leviathan et al., ICML 2023（https://arxiv.org/abs/2211.17192）。
包含：纯张量数学核心、带 KV Cache 的基线/投机解码引擎、无损性与加速比实验体系。
**不训练模型，不调用现成投机解码库**（HF `generate` / vLLM 仅作为对照参考，不得用于主实验路径）。

## 2. 环境搭建（实验机：RTX 5060）

```bash
git clone <repo-url> && cd speculative-decoding-repro   # 仓库根目录名以实际为准
python3 -m venv .venv && source .venv/bin/activate

# RTX 50 系（Blackwell）必须使用 CUDA 12.8+ 的 torch 轮子
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .          # 以 editable 方式安装 specdec 包（pytest / python -m 依赖）
```

- 设备/精度自动选择：CUDA→bf16，Apple MPS→fp16，CPU→fp32；可用 `--device` / `--dtype` 覆盖。
- 模型首次运行时从 HuggingFace 自动下载（约 4–5GB）：draft=`Qwen/Qwen2.5-0.5B`，target=`Qwen/Qwen2.5-1.5B`。网络偶发 SSL 错误时重试即可。
- 不支持 sdpa 的环境会自动回退 eager；MPS 不支持 generator 时自动回退 CPU 生成随机数。

## 3. 常用命令

```bash
pytest tests/ -q                          # 全部测试（无需下载真实大模型）
pytest tests/test_engine.py -q --run-slow # 追加 gpt2 -> gpt2-medium 真实模型对验证

python demo.py --prompt "The capital of France is" \
    --gamma 4 --temperature 0.8 --max-new-tokens 96 --check-equivalence

python -m experiments.run_equivalence_greedy  --gamma 4 --max-new-tokens 64
python -m experiments.run_equivalence_sampling --trials 300
python -m experiments.run_speedup --gammas 1 2 3 4 5 --temperature 0.8 --max-new-tokens 128
```

实验产物写入 `results/`（`.gitignore` 默认忽略中间产物；最终汇总 JSON/PNG 按第 6 节约定提交），README 第 5 节按产物填写。
CPU/小模型冒烟时可用 `--draft sshleifer/tiny-gpt2 --target sshleifer/tiny-gpt2 --device cpu --dtype float32`。
默认行为说明：
- 单卡 CUDA + Qwen2（`--attn sdpa`）下 `demo.py` 与 `run_speedup.py` 自动启用 CUDA Graphs（`--no-cuda-graphs` 可切回普通动态 KV Cache 对照）。
- `run_equivalence_greedy.py` 与慢测试 `test_greedy_equivalence_real_pair` 默认使用 FP32 并关闭 TF32；8 GB 显存下贪心实验自动将 draft 放在 CPU、target 放在 GPU 以避免 OOM。

## 4. 代码地图

| 路径 | 职责 |
|---|---|
| `specdec/core.py` | 数学核心（纯 Tensor）：接受概率 `min(1,p/q)`、修正分布 `norm(max(0,p−q))`、单轮验证逻辑 |
| `specdec/engine.py` | 推理引擎：模型加载、`crop_cache` 回滚、`generate_baseline` / `generate_speculative` |
| `specdec/graph.py` | 单卡 Qwen2 CUDA Graphs 推理后端与静态 KV Cache（`GraphDecoder`） |
| `specdec/metrics.py` | 期望每轮产出 `(1-α^{γ+1})/(1-α)` 与期望加速比 |
| `specdec/utils.py` | 设备/精度/Generator/同步工具 |
| `experiments/` | 贪心无损性、分布卡方检验、加速比测量、`check_fp32.py`、`run_graph_speedup.py` 及固定提示词 |
| `tests/` | 数学性质（含 2 万轮统计检验）、缓存回滚、图重放与多轮采样、端到端分布卡方检验 |
| `CORRECTNESS.md` | CUDA Graphs 与动态缓存的精度、缓存回滚、分组重放与分布复核记录 |

## 5. 核心不变量（修改算法前必读）

1. **KV Cache 不变式**：两个模型的 cache 都只保存"已提交序列去掉最后一个 pending token"。
   verify 一次前向喂 `[pending, x_1..x_γ]` 恰好产出 `p_1..p_{γ+1}`；
   接受 n 个后 `crop_cache(cache, committed+n)`；全部接受时 draft 补喂最后一个被接受的草稿 token。
2. **温度一致性**：draft 采样、`q_dists`、`p_dists` 必须使用同一 temperature；否则无损性失效。
3. **两条路径**：`temperature<=0` 为贪心特化（argmax 相等才接受，输出与基线逐 token 一致）；
   `temperature>0` 走拒绝采样 + 修正分布。两者不可混用规则。
4. **`crop_cache` 版本差异**：transformers 4.x `crop(new_len)` 是"保留前 len"；5.x 改为 `crop(-k)` "移除 k 个"。已有兼容层，改动时不要拆掉。
5. 概率计算一律 fp32（模型 logits 先 `.float()` 再 softmax / 比值），避免 bf16 数值问题。

## 6. 仓库约定

- 模型权重、数据集、缓存在 `.gitignore` 中，禁止入库；`results/` 只提交最终 JSON/PNG 汇总。
- 提交前确保 `pytest tests/ -q` 通过、`demo.py` 可运行（主分支必须可复现）。
- commit 信息用一句中文说明动机；各成员用自己的 GitHub 账号提交各自负责的模块（见 README 分工表）。
- 填 README 第 5 节时保留可复现参数（`--gamma/--temperature/--trials` 等）。

## 7. 已知坑

- **fp 内核差异**：CUDA bf16 下不同输入形状可能产生极微小数值差，贪心等价验证若偶发不一致，先用 `--dtype float32` 或 CPU 复核，再判断是否为实现错误。
- HuggingFace 下载偶发 `SSLEOFError`：重试；或先 `huggingface-cli download` 预拉取。
- 采样模式下两条输出文本不同是正常现象——等价性体现在**分布**，不是逐 token。
- 实验二卡方检验的 `--trials` 越大越稳；GPU 上建议 ≥300。
