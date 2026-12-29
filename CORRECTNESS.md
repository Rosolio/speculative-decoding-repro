# CUDA Graphs 投机解码正确性复核

**结论**　γ=2 的 BF16 版本在 8 条提示词中有 4 条与同后端基线逐 token 一致。FP32 分设备对照为 8/8。预先设定显著性水平 0.01 时，3 条提示词的首 token 检验都未发现显著偏差。现有证据不能支持“BF16 下始终逐 token 无损”或“整个序列分布已证明相同”。

环境为 RTX 5060 8 GB、PyTorch 2.11.0+cu128、Transformers 4.57.6。Qwen2.5-0.5B 起草，Qwen2.5-1.5B 验证，SDPA，单请求，静态缓存容量 192。检查使用独立脚本，不更改被测解码器。

## 贪心输出

使用仓库的 8 条固定提示词，每条生成 64 个 token。下表按提示词编号列出两次独立 BF16 检查都复现的首次分歧，位置从 1 开始计。其余 4 条完全一致。

| 编号 | 提示词开头 | 分歧位置 | CUDA Graphs 基线 token ID | CUDA Graphs 投机 token ID | 基线前两名 logit 差 |
|---:|---|---:|---:|---:|---:|
| 2 | Once upon a time | 37 | 511 | 11 | 0.125 |
| 3 | The theory of general relativity | 3 | 11 | 13 | 0 |
| 5 | Machine learning models | 52 | 576 | 1096 | 0 |
| 6 | In a surprising discovery | 43 | 17280 | 12460 | 0.125 |

普通动态缓存基线和 CUDA Graphs 基线也只有 4/8 条完全一致。固定基线前缀与已有缓存，仅把最后一次前向从 1 个位置改为 3 个位置，4 个分歧点的首选 token 均不变。仅最后一步的宽度差异无法解释所有分歧。见 [主检查](results/graph_check.json) 和 [输入宽度对照](results/check_width.json)。

[FP32 对照](results/check_fp32.json)关闭 TF32。目标模型在 GPU 上使用 CUDA Graphs，草稿模型受显存限制在 CPU 上使用相同静态缓存和掩码逻辑。两条路径 512/512 个 token 一致。精度和草稿设备同时变化，不能仅凭此结果认定唯一原因。

## 缓存与分组对照

- 草稿、目标模型各检查两种写入宽度。用旧值占据后续缓存槽后回到同一位置重算，和清空缓存后重算相比，4 次 logits 最大绝对误差均为 0。
- 清空缓存，仅保留已提交的 token，按照原来的前向分组重放，用填充值替换 133 个未使用位置。目标模型在全部 512 个位置复现了投机解码结果，未见被拒草稿污染的迹象。
- 保持相同的提示词预填充和已提交历史，改为每次计算一个 token，512 个位置有 7 个首选 token 变化。这里每步都强制使用相同历史，避免自由生成时首个差异引发连锁变化。结果表明 BF16 对分组敏感，无法据此排除其他误差来源。见 [分组重放](results/check_replay.json)。

## 采样检查

温度 0.8，γ=2。每条提示词对每种方法独立抽样 300 次。基线种子 0–299，投机种子 300–599。两组各自与目标模型直接前向的首 token 分箱概率进行卡方拟合优度检验。

| 提示词编号 | 分箱数 | CUDA Graphs 基线 p 值 | CUDA Graphs 投机 p 值 |
|---:|---:|---:|---:|
| 1 | 13 | 0.4707 | 0.3654 |
| 2 | 4 | 0.2573 | 0.3169 |
| 3 | 9 | 0.1026 | 0.0317 |

按脚本预设的 0.01 阈值，六项检验均未拒绝原假设。若使用未经多重比较校正的 0.05 阈值，第 3 条投机结果会达到显著水平。检验仅涉及首 token 的分箱频数，不等同于整个输出序列的分布验证。

## 测试与复现

默认套件 14 项通过、1 项慢测试跳过。启用慢测试后，**15 项全部通过**（`pytest tests/ -q --run-slow` 为 `15 passed`；`pytest tests/test_engine.py -q --run-slow` 为 `6 passed`）。历史版本中 `test_greedy_equivalence_real_pair` 默认在 CUDA BF16 下运行 GPT-2 → GPT-2 Medium 贪心对照，第一条提示词曾从第 7 个 token 出现分歧；[同卡 FP32 对照](results/check_gpt2.json)两条均通过，因此现已将该慢测试改为显式 `dtype="float32"` 并关闭 TF32，避免低精度舍入差异导致误报。新增的小型随机 Qwen2 测试对照了无缓存逐步重算与 CUDA Graphs，4 个种子各生成 32 个 token，输出全部一致，覆盖全部接受、部分接受和首个拒绝。该对照复用了同一采样函数，主要检查缓存与验证逻辑。

在仓库根目录，使用已安装依赖的 Python 运行下列命令。逐条运行，避免多个模型进程争用显存。

```powershell
python -m pytest tests/ -q
python -m pytest tests/ -q --run-slow
python -m experiments.check_graph_correctness --gamma 2 --temperature 0.8 --trials 300 --seed 0
python -m experiments.check_precision width
python -m experiments.check_precision replay
python -m experiments.check_precision fp32
python -m experiments.check_precision gpt2
```
