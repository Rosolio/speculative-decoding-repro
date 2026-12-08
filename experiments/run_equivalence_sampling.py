"""实验二：温度采样下投机解码与基线解码的分布等价性检验。

理论保证：单轮投机解码输出的第一个 token 的分布严格等于 target 分布 p_1。
本脚本对每个提示词分别用两种解码器采样 M 次，对第一个 token 的
经验分布做卡方拟合优度检验（top-k 合并尾部）。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from scipy.stats import chisquare
from transformers import DynamicCache

from experiments.prompts import PROMPTS
from specdec.engine import generate_speculative, load_pair
from specdec.utils import make_generator


def sample_baseline_first_token(pair, prompt, temperature, trials, seed):
    """基线解码：从 p_1 直接独立采样 M 个第一个 token。"""
    ids = pair.tokenizer(prompt, return_tensors="pt").input_ids.to(pair.device)
    out = pair.target_model(input_ids=ids, past_key_values=DynamicCache(), use_cache=True)
    logits = out.logits[0, -1].float()
    probs = torch.softmax(logits / temperature, dim=-1)
    gen = make_generator(pair.device, seed)
    if gen.device == probs.device:
        samples = torch.multinomial(probs.unsqueeze(0), trials, replacement=True, generator=gen)
    else:
        samples = torch.multinomial(probs.cpu().unsqueeze(0), trials, replacement=True, generator=gen)
    return samples[0].tolist(), probs


def sample_speculative_first_token(pair, prompt, temperature, trials, seed, gamma=1):
    """投机解码：每轮跑一次完整的起草-验证，只取第一个输出 token。"""
    tokens = []
    for i in range(trials):
        gen = make_generator(pair.device, seed + i)
        out, _ = generate_speculative(
            pair, prompt, max_new_tokens=1, gamma=gamma, temperature=temperature, generator=gen
        )
        tokens.append(int(out[0]))
    return tokens


def chi_square_test(probs, spec_samples, baseline_samples, trials, top_k=15):
    """对两种解码器的首 token 经验分布做卡方拟合优度检验（spec vs baseline 期望）。"""
    # 以 baseline 的经验分布作为观测一方的数字基准：这里检验 spec 的分布是否与 p 一致
    # 为避免理论分布噪声，直接用 p（target 精确分布）作为期望频率
    probs_sorted, idx_sorted = torch.sort(probs, descending=True)
    keep = min(top_k, len(idx_sorted))
    bins = idx_sorted[:keep].tolist()
    # 保证每个分箱期望频数 >= 5，否则并入尾部
    while keep > 1 and float(probs_sorted[keep - 1]) * trials < 5.0:
        keep -= 1
        bins = idx_sorted[:keep].tolist()

    bin_index = {tok: i for i, tok in enumerate(bins)}
    n_bins = keep + 1  # 最后一个为尾部

    def to_counts(samples):
        counts = [0] * n_bins
        for tok in samples:
            counts[bin_index.get(tok, keep)] += 1
        return counts

    expected = [float(probs[tok]) * trials for tok in bins]
    tail_mass = max(0.0, 1.0 - sum(float(probs[tok]) for tok in bins))
    expected.append(tail_mass * trials)

    obs_spec = to_counts(spec_samples)
    exp_sum = sum(expected)
    obs_sum = sum(obs_spec)
    f_exp = [e * obs_sum / exp_sum for e in expected]
    stat, p_value = chisquare(obs_spec, f_exp)

    obs_base = to_counts(baseline_samples)
    stat_base, p_value_base = chisquare(obs_base, f_exp)

    return {
        "bins": len(f_exp),
        "chi2_spec_vs_target": round(float(stat), 3),
        "p_value_spec_vs_target": round(float(p_value), 4),
        "chi2_baseline_vs_target": round(float(stat_base), 3),
        "p_value_baseline_vs_target": round(float(p_value_base), 4),
        "pass": bool(p_value > 0.01 and p_value_base > 0.01),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="采样模式分布等价性检验")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--trials", type=int, default=300, help="每个提示词的采样次数")
    parser.add_argument("--num-prompts", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/equivalence_sampling.json")
    args = parser.parse_args()

    pair = load_pair(args.draft, args.target, args.device, args.dtype, args.attn)
    print(f"设备: {pair.device}, 精度: {pair.dtype}, 温度: {args.temperature}, 每提示词 {args.trials} 次采样\n")

    rows = []
    all_pass = True
    for prompt in PROMPTS[: args.num_prompts]:
        base_samples, probs = sample_baseline_first_token(
            pair, prompt, args.temperature, args.trials, args.seed
        )
        print(f"投机解码采样中（{prompt[:40]}...）", flush=True)
        spec_samples = sample_speculative_first_token(
            pair, prompt, args.temperature, args.trials, args.seed
        )
        result = chi_square_test(probs, spec_samples, base_samples, args.trials)
        all_pass &= result["pass"]
        rows.append({"prompt": prompt, **result})
        mark = "PASS" if result["pass"] else "FAIL"
        print(
            f"[{mark}] 投机 p={result['p_value_spec_vs_target']}  "
            f"基线 p={result['p_value_baseline_vs_target']}  ({prompt[:40]})"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\n结果已保存到 {out_path}")
    if all_pass:
        print("两种解码器的首 token 分布均与 target 分布一致（p > 0.01）。")
    else:
        print("存在分布不一致（p <= 0.01），可增大 --trials 或检查实现。")


if __name__ == "__main__":
    main()
