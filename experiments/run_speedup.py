"""实验三：加速比测量。

对每个 gamma 测量基线解码与投机解码的墙钟时间，计算接受率与加速比，
并与理论公式 (1-α^{γ+1}) / ((1-α)(γc+1)) 对照。
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import DynamicCache

from experiments.prompts import PROMPTS
from specdec.engine import generate_baseline, generate_speculative, load_pair
from specdec.metrics import expected_speedup
from specdec.utils import make_generator, sync


def timed(fn, device):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def _supports_cuda_graphs(pair) -> bool:
    if pair.device.type != "cuda" or pair.draft_model.device != pair.target_model.device:
        return False
    for m in (pair.draft_model, pair.target_model):
        cfg = m.config
        if cfg.model_type != "qwen2" or getattr(cfg, "use_sliding_window", False):
            return False
        if getattr(cfg, "_attn_implementation", None) != "sdpa":
            return False
    return True


def measure_cost_ratio(pair, gamma, prompt, n=8):
    """测量 draft 单步前向与 target 验证前向的耗时比 c。"""
    device = pair.device
    ids = pair.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    draft_cache, target_cache = DynamicCache(), DynamicCache()
    if ids.shape[1] > 1:
        pair.draft_model(input_ids=ids[:, :-1], past_key_values=draft_cache, use_cache=True)
        pair.target_model(input_ids=ids[:, :-1], past_key_values=target_cache, use_cache=True)
    pending = ids[:, -1:]

    sync(device)
    t0 = time.perf_counter()
    cur = pending
    for _ in range(n):
        out = pair.draft_model(input_ids=cur, past_key_values=draft_cache, use_cache=True)
        cur = out.logits[0, -1].argmax().view(1, 1)
    sync(device)
    t_draft = (time.perf_counter() - t0) / n

    fake = torch.randint(
        0, pair.target_model.config.vocab_size, (1, 1 + gamma), device=device
    )
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        pair.target_model(input_ids=fake, past_key_values=target_cache, use_cache=True)
    sync(device)
    t_verify = (time.perf_counter() - t0) / n
    return t_draft / t_verify


@torch.inference_mode()
def measure_cost_ratio_graph(decoder, target_vocab_size: int, gamma: int, prompt: str, n: int = 16) -> float:
    """测量 GraphDecoder 下 draft 单步与 target 并行验证的耗时比 c。"""
    device = decoder.device
    ids = decoder.tokenizer(prompt, return_tensors="pt").input_ids[0].to(device)
    if ids.numel() > 1:
        decoder._prefill(decoder.target, ids[:-1])
    decoder._prefill(decoder.draft, ids)
    pos = ids.numel() - 1
    tok = ids[-1:]

    sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        decoder.draft(tok, pos)
    sync(device)
    t_draft = (time.perf_counter() - t0) / n

    fake = torch.randint(0, target_vocab_size, (1 + gamma,), device=device)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        decoder.target(fake, pos)
    sync(device)
    t_verify = (time.perf_counter() - t0) / n
    return t_draft / t_verify


def plot_summary(summary, out_png):
    gammas = [s["gamma"] for s in summary]
    acceptance = [s["acceptance_mean"] for s in summary]
    speedup = [s["speedup"] for s in summary]
    theory = [s["theory_speedup"] for s in summary]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.bar(gammas, acceptance, width=0.5, color="#9ecae1", label="acceptance rate α")
    ax1.set_xlabel("lookahead γ")
    ax1.set_ylabel("acceptance rate")
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(gammas)

    ax2 = ax1.twinx()
    ax2.plot(gammas, speedup, "o-", color="#d62728", label="measured speedup")
    ax2.plot(gammas, theory, "s--", color="#2ca02c", label="theoretical speedup")
    ax2.set_ylabel("speedup (x)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="投机解码加速比实验")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--gammas", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="强制使用 CUDA Graphs 后端（兼容条件满足时默认启用）")
    parser.add_argument("--no-cuda-graphs", action="store_true",
                        help="禁用 CUDA Graphs，改用动态 KV Cache 引擎做对照")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    pair = load_pair(args.draft, args.target, args.device, args.dtype, args.attn)
    prompts = PROMPTS[: args.num_prompts]
    use_graphs = args.cuda_graphs or (not args.no_cuda_graphs and _supports_cuda_graphs(pair))
    backend = "cuda_graphs" if use_graphs else "dynamic_cache"
    print(f"设备: {pair.device}, 精度: {pair.dtype}, 后端: {backend}")
    print(f"draft={args.draft}  target={args.target}")
    print(f"温度={args.temperature}  生成长度={args.max_new_tokens}  提示词数={len(prompts)}\n")

    decoder = None
    if use_graphs:
        from specdec.graph import GraphDecoder

        max_prompt_len = max(len(pair.tokenizer.encode(p)) for p in prompts)
        capacity = max(192, max_prompt_len + args.max_new_tokens, max(args.gammas) + 1)
        decoder, setup_s = timed(
            lambda: GraphDecoder(pair, capacity, max(args.gammas)), pair.device
        )
        print(f"CUDA Graphs 建图耗时 {setup_s:.2f}s (capacity={capacity})\n")
        gen_device = decoder.device
        run_base = lambda p, n, g: decoder.baseline(p, n, args.temperature, g)
        run_spec = lambda p, n, gm, g: decoder.speculative(p, n, gm, args.temperature, g)
    else:
        gen_device = pair.device
        run_base = lambda p, n, g: generate_baseline(pair, p, n, args.temperature, g)
        run_spec = lambda p, n, gm, g: generate_speculative(pair, p, n, gm, args.temperature, g)

    for _ in range(args.warmup):
        run_base(prompts[0], 8, make_generator(gen_device, 0))
        for gm in args.gammas:
            run_spec(prompts[0], 8, gm, make_generator(gen_device, 0))
    print("预热完成\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 每个提示词的基线耗时（与 gamma 无关，只测一次）
    baseline_times = {}
    for prompt in prompts:
        gen = make_generator(gen_device, args.seed)
        _, t = timed(lambda: run_base(prompt, args.max_new_tokens, gen), gen_device)
        baseline_times[prompt] = t
    baseline_total = sum(baseline_times.values())
    base_tok_s = len(prompts) * args.max_new_tokens / baseline_total
    print(f"基线: 总耗时 {baseline_total:.2f}s, {base_tok_s:.1f} tok/s\n")

    per_run = []
    summary = []
    for gamma in args.gammas:
        print(f"--- gamma={gamma} ---")
        if decoder is not None:
            cost_ratio = measure_cost_ratio_graph(
                decoder, pair.target_model.config.vocab_size, gamma, prompts[0]
            )
        else:
            cost_ratio = measure_cost_ratio(pair, gamma, prompts[0])
        spec_total = 0.0
        acc_rates = []
        for prompt in prompts:
            gen = make_generator(gen_device, args.seed)
            (tokens, stats), t = timed(
                lambda: run_spec(prompt, args.max_new_tokens, gamma, gen), gen_device
            )
            spec_total += t
            acc = stats.acceptance_rate
            acc_rates.append(acc)
            per_run.append(
                {
                    "gamma": gamma,
                    "prompt": prompt,
                    "baseline_time": round(baseline_times[prompt], 3),
                    "speculative_time": round(t, 3),
                    "speedup": round(baseline_times[prompt] / t, 3),
                    "acceptance_rate": round(acc, 4),
                }
            )
            print(f"  {baseline_times[prompt] / t:5.2f}x  α={acc:.2f}  {prompt[:40]}")

        speedup = baseline_total / spec_total
        spec_tok_s = len(prompts) * args.max_new_tokens / spec_total
        alpha_mean = statistics.mean(acc_rates)
        theory = expected_speedup(alpha_mean, gamma, cost_ratio)
        summary.append(
            {
                "gamma": gamma,
                "acceptance_mean": round(alpha_mean, 4),
                "baseline_tok_s": round(base_tok_s, 2),
                "speculative_tok_s": round(spec_tok_s, 2),
                "speedup": round(speedup, 3),
                "theory_speedup": round(theory, 3),
                "cost_ratio": round(cost_ratio, 4),
            }
        )
        print(
            f"  汇总: 加速 {speedup:.2f}x（理论 {theory:.2f}x）, "
            f"平均接受率 {alpha_mean:.2f}, 成本比 c={cost_ratio:.3f}\n"
        )

    (out_dir / "speedup.json").write_text(
        json.dumps(
            {
                "config": {
                    "draft": args.draft,
                    "target": args.target,
                    "temperature": args.temperature,
                    "max_new_tokens": args.max_new_tokens,
                    "device": str(pair.device),
                    "dtype": str(pair.dtype),
                    "backend": backend,
                },
                "per_run": per_run,
                "summary": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "| γ | 接受率 α | 基线 tok/s | 投机 tok/s | 实测加速比 | 理论加速比 |",
        "|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['gamma']} | {s['acceptance_mean']:.2f} | {s['baseline_tok_s']:.1f} "
            f"| {s['speculative_tok_s']:.1f} | {s['speedup']:.2f}x | {s['theory_speedup']:.2f}x |"
        )
    table = "\n".join(lines)
    (out_dir / "speedup.md").write_text(table + "\n", encoding="utf-8")
    plot_summary(summary, out_dir / "speedup.png")

    print(table)
    print(f"\n结果已保存到 {out_dir}/speedup.json / speedup.md / speedup.png")


if __name__ == "__main__":
    main()
