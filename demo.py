"""单提示词演示：对比标准自回归解码与投机解码。

示例:
    python demo.py --prompt "The capital of France is" --gamma 4 --temperature 0.8
"""

import argparse
import time
from functools import partial

import torch

from specdec.engine import generate_baseline, generate_speculative, load_pair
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


def main() -> None:
    parser = argparse.ArgumentParser(description="投机解码演示")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="Qwen2 单卡推理，使用静态 KV 缓存和 CUDA Graphs（兼容条件满足时默认启用）")
    parser.add_argument("--no-cuda-graphs", action="store_true",
                        help="禁用 CUDA Graphs，强制使用普通动态 KV Cache 引擎")
    parser.add_argument(
        "--check-equivalence",
        action="store_true",
        help="额外做一次贪心模式下的逐 token 无损性对比",
    )
    args = parser.parse_args()

    pair = load_pair(args.draft, args.target, args.device, args.dtype, args.attn)
    print(f"设备: {pair.device}, 精度: {pair.dtype}")
    print(f"draft={args.draft}\ntarget={args.target}\n")

    use_graphs = args.cuda_graphs or (not args.no_cuda_graphs and _supports_cuda_graphs(pair))
    if use_graphs:
        from specdec.graph import GraphDecoder

        prompt_len = len(pair.tokenizer.encode(args.prompt))
        capacity = max(192, prompt_len + max(32, args.max_new_tokens), args.gamma + 1)
        decoder, setup = timed(lambda: GraphDecoder(pair, capacity, args.gamma), pair.device)
        baseline = decoder.baseline
        speculative = decoder.speculative
        print(f"后端: CUDA Graphs（建图与初始化耗时 {setup:.2f}s，以下计时不含建图和预热）")
        baseline(args.prompt, 8, args.temperature, make_generator(pair.device, args.seed))
        speculative(args.prompt, 8, args.gamma, args.temperature, make_generator(pair.device, args.seed))
    else:
        print("后端: 动态 KV Cache")
        baseline = partial(generate_baseline, pair)
        speculative = partial(generate_speculative, pair)

    base_gen = make_generator(pair.device, args.seed)
    spec_gen = make_generator(pair.device, args.seed)
    (base_tokens, base_t) = timed(
        lambda: baseline(
            args.prompt, args.max_new_tokens, args.temperature, base_gen
        ),
        pair.device,
    )
    (spec_tokens, stats), spec_t = timed(
        lambda: speculative(
            args.prompt, args.max_new_tokens, args.gamma, args.temperature, spec_gen
        ),
        pair.device,
    )

    n = args.max_new_tokens
    print("=" * 70)
    print(f"提示词: {args.prompt}")
    print("-" * 70)
    print("[基线解码]\n" + pair.tokenizer.decode(base_tokens, skip_special_tokens=True))
    print("-" * 70)
    print("[投机解码]\n" + pair.tokenizer.decode(spec_tokens, skip_special_tokens=True))
    print("=" * 70)
    print(f"基线:   {base_t:.2f}s  ({n / base_t:.1f} tok/s)")
    print(
        f"投机:   {spec_t:.2f}s  ({n / spec_t:.1f} tok/s)  "
        f"加速 {base_t / spec_t:.2f}x  "
        f"接受率 {stats.acceptance_rate:.2f}  "
        f"平均每轮 {n / max(stats.rounds, 1):.2f} token"
    )
    if args.temperature > 0:
        print("注：采样模式下两条输出文本不同属正常现象，二者分布等价。")

    if args.check_equivalence:
        print("-" * 70)
        base_g = baseline(args.prompt, 32, temperature=0.0)
        spec_g, _ = speculative(
            args.prompt, 32, gamma=args.gamma, temperature=0.0
        )
        ok = torch.equal(base_g, spec_g)
        print(f"贪心无损性检查（32 token）: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
