"""实验一：贪心模式下的逐 token 无损性验证。

投机解码在 temperature=0 时必须与基线解码输出完全一致。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from experiments.prompts import PROMPTS
from specdec.engine import generate_baseline, generate_speculative, load_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="贪心无损性验证")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--out", default="results/equivalence_greedy.json")
    args = parser.parse_args()

    pair = load_pair(args.draft, args.target, args.device, args.dtype, args.attn)
    print(f"设备: {pair.device}, 精度: {pair.dtype}")
    print(f"draft={args.draft}  target={args.target}  gamma={args.gamma}\n")

    rows = []
    all_ok = True
    for prompt in PROMPTS[: args.num_prompts]:
        base = generate_baseline(pair, prompt, args.max_new_tokens, temperature=0.0)
        spec, stats = generate_speculative(
            pair, prompt, args.max_new_tokens, gamma=args.gamma, temperature=0.0
        )
        ok = torch.equal(base, spec)
        all_ok &= ok
        rows.append(
            {
                "prompt": prompt,
                "match": ok,
                "accepted": stats.accepted,
                "drafted": stats.drafted,
                "acceptance_rate": round(stats.acceptance_rate, 4),
                "rounds": stats.rounds,
            }
        )
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] α={stats.acceptance_rate:.2f}  {prompt[:50]}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\n结果已保存到 {out_path}")
    if all_ok:
        print(f"全部 {len(rows)} 条提示词逐 token 一致，无损性验证通过。")
    else:
        print("存在不一致输出，请检查算法实现或尝试 --dtype float32 排除浮点内核差异。")
        sys.exit(1)


if __name__ == "__main__":
    main()
