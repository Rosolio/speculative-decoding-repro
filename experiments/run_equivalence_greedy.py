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
from specdec.utils import resolve_device, resolve_dtype

_engine_load_pair = load_pair


def _load_pair_for_greedy(draft: str, target: str, device: str, dtype: str, attn: str):
    """贪心验证加载逻辑：CUDA+FP32 显存不足时自动将 draft 放在 CPU、target 放在 GPU。"""
    if load_pair is not _engine_load_pair:
        return load_pair(draft, target, device, dtype, attn)

    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    if dev.type == "cuda" and dt == torch.float32:
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        if free_bytes >= 12 * 1024**3:
            return load_pair(draft, target, device, dtype, attn)

        pair = _engine_load_pair(draft, target, "cpu", "bfloat16", attn)
        needed = sum(
            p.numel() * 4
            for m in (pair.draft_model, pair.target_model)
            for p in m.parameters()
        )
        if needed * 1.25 < free_bytes:
            pair.device = dev
            pair.dtype = torch.float32
            pair.draft_model.to(device=dev, dtype=torch.float32)
            pair.target_model.to(device=dev, dtype=torch.float32)
            return pair

        # 显存不足以同时放下两份 FP32 模型（如 8GB 显卡运行 Qwen2.5-0.5B/1.5B）：
        # draft 放 CPU、target 放 GPU，保持严格 FP32 且不触发 OOM。
        pair.device = dev if dev.index is not None else torch.device("cuda:0")
        pair.dtype = torch.float32
        pair.target_model.to(device=pair.device, dtype=torch.float32)
        pair.draft_model.to(dtype=torch.float32)

        def move_inputs(module, args, kwargs):
            kwargs["input_ids"] = kwargs["input_ids"].cpu()
            return args, kwargs

        def move_logits(module, args, out):
            out.logits = out.logits.to(pair.device)
            return out

        pair.draft_model.register_forward_pre_hook(move_inputs, with_kwargs=True)
        pair.draft_model.register_forward_hook(move_logits)
        print(
            f"显存可用 {free_bytes / 1024**3:.1f} GB，启用 FP32 分设备验证："
            f"draft=cpu, target={pair.device}"
        )
        return pair

    return load_pair(draft, target, device, dtype, attn)


def main() -> None:
    parser = argparse.ArgumentParser(description="贪心无损性验证")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--num-prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--out", default="results/equivalence_greedy.json")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    dt = resolve_dtype(args.dtype, dev)
    disable_tf32 = dev.type == "cuda" and dt == torch.float32
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if disable_tf32 else None
    if disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        pair = _load_pair_for_greedy(args.draft, args.target, args.device, args.dtype, args.attn)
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
        out_path.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n结果已保存到 {out_path}")
        if all_ok:
            print(f"全部 {len(rows)} 条提示词逐 token 一致，无损性验证通过。")
        else:
            print("存在不一致输出，请检查算法实现或尝试 --dtype float32 排除浮点内核差异。")
            sys.exit(1)
    finally:
        if disable_tf32 and prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


if __name__ == "__main__":
    main()
