"""Check CUDA graph decoding independently of benchmark timings. Save partial results."""
import argparse
import json
from pathlib import Path

import torch
import transformers

from experiments.prompts import PROMPTS
from experiments.run_equivalence_sampling import chi_square_test
from specdec.engine import generate_baseline, load_pair
from specdec.graph import GraphDecoder


def compare(a, b):
    assert a.shape == b.shape
    diff = (a != b).nonzero().flatten()
    if not len(diff):
        return {"match": True}
    i = int(diff[0])
    return dict(match=False, position=i+1, left=int(a[i]), right=int(b[i]))


@torch.inference_mode()
def rollback(decoder, forward):
    # Compare different stale suffixes with a fresh, clean run of the same shapes.
    ids = decoder._ids(PROMPTS[1], 16)
    rows = []
    for width in (1, 2):
        prefix = ids[:4]
        suffix = ids[4:4+width]
        decoder._prefill(forward, prefix)
        forward(ids[6:8], 4)
        forward(ids[8:10], 6)
        replay = forward(suffix, 4).clone()
        forward.cache.reset()
        decoder._prefill(forward, prefix)
        clean = forward(suffix, 4).clone()
        assert torch.isfinite(clean).all() and torch.isfinite(replay).all()
        rows.append(dict(width=width, exact=torch.equal(replay, clean),
                         max_error=(replay-clean).abs().max().item()))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=int, default=2)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--out", type=Path, default=Path("results/graph_check.json"))
    args = parser.parse_args()
    if args.gamma < 1 or args.trials < 1 or args.temperature <= 0:
        parser.error("Expected positive gamma, trials, temperature")
    pair = load_pair("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", device="cuda")
    dec = GraphDecoder(pair, 192, args.gamma)
    report = dict(device=torch.cuda.get_device_name(), dtype=str(pair.dtype),
                  draft=pair.draft_name, target=pair.target_name, torch=torch.__version__,
                  transformers=transformers.__version__, gamma=args.gamma, seed=args.seed,
                  trials=args.trials, temperature=args.temperature, greedy_tokens=64,
                  greedy=[], sampling=[], complete=False)

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        tmp.replace(args.out)

    report["rollback"] = {"draft": rollback(dec, dec.draft), "target": rollback(dec, dec.target)}
    print(report["rollback"], flush=True)
    save()
    for i, prompt in enumerate(PROMPTS):
        base = dec.baseline(prompt, 64)
        spec, stats = dec.speculative(prompt, 64, args.gamma)
        reference = generate_baseline(pair, prompt, 64)
        assert len(base) == len(spec) == len(reference) == 64
        row = dict(prompt=prompt, graph_base_vs_spec=compare(base, spec),
                   eager_base_vs_graph_base=compare(reference, base),
                   eager_base_vs_graph_spec=compare(reference, spec), stats=vars(stats))
        report["greedy"].append(row)
        print(i+1, row, flush=True)
        save()
    for prompt in PROMPTS[:3]:
        ids = pair.tokenizer(prompt, return_tensors="pt").input_ids.to(dec.device)
        logits = pair.target_model(input_ids=ids).logits[0, -1].float()
        probs = torch.softmax(logits / args.temperature, dim=-1)
        baseline, spec = [], []
        for i in range(args.trials):
            rng = torch.Generator(device=dec.device).manual_seed(args.seed+i)
            baseline.append(int(dec.baseline(prompt, 1, args.temperature, rng)[0]))
            rng.manual_seed(args.seed + args.trials + i)
            tokens, _ = dec.speculative(prompt, args.gamma, args.gamma, args.temperature, rng)
            spec.append(int(tokens[0]))
        result = chi_square_test(probs, spec, baseline, args.trials)
        print(prompt, result, flush=True)
        report["sampling"].append(dict(prompt=prompt, **result))
        save()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
