"""Warm steady-state paired measurements for GraphDecoder, including prompt prefill."""
import argparse
import json
import time
from pathlib import Path

import torch

from experiments.prompts import PROMPTS
from specdec.engine import load_pair
from specdec.graph import GraphDecoder


@torch.inference_mode()
def check_outputs(pair, decoder, prompts, gamma, temperature, seed, trials):
    from experiments.run_equivalence_sampling import chi_square_test

    greedy, sampling = [], []
    for prompt in prompts:
        baseline = decoder.baseline(prompt, 64)
        spec, _ = decoder.speculative(prompt, 64, gamma)
        mismatch = (baseline != spec).nonzero().flatten()
        greedy.append(dict(prompt=prompt, match=not mismatch.numel(),
                           first_difference=int(mismatch[0]) + 1 if mismatch.numel() else None))
    print("Greedy matches:", sum(x["match"] for x in greedy), "/", len(greedy), flush=True)
    for prompt in prompts[:3]:
        ids = pair.tokenizer(prompt, return_tensors="pt").input_ids.to(decoder.device)
        logits = pair.target_model(input_ids=ids).logits[0, -1].float()
        probs = torch.softmax(logits / temperature, dim=-1)
        baseline, spec = [], []
        for i in range(trials):
            rng = torch.Generator(device=decoder.device).manual_seed(seed + i)
            baseline.append(int(decoder.baseline(prompt, 1, temperature, rng)[0]))
            rng.manual_seed(seed + trials + i)
            # Request a full draft, even though only the first token is scored.
            tokens, _ = decoder.speculative(prompt, gamma, gamma, temperature, rng)
            spec.append(int(tokens[0]))
        row = chi_square_test(probs, spec, baseline, trials)
        print(prompt, row, flush=True)
        sampling.append(dict(prompt=prompt, **row))
    return dict(gamma=gamma, greedy_tokens=64, greedy=greedy,
                trials=trials, sampling=sampling)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--gammas", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--check-gamma", type=int, help="After timing, run greedy and first-token checks")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--out", default="results/graph_speedup.json")
    args = parser.parse_args()
    if min(args.gammas) < 1 or not 1 <= args.num_prompts <= len(PROMPTS) or args.repeats < 1:
        parser.error("Check gamma, prompt count and repeats")
    if len(set(args.gammas)) != len(args.gammas) or args.max_new_tokens < 1:
        parser.error("Use unique gamma values and positive output length")
    if args.check_gamma is not None and (args.check_gamma not in args.gammas
            or args.temperature <= 0 or args.trials <= 0):
        parser.error("Checks require a measured gamma, positive temperature and trials")
    pair = load_pair(args.draft, args.target, device="cuda")
    prompts = PROMPTS[:args.num_prompts]
    count = args.max_new_tokens
    capacity = max(192, count + max(len(pair.tokenizer.encode(p)) for p in prompts))
    decoder, capture = timed(lambda: GraphDecoder(pair, capacity, max(args.gammas)))
    print(f"Graph setup {capture:.2f}s; capacity={capacity}", flush=True)

    def run(prompt, gamma):
        rng = torch.Generator(device=decoder.device).manual_seed(args.seed)
        if gamma == 0:
            return decoder.baseline(prompt, count, args.temperature, rng), None
        return decoder.speculative(prompt, count, gamma, args.temperature, rng)

    methods = [0, *args.gammas]
    for g in methods:
        run(prompts[0], g)
    rows = []
    for r in range(args.repeats):
        for i, prompt in enumerate(prompts):
            shift = (i + r) % len(methods)
            for g in methods[shift:] + methods[:shift]:
                (tokens, stats), elapsed = timed(lambda: run(prompt, g))
                assert tokens.numel() == count
                rows.append(dict(repeat=r, prompt=prompt, gamma=g, seconds=elapsed,
                                 stats=vars(stats) if stats else None))
            print(f"repeat={r+1} prompt={i+1} " + " ".join(
                f"g{v['gamma']}={count/v['seconds']:.1f}" for v in rows[-len(methods):]
            ), flush=True)
    summary = []
    for g in methods:
        samples = [v for v in rows if v["gamma"] == g]
        secs = sum(v["seconds"] for v in samples)
        if not g:
            base = secs
        acc = (sum(v["stats"]["accepted"] / v["stats"]["drafted"]
                   for v in samples) / len(samples)) if g else None
        entry = dict(gamma=g, tok_s=count * len(samples) / secs, speedup=base / secs,
                     seconds=secs, acceptance_mean=acc)
        print(entry)
        summary.append(entry)
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    report = dict(config=vars(args), device=torch.cuda.get_device_name(),
        dtype=str(pair.dtype), torch=torch.__version__, capacity=capacity,
        graph_setup_s=capture, summary=summary, per_run=rows)
    out.write_text(json.dumps(report, indent=2), encoding="utf8")
    if args.check_gamma is not None:
        report["checks"] = check_outputs(pair, decoder, prompts, args.check_gamma,
                                         args.temperature, args.seed, args.trials)
        out.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
