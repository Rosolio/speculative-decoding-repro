"""Diagnostic controls for greedy decoding. No timing or changes to the decoder."""
import argparse
import json
from pathlib import Path

import torch

from experiments.check_graph_correctness import compare
from experiments.prompts import PROMPTS
from specdec.engine import load_pair, generate_baseline, generate_speculative
from specdec.graph import GraphDecoder, _Forward


class _CPUForward(_Forward):
    """Same static positions and mask as graph replay, evaluated on CPU."""
    def __call__(self, tokens, offset):
        ids = tokens.cpu().reshape(1, -1)
        pos = self.slots[offset:offset + ids.numel()]
        return self._call(ids, pos).to(tokens.device)


class _SplitCheck(GraphDecoder):
    """For 8 GB cards, keep the target on CUDA and run the FP32 draft on CPU."""
    def __init__(self, pair):
        self.device = pair.target_model.device
        self.tokenizer = pair.tokenizer
        self.capacity, self.block, self.max_gamma = 192, 16, 2
        self.draft = _CPUForward(pair.draft_model, self.capacity)
        self.target = _Forward(pair.target_model, self.capacity)
        for width in (1, 2, 3, self.block):
            self.target.prepare(width)


def replay_without_rejected_tokens(dec, prompt):
    """Retain the schedule, discard all draft IDs and recompute from committed tokens."""
    ids = dec._ids(prompt, 64)
    start = len(ids) - 1
    assert 0 < start <= dec.block
    target = dec.target
    calls = []

    def record(tokens, offset):
        calls.append((offset, tokens.numel()))
        return target(tokens, offset)

    dec.target = record
    try:
        spec, stats = dec.speculative(prompt, 64, 2)
    finally:
        dec.target = target
    assert calls.pop(0) == (0, dec.block)
    assert len(calls) == stats.rounds and calls[0][0] == start
    history = torch.cat((ids, spec.to(dec.device)))
    target.cache.reset()
    dec._prefill(target, ids[:-1])
    replay = []
    discarded = 0
    for i, (offset, width) in enumerate(calls):
        end = calls[i+1][0] if i+1 < len(calls) else start+64
        assert 1 <= end-offset <= width
        padding = width - (end-offset)
        discarded += padding
        clean = torch.nn.functional.pad(history[offset:end], (0, padding))
        replay.append(target(clean, offset)[:end-offset].argmax(-1))
    matched = compare(spec, torch.cat(replay).cpu())

    # Change only the grouping of committed tokens, never the prompt or history.
    target.cache.reset()
    dec._prefill(target, ids[:-1])
    serial = torch.stack([target(history[k:k+1], k)[0].argmax()
                          for k in range(start, start+64)]).cpu()
    return dict(prompt=prompt, padded_slots=discarded, grouped_replay=matched,
                grouped_vs_serial=compare(spec, serial),
                serial_mismatch_count=int((serial != spec).sum()))


def width_probe(dec, prompt, base, position):
    # Replay exactly the baseline prefix. Vary ONLY the current forward width.
    ids = dec._ids(prompt, len(base))
    prefix = base[:position-1].to(dec.device)
    if not prefix.numel():
        raise ValueError("This control requires at least one generated token")
    dec._prefill(dec.target, ids)
    for i in range(len(prefix)-1):
        dec.target(prefix[i:i+1], ids.numel()+i)
    last = prefix[-1:]
    pos = ids.numel() + prefix.numel() - 1
    row = {}
    for width in (1, 3):
        padded = torch.nn.functional.pad(last, (0, width-1))
        logits = dec.target(padded, pos)[0]
        best = int(logits.argmax())
        top = logits.topk(2).values
        row[str(width)] = dict(token=best, margin=float(top[0]-top[1]))
    assert row["1"]["token"] == int(base[position-1])
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["gpt2", "width", "fp32", "replay"])
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(mode=args.mode, complete=False, rows=[])
    path = Path(f"results/check_{args.mode}.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
        tmp.replace(path)

    if args.mode == "gpt2":
        pair = load_pair("gpt2", "gpt2-medium", "cuda", "float32", "eager")
        for prompt in [PROMPTS[0], PROMPTS[4]]:
            base = generate_baseline(pair, prompt, 32)
            spec, _ = generate_speculative(pair, prompt, 32, 4)
            row = dict(prompt=prompt, comparison=compare(base, spec))
            print(row, flush=True)
            report["rows"].append(row)
            save()
    else:
        split = args.mode == "fp32"
        pair = load_pair("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B",
                         "cpu" if split else "cuda", "bfloat16")
        if split:
            pair.device = torch.device("cuda:0")
            pair.dtype = torch.float32
            pair.target_model.to(device=pair.device, dtype=pair.dtype)
            pair.draft_model.to(dtype=pair.dtype)
            dec = _SplitCheck(pair)
        else:
            dec = GraphDecoder(pair, 192, 2)
        for i, prompt in enumerate(PROMPTS):
            if args.mode == "replay":
                row = replay_without_rejected_tokens(dec, prompt)
                print(i+1, row, flush=True)
                report["rows"].append(row)
                save()
                continue
            base = dec.baseline(prompt, 64)
            spec, _ = dec.speculative(prompt, 64, 2)
            diff = compare(base, spec)
            row = dict(prompt=prompt, comparison=diff)
            if not diff["match"] and diff["position"] > 1:
                row["width_probe"] = width_probe(dec, prompt, base, diff["position"])
            print(i+1, row, flush=True)
            report["rows"].append(row)
            save()
    report.update(draft_device=str(pair.draft_model.device),
                  target_device=str(pair.target_model.device), dtype=str(pair.dtype),
                  complete=True)
    save()


if __name__ == "__main__":
    main()
