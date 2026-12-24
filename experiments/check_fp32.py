"""Recheck greedy equivalence at FP32 with draft on CPU and target on CUDA."""
import sys

import torch

from experiments import run_equivalence_greedy as exp

original = exp.load_pair


def split_pair(draft, target, device, dtype, attn):
    if device not in {"auto", "cuda", "cuda:0"} or dtype not in {"float32", "auto"}:
        raise ValueError("This check uses FP32, a CPU draft and a cuda:0 target.")
    # Both original checkpoints store BF16 weights. Cast before any inference.
    pair = original(draft, target, "cpu", "bfloat16", attn)
    pair.device = torch.device("cuda:0")
    pair.dtype = torch.float32
    pair.target_model.to(device=pair.device, dtype=pair.dtype)
    pair.draft_model.to(dtype=pair.dtype)

    def move_inputs(module, args, kwargs):
        kwargs["input_ids"] = kwargs["input_ids"].cpu()
        return args, kwargs

    def move_logits(module, args, out):
        out.logits = out.logits.to(pair.device)
        return out

    pair.draft_model.register_forward_pre_hook(move_inputs, with_kwargs=True)
    pair.draft_model.register_forward_hook(move_logits)
    for model in (pair.draft_model, pair.target_model):
        assert all(t.dtype == torch.float32 for t in model.parameters())
        print(model.device, model.dtype)
    return pair


if __name__ == "__main__":
    if not any(arg == "--out" or arg.startswith("--out=") for arg in sys.argv):
        sys.argv.extend(["--out", "results/equivalence_greedy_fp32.json"])
    torch.backends.cuda.matmul.allow_tf32 = False
    exp.load_pair = split_pair
    try:
        exp.main()
    finally:
        exp.load_pair = original
