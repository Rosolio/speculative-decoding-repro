"""Graph replay checks use tiny local random models, with no external weights."""
from types import SimpleNamespace

import pytest
import torch

from specdec.core import speculative_verify
from specdec.engine import ModelPair, generate_baseline
from specdec.graph import GraphDecoder, _draw, _verify


def test_parallel_verify_matches_sequential():
    gen = torch.Generator().manual_seed(7)
    for width in range(1, 6):
        for _ in range(32):
            p = torch.rand(width + 1, 11, generator=gen)
            q = torch.rand(width, 11, generator=gen)
            p /= p.sum(-1, keepdim=True)
            q /= q.sum(-1, keepdim=True)
            ids = torch.multinomial(q, 1, generator=gen).flatten()
            u = torch.rand(width, generator=gen)
            n, dist = speculative_verify(p, q, ids, u)
            actual, got = _verify(p, q, ids, u)
            assert actual == n
            torch.testing.assert_close(got, dist)


def test_cdf_zero_mass():
    gen = torch.Generator().manual_seed(42)
    for _ in range(30):
        assert _draw(torch.tensor([0., 0., 1., 0.]), gen).item() == 2


def _sample_no_cache(pair, prompt, count, gamma, temperature, seed):
    """Independent reference: recompute every prefix, use the scalar verifier."""
    rng = torch.Generator(device=pair.device).manual_seed(seed)
    seq = torch.tensor(prompt, device=pair.device)
    result, branches = [], set()
    while len(result) < count:
        width = min(gamma, count - len(result))
        work = seq
        q = []
        for _ in range(width):
            logits = pair.draft_model(work[None], use_cache=False).logits[0, -1].float()
            q.append(torch.softmax(logits / temperature, -1))
            work = torch.cat((work, _draw(q[-1], rng)))
        logits = pair.target_model(work[None], use_cache=False).logits[0, -width-1:].float()
        p = torch.softmax(logits / temperature, -1)
        u = torch.rand(width, generator=rng, device=pair.device)
        n, dist = speculative_verify(p, torch.stack(q), work[-width:], u)
        branches.add("full" if n == width else ("partial" if n else "reject"))
        step = torch.cat((work[len(seq):len(seq)+n], _draw(dist, rng)))
        seq = torch.cat((seq, step))
        result.extend(step.tolist())
    return torch.tensor(result[:count]), branches


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graphs")
@torch.inference_mode()
def test_graph_matches_fresh_forward_and_rolls_back():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    def tokenizer(prompt, return_tensors):
        return SimpleNamespace(input_ids=torch.tensor([prompt]))

    config = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, attn_implementation="sdpa")
    with torch.random.fork_rng():
        torch.manual_seed(13)
        draft, target = [Qwen2ForCausalLM(config).eval().cuda() for _ in range(2)]
    pair = ModelPair(draft, target, tokenizer, target.device, torch.float32)
    dec = GraphDecoder(pair, capacity=40, max_gamma=3)
    prefix = torch.tensor([4, 2, 9, 13], device=target.device)
    dec.target(prefix, 0)
    suffix = torch.tensor([6, 5], device=target.device)
    actual = dec.target(suffix, 1)
    expected = target(torch.cat((prefix[:1], suffix))[None, :]).logits[0, -2:]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    for prompt in ([9]*17, [7], [2, 4, 5], [8]*33):
        count = min(15, 40-len(prompt))
        fresh = generate_baseline(pair, prompt, count)
        assert torch.equal(dec.baseline(prompt, count), fresh)
        for g in (1, 2, 3):
            tokens, stats = dec.speculative(prompt, count, g)
            assert torch.equal(tokens, fresh)
            assert stats.accepted < stats.drafted
    with pytest.raises(ValueError):
        dec.baseline([1]*40, 1)

    # Identical models force the two-token draft catch-up path.
    same = GraphDecoder(ModelPair(target, target, tokenizer, target.device, torch.float32),
                        capacity=32, max_gamma=2)
    tokens, stats = same.speculative([1, 5], 11, 2)
    assert stats.drafted == stats.accepted and stats.rounds == 4
    assert torch.equal(tokens, same.baseline([1, 5], 11))
    def sample():
        rng = torch.Generator(device=target.device).manual_seed(32)
        return dec.speculative([6, 3, 9], 23, 3, 0.8, rng)
    tokens, stats = sample()
    assert len(tokens) == 23 and stats.accepted > 0
    assert torch.equal(tokens, sample()[0])

    # Compare entire sampled continuations, including rounds after rollback.
    branches = set()
    for seed in range(4):
        rng = torch.Generator(device=target.device).manual_seed(seed)
        actual, _ = dec.speculative([6, 3, 9], 32, 3, 0.4, rng)
        reference, seen = _sample_no_cache(pair, [6, 3, 9], 32, 3, 0.4, seed)
        assert torch.equal(actual, reference)
        branches.update(seen)
    assert branches == {"full", "partial", "reject"}
