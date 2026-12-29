"""引擎层测试。

默认用同 tokenizer 的随机初始化小 GPT-2（本地构建，无需大模型下载）：
p != q，能真实触发拒绝与 cache 回滚路径。
"""

import pytest
import torch
from transformers import AutoTokenizer, DynamicCache, GPT2Config, GPT2LMHeadModel

from specdec.engine import (
    ModelPair,
    crop_cache,
    generate_baseline,
    generate_speculative,
    load_pair,
)


@pytest.fixture(scope="module")
def random_pair():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    cfg = GPT2Config(
        vocab_size=len(tokenizer),
        n_layer=2,
        n_head=2,
        n_embd=64,
        n_positions=256,
    )
    torch.manual_seed(1)
    draft = GPT2LMHeadModel(cfg).eval()
    torch.manual_seed(2)
    target = GPT2LMHeadModel(cfg).eval()
    for m in (draft, target):
        m.requires_grad_(False)
    return ModelPair(
        draft_model=draft,
        target_model=target,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        dtype=torch.float32,
        draft_name="random-seed-1",
        target_name="random-seed-2",
    )


def test_crop_cache_matches_fresh_forward(random_pair):
    """裁剪后的 cache 继续前向，应与从头前向的 logits 一致。"""
    tok = random_pair.tokenizer
    ids = tok("The quick brown fox jumps over", return_tensors="pt").input_ids
    model = random_pair.target_model
    k = 4

    cache_a = DynamicCache()
    model(input_ids=ids, past_key_values=cache_a, use_cache=True)
    crop_cache(cache_a, k)

    cache_b = DynamicCache()
    nxt = torch.tensor([[100]])
    model(input_ids=ids[:, :k], past_key_values=cache_b, use_cache=True)
    logits_b = model(input_ids=nxt, past_key_values=cache_b, use_cache=True).logits
    logits_a = model(input_ids=nxt, past_key_values=cache_a, use_cache=True).logits
    assert torch.allclose(logits_a, logits_b, atol=1e-5)


def test_greedy_equivalence_with_rejection(random_pair):
    """贪心模式下投机解码必须逐 token 等价于基线（含拒绝与回滚路径）。"""
    prompt = "The quick brown fox"
    max_new = 16
    base = generate_baseline(random_pair, prompt, max_new, temperature=0.0)
    for gamma in (1, 2, 3):
        spec, stats = generate_speculative(
            random_pair, prompt, max_new, gamma=gamma, temperature=0.0
        )
        assert torch.equal(base, spec), f"gamma={gamma} 输出不一致"
        assert stats.rounds >= 1
        assert 0 <= stats.accepted <= stats.drafted


def test_output_lengths(random_pair):
    prompt = "Hello"
    max_new = 10
    base = generate_baseline(random_pair, prompt, max_new)
    spec, _ = generate_speculative(random_pair, prompt, max_new, gamma=2)
    assert base.shape[0] == max_new
    assert spec.shape[0] == max_new


def test_sampling_path_runs(random_pair):
    """温度采样路径冒烟测试（随机模型下只校验长度与统计合法性）。"""
    gen = torch.Generator().manual_seed(42)
    spec, stats = generate_speculative(
        random_pair,
        "In the beginning",
        max_new_tokens=8,
        gamma=3,
        temperature=1.0,
        generator=gen,
    )
    assert spec.shape[0] == 8
    assert 0 <= stats.accepted <= stats.drafted
    assert stats.rounds * 1 <= 8 <= stats.rounds * 4


@pytest.mark.slow
def test_greedy_equivalence_real_pair():
    """真实模型对（gpt2 -> gpt2-medium）的贪心无损性验证（FP32，关 TF32 避免半精度舍入分歧）。"""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else None
    if prev_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        pair = load_pair(
            "gpt2",
            "gpt2-medium",
            device="auto",
            dtype="float32",
            attn="eager",
        )
        prompts = ["The capital of France is", "Machine learning models are trained by"]
        for prompt in prompts:
            base = generate_baseline(pair, prompt, 32, temperature=0.0)
            spec, stats = generate_speculative(pair, prompt, 32, gamma=4, temperature=0.0)
            assert torch.equal(base, spec), f"prompt={prompt!r} 输出不一致"
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_first_token_distribution_end_to_end(random_pair):
    """端到端统计检验：两种解码器首 token 的粗分箱分布都应与 target 分布一致。

    随机模型下 p != q，会真实触发拒绝采样路径；按词表均匀分箱做卡方检验，
    可捕获拒绝规则/修正分布实现错误导致的分布偏移。
    """
    from scipy.stats import chisquare

    prompt = "The quick brown fox"
    temperature = 1.0
    trials = 400

    ids = random_pair.tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = random_pair.target_model(input_ids=ids)
    probs = torch.softmax(out.logits[0, -1].float() / temperature, dim=-1)

    gen = torch.Generator().manual_seed(123)
    base_samples = torch.multinomial(probs, trials, replacement=True, generator=gen)

    spec_samples = []
    for i in range(trials):
        g = torch.Generator().manual_seed(1000 + i)
        tok, _ = generate_speculative(
            random_pair, prompt, 1, gamma=2, temperature=temperature, generator=g
        )
        spec_samples.append(int(tok[0]))
    spec_samples = torch.tensor(spec_samples)

    n_bins = 50
    vocab = probs.shape[0]
    bin_size = (vocab + n_bins - 1) // n_bins

    def to_counts(samples):
        idx = torch.div(samples, bin_size, rounding_mode="floor").clamp(max=n_bins - 1)
        return torch.bincount(idx, minlength=n_bins).double()

    exp = torch.zeros(n_bins, dtype=torch.double)
    exp.index_add_(
        0,
        torch.div(torch.arange(vocab), bin_size, rounding_mode="floor").clamp(max=n_bins - 1),
        probs.double(),
    )
    exp = exp * (trials / exp.sum())

    for samples in (base_samples, spec_samples):
        obs = to_counts(samples)
        obs = obs * (trials / obs.sum())
        _, p_value = chisquare(obs.numpy(), exp.numpy())
        assert p_value > 0.001, f"首 token 分布偏移，p={p_value}"
