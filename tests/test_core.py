"""核心数学逻辑测试（纯 torch，无需模型下载）。"""

import torch

from specdec.core import adjusted_distribution, speculative_verify


def test_adjusted_distribution_zero_where_p_le_q():
    p = torch.tensor([0.5, 0.2, 0.3])
    q = torch.tensor([0.1, 0.6, 0.3])
    d = adjusted_distribution(p, q)
    # max(0, p-q) = [0.4, 0, 0] -> [1, 0, 0]
    assert torch.allclose(d, torch.tensor([1.0, 0.0, 0.0]))


def test_adjusted_distribution_normalized():
    p = torch.rand(7)
    q = torch.rand(7)
    p = p / p.sum()
    q = q / q.sum()
    d = adjusted_distribution(p, q)
    assert torch.isclose(d.sum(), torch.tensor(1.0))
    assert (d >= 0).all()


def test_accept_all_when_p_equals_q():
    p_row = torch.tensor([0.2, 0.5, 0.3])
    p_dists = p_row.unsqueeze(0).repeat(2, 1)  # gamma=1: p_1, p_2
    q_dists = p_row.unsqueeze(0)  # gamma=1: q_1
    for tok in range(3):
        n, dist = speculative_verify(
            p_dists, q_dists, torch.tensor([tok]), torch.rand(1)
        )
        assert n == 1
        assert torch.allclose(dist, p_row)


def test_reject_when_draft_prob_zero_in_target():
    p = torch.tensor([[0.6, 0.4, 0.0]])
    q = torch.tensor([[0.0, 0.0, 1.0]])
    n, dist = speculative_verify(p, q, torch.tensor([2]), torch.rand(1))
    assert n == 0
    assert torch.allclose(dist, p[0])  # max(0, p-q) 归一化后与 p 一致


def test_all_accepted_returns_bonus_distribution():
    p1 = torch.tensor([[0.5, 0.5]])
    p2 = torch.tensor([[0.1, 0.9]])
    p3 = torch.tensor([[0.9, 0.1]])
    p_dists = torch.cat([p1, p2, p3], dim=0)  # gamma=2, bonus 为 p3
    q_dists = torch.cat([p1, p2], dim=0)
    n, dist = speculative_verify(p_dists, q_dists, torch.tensor([0, 0]), torch.rand(2))
    assert n == 2
    assert torch.allclose(dist, p3[0])


def test_first_token_distribution_matches_target():
    """统计检验：单轮输出的第一个 token 分布应严格等于 target 分布 p_1。"""
    torch.manual_seed(0)
    vocab = 4
    p = torch.tensor([0.6, 0.25, 0.1, 0.05])
    q = torch.tensor([0.2, 0.2, 0.4, 0.2])
    gamma = 2
    trials = 20000
    counts = torch.zeros(vocab)

    for _ in range(trials):
        draft = torch.multinomial(q, num_samples=gamma, replacement=True)
        q_dists = q.unsqueeze(0).repeat(gamma, 1)
        p_dists = p.unsqueeze(0).repeat(gamma + 1, 1)
        n, dist = speculative_verify(p_dists, q_dists, draft, torch.rand(gamma))
        if n >= 1:
            out_tok = int(draft[0])
        else:
            out_tok = int(torch.multinomial(dist, num_samples=1))
        counts[out_tok] += 1

    freq = counts / trials
    assert torch.max(torch.abs(freq - p)) < 0.02, f"empirical={freq}, target={p}"
