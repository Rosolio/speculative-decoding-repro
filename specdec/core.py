"""投机解码的数学核心。

纯 torch 张量运算，不依赖 transformers，便于单元测试与理论对照。
参考论文 Algorithm 1 (Leviathan et al., 2023) 与 modified rejection sampling
(Chen et al., 2023)。
"""

from __future__ import annotations

import torch

EPS = 1e-12


def adjusted_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """拒绝后的重采样分布：norm(max(0, p - q))。p/q: (..., vocab)。"""
    diff = (p - q).clamp_min(0.0)
    return diff / diff.sum(dim=-1, keepdim=True).clamp_min(EPS)


def speculative_verify(
    p_dists: torch.Tensor,
    q_dists: torch.Tensor,
    draft_tokens: torch.Tensor,
    uniforms: torch.Tensor,
) -> tuple[int, torch.Tensor]:
    """单轮草稿验证。

    p_dists:  (gamma+1, vocab)，p_1..p_{gamma+1}，已做温度缩放
    q_dists:  (gamma, vocab)，q_1..q_gamma，已做温度缩放
    draft_tokens: (gamma,)
    uniforms: (gamma,)，每个位置预先抽取的 r ~ U(0,1)

    返回 (n_accepted, out_dist)：
    - n_accepted：按顺序被接受的草稿 token 数
    - out_dist：最后一个输出 token 的采样分布（拒绝位置为修正分布，
      全部接受时为 p_{gamma+1} bonus 分布）
    """
    gamma = int(draft_tokens.shape[0])
    for i in range(gamma):
        tok = int(draft_tokens[i])
        ratio = (p_dists[i, tok] / q_dists[i, tok].clamp_min(EPS)).clamp(max=1.0)
        if uniforms[i] < ratio:
            continue
        return i, adjusted_distribution(p_dists[i], q_dists[i])
    return gamma, p_dists[gamma]
