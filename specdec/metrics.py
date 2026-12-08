"""投机解码的理论指标估算。"""

from __future__ import annotations


def expected_tokens_per_round(acceptance_rate: float, gamma: int) -> float:
    """Leviathan et al. 2023 的期望每轮产出 token 数 (1-α^{γ+1})/(1-α)。"""
    alpha = min(max(acceptance_rate, 0.0), 1.0 - 1e-9)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def expected_speedup(acceptance_rate: float, gamma: int, cost_ratio: float) -> float:
    """理论加速比：期望产出 / 期望耗时。

    cost_ratio 为一次 draft 单 token 前向耗时相对一次 target 验证前向的比值。
    """
    expected_time = gamma * cost_ratio + 1.0
    return expected_tokens_per_round(acceptance_rate, gamma) / expected_time
