"""设备 / 精度 / 随机数等通用工具。"""

from __future__ import annotations

import torch


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(name: str = "auto", device: torch.device | None = None) -> torch.dtype:
    if name != "auto":
        return getattr(torch, name)
    if device is not None and device.type == "cuda":
        return torch.bfloat16  # 现代 NVIDIA GPU（Ampere 及之后）支持 bf16
    if device is not None and device.type == "mps":
        return torch.float16
    return torch.float32


def make_generator(device: torch.device, seed: int = 0) -> torch.Generator:
    """尽量创建与目标设备同设备的随机数生成器；不支持时退回 CPU。"""
    try:
        gen = torch.Generator(device=device.type)
        return gen.manual_seed(seed)
    except (RuntimeError, TypeError):
        return torch.Generator().manual_seed(seed)


def sync(device: torch.device | None) -> None:
    """计时前后需要同步异步设备。"""
    if device is None:
        return
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
