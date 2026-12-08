"""推理引擎：标准自回归解码与投机解码的从零实现。

KV Cache 不变式（两个模型相同）：
    cache 保存已提交序列的前 committed-1 个 token，
    最后一个 token (pending) 尚未喂入，留到下一轮与草稿一起前向。

这样每一轮 verify 的一次前向即可同时得到 p_1..p_{gamma+1}：
    - pending 位置输出 p_1
    - 第 i 个草稿位置输出 p_{i+1}
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .core import speculative_verify
from .utils import resolve_device, resolve_dtype


@dataclass
class ModelPair:
    draft_model: torch.nn.Module
    target_model: torch.nn.Module
    tokenizer: AutoTokenizer
    device: torch.device
    dtype: torch.dtype
    draft_name: str = ""
    target_name: str = ""


@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0


def _load_model(name: str, device: torch.device, dtype: torch.dtype, attn: str) -> torch.nn.Module:
    try:
        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype, attn_implementation=attn
        )
    except (ValueError, ImportError):
        # 少数模型/设备不支持所选注意力实现时回退 eager
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def load_pair(
    draft_name: str,
    target_name: str,
    device: str = "auto",
    dtype: str = "auto",
    attn: str = "sdpa",
) -> ModelPair:
    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    tokenizer = AutoTokenizer.from_pretrained(draft_name)
    tokenizer_target = AutoTokenizer.from_pretrained(target_name)
    if tokenizer.get_vocab() != tokenizer_target.get_vocab():
        raise ValueError(
            "draft 与 target 必须共享 tokenizer/词表（同族模型，"
            "如 GPT-2 系列或 Qwen2.5 系列内部）"
        )
    draft = _load_model(draft_name, dev, dt, attn)
    target = _load_model(target_name, dev, dt, attn)
    if draft.config.vocab_size != target.config.vocab_size:
        raise ValueError("draft 与 target 的模型词表大小不一致")
    return ModelPair(draft, target, tokenizer, dev, dt, draft_name, target_name)


def _cache_len(cache) -> int:
    if hasattr(cache, "get_seq_length"):
        try:
            return int(cache.get_seq_length())
        except TypeError:
            return int(cache.get_seq_length(0))
    if hasattr(cache, "key_cache") and len(cache.key_cache) > 0:
        return cache.key_cache[0].shape[-2]
    layers = getattr(cache, "layers", None)
    if layers:
        return layers[0].keys.shape[-2]
    return 0


def crop_cache(cache, new_len: int):
    """把 KV cache 截断到前 new_len 个位置，兼容不同 transformers 版本的 Cache API。"""
    cur = _cache_len(cache)
    if cur <= new_len:
        return cache
    crop = getattr(cache, "crop", None)
    if callable(crop):
        try:
            crop(new_len)  # transformers 4.x：保留前 new_len 个位置
        except ValueError:
            crop(-(cur - new_len))  # transformers 5.x：负数表示移除该数量的尾部 token
        if _cache_len(cache) == new_len:
            return cache
    layers = getattr(cache, "layers", None)
    if layers:  # 新版 DynamicLayer
        for layer in layers:
            layer.keys = layer.keys[..., :new_len, :]
            layer.values = layer.values[..., :new_len, :]
        return cache
    if hasattr(cache, "key_cache"):  # 旧版 DynamicCache
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i][..., :new_len, :]
            cache.value_cache[i] = cache.value_cache[i][..., :new_len, :]
        return cache
    raise RuntimeError("无法裁剪 KV cache，请升级 transformers 或检查 Cache 实现")


def _multinomial(probs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """单行多项式采样；generator 与 probs 不同设备时用逆 CDF 回退。"""
    if generator is None or generator.device == probs.device:
        return torch.multinomial(probs, num_samples=1, generator=generator)
    cdf = probs.cumsum(-1).to(generator.device)
    u = torch.rand((), generator=generator, device=generator.device).to(cdf.dtype)
    idx = torch.searchsorted(cdf.squeeze(0), u).clamp(max=probs.shape[-1] - 1)
    return idx.view(1, 1).to(probs.device)


def _sample_token(logits: torch.Tensor, temperature: float, generator: torch.Generator | None) -> int:
    """temperature<=0 走贪心（论文中的 greedy 特化），否则按温度采样。"""
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits / temperature, dim=-1)
    return int(_multinomial(probs.unsqueeze(0), generator))


@torch.no_grad()
def generate_baseline(
    pair: ModelPair,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """标准自回归解码（带 KV Cache），作为对照组。返回生成的 token id（CPU tensor）。"""
    device = pair.device
    ids = pair.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    cache = DynamicCache()
    out = pair.target_model(input_ids=ids, past_key_values=cache, use_cache=True)
    logits = out.logits[0, -1].float()
    generated: list[int] = []
    for step in range(max_new_tokens):
        tok = _sample_token(logits, temperature, generator)
        generated.append(tok)
        if step + 1 >= max_new_tokens:
            break
        nxt = torch.tensor([[tok]], device=device)
        out = pair.target_model(input_ids=nxt, past_key_values=cache, use_cache=True)
        logits = out.logits[0, -1].float()
    return torch.tensor(generated)


@torch.no_grad()
def generate_speculative(
    pair: ModelPair,
    prompt: str,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, SpecStats]:
    """投机解码。返回 (token id tensor, 统计信息)。"""
    if gamma < 1:
        raise ValueError("gamma 必须 >= 1")
    device = pair.device
    draft_model, target_model = pair.draft_model, pair.target_model
    ids = pair.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    seq_len = ids.shape[1]

    # 不变式初始化：cache 含前 seq_len-1 个 token，pending 为最后一个
    draft_cache, target_cache = DynamicCache(), DynamicCache()
    if seq_len > 1:
        draft_model(input_ids=ids[:, :-1], past_key_values=draft_cache, use_cache=True)
        target_model(input_ids=ids[:, :-1], past_key_values=target_cache, use_cache=True)
    pending = ids[:, -1:]
    committed = seq_len
    out_tokens: list[int] = []
    stats = SpecStats()

    while len(out_tokens) < max_new_tokens:
        remaining = max_new_tokens - len(out_tokens)
        g = min(gamma, remaining)

        # ---- draft 阶段：自回归生成 g 个候选，记录 q_1..q_g ----
        out = draft_model(input_ids=pending, past_key_values=draft_cache, use_cache=True)
        q_logits = [out.logits[0, -1].float()]
        draft_tokens = [_sample_token(q_logits[0], temperature, generator)]
        for _ in range(1, g):
            nxt = torch.tensor([[draft_tokens[-1]]], device=device)
            out = draft_model(input_ids=nxt, past_key_values=draft_cache, use_cache=True)
            q_logits.append(out.logits[0, -1].float())
            draft_tokens.append(_sample_token(q_logits[-1], temperature, generator))

        # ---- verify 阶段：target 单次并行前向，得到 p_1..p_{g+1} ----
        draft_tensor = torch.tensor([draft_tokens], device=device)
        verify_input = torch.cat([pending, draft_tensor], dim=1)
        out = target_model(input_ids=verify_input, past_key_values=target_cache, use_cache=True)
        p_logits = out.logits[0].float()

        # ---- 接受 / 拒绝判定 ----
        if temperature <= 0:
            n_acc = 0
            for i in range(g):
                if int(torch.argmax(p_logits[i])) == draft_tokens[i]:
                    n_acc += 1
                else:
                    break
            final_tok = int(torch.argmax(p_logits[n_acc]))
        else:
            p_dists = torch.softmax(p_logits / temperature, dim=-1)
            q_dists = torch.softmax(torch.stack(q_logits) / temperature, dim=-1)
            if generator is None:
                uniforms = torch.rand(g, device=device)
            else:
                uniforms = torch.rand(
                    g, generator=generator, device=generator.device
                ).to(device)
            n_acc, out_dist = speculative_verify(
                p_dists,
                q_dists,
                torch.tensor(draft_tokens, device=device),
                uniforms,
            )
            final_tok = int(_multinomial(out_dist.unsqueeze(0), generator).squeeze())

        # ---- 提交 n_acc 个草稿 + 1 个验证 token ----
        step_ids = draft_tokens[:n_acc] + [final_tok]
        stats.rounds += 1
        stats.drafted += g
        stats.accepted += n_acc
        out_tokens.extend(step_ids[:remaining])

        # ---- 回滚 cache 到 committed + n_acc 个位置 ----
        need = committed + n_acc
        if n_acc == g:
            # draft 模型还没见过最后被接受的草稿 token，补一次前向
            pair.draft_model(
                input_ids=torch.tensor([[step_ids[n_acc - 1]]], device=device),
                past_key_values=draft_cache,
                use_cache=True,
            )
        crop_cache(draft_cache, need)
        crop_cache(target_cache, need)

        committed += n_acc + 1
        pending = torch.tensor([[final_tok]], device=device)

    return torch.tensor(out_tokens[:max_new_tokens]), stats
