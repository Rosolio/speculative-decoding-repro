"""Optional single-request Qwen2 CUDA graphs. One session owns both KV buffers."""
from __future__ import annotations

import torch
from transformers import StaticCache

from .core import adjusted_distribution
from .engine import ModelPair, SpecStats


class _Forward:
    """One fixed-address KV cache, with separate replay buffers per input width."""

    def __init__(self, model, capacity: int):
        if model.config.model_type != "qwen2" or getattr(model.config, "use_sliding_window", False):
            raise ValueError("Only Qwen2 full attention is supported")
        if model.config._attn_implementation != "sdpa":
            raise ValueError("Use --attn sdpa")
        self.model = model
        self.device = model.device
        self.capacity = capacity
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.slots = torch.arange(capacity, device=self.device)
        self.graphs = {}

    def _call(self, ids, pos):
        # Every query masks all later slots, even after rollback or a new prompt.
        visible = self.slots[None, :] <= pos[:, None]
        return self.model(
            input_ids=ids, past_key_values=self.cache, use_cache=True,
            cache_position=pos, position_ids=pos[None, :],
            attention_mask=visible[None, None, :, :],
        ).logits[0].float()

    @torch.inference_mode()
    def prepare(self, width):
        if width in self.graphs:
            return
        if not 1 <= width <= self.capacity:
            raise ValueError("Invalid graph width")
        ids = torch.zeros((1, width), device=self.device, dtype=torch.long)
        pos = self.slots[:width].clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._call(ids, pos)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            logits = self._call(ids, pos)
        self.graphs[width] = (graph, ids, pos, logits)

    def __call__(self, tokens, offset):
        # Returned logits are overwritten by the next replay of this width.
        width = tokens.numel()
        if offset < 0 or offset + width > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        graph, ids, pos, logits = self.graphs[width]
        ids.copy_(tokens.view(1, -1))
        pos.copy_(self.slots[offset:offset + width])
        graph.replay()
        return logits


def _draw(probs, generator):
    # Inverse transform on device. Skip zero-mass entries even if u == 0.
    cdf = probs.cumsum(-1)
    u = torch.rand(1, device=probs.device, generator=generator)
    key = (u * cdf[-1]).clamp_max(torch.nextafter(cdf[-1], cdf.new_zeros(())))
    return torch.searchsorted(cdf, key, right=True)


def _prefix(accepted):
    return int(accepted.long().cumprod(0).sum())


def _verify(p, q, tokens, uniforms):
    # Only the accepted prefix length needs to travel back to the host.
    index = tokens[:, None]
    pt = p[:-1].gather(1, index).flatten()
    qt = q.gather(1, index).flatten()
    n = _prefix(uniforms < (pt / qt.clamp_min(1e-12)).clamp_max(1.0))
    return n, p[-1] if n == tokens.numel() else adjusted_distribution(p[n], q[n])


class GraphDecoder:
    """Batch size 1. Reuse within a single thread and stream, not concurrently."""

    @torch.inference_mode()
    def __init__(self, pair: ModelPair, capacity=192, max_gamma=5):
        if pair.device.type != "cuda" or pair.target_model.device != pair.draft_model.device:
            raise ValueError("GraphDecoder needs two CUDA models on the same GPU")
        self.device = pair.target_model.device
        if self.device.index != torch.cuda.current_device():
            raise ValueError("Select the model's CUDA device before capture")
        self.tokenizer = pair.tokenizer
        self.capacity = capacity
        self.max_gamma = max_gamma
        self.block = 16
        if max_gamma < 1 or capacity < max(self.block, max_gamma + 1):
            raise ValueError("Invalid max_gamma or capacity")
        self.target = _Forward(pair.target_model, capacity)
        self.draft = _Forward(pair.draft_model, capacity)
        for n in (1, 2, self.block):
            self.draft.prepare(n)
        for n in (*range(1, max_gamma + 2), self.block):
            self.target.prepare(n)

    def _ids(self, prompt, count):
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0]
        if count < 1 or not ids.numel() or ids.numel() + count > self.capacity:
            raise ValueError("Need a nonempty prompt and a positive output length within capacity")
        return ids.to(self.device)

    def _prefill(self, forward, ids):
        # Trailing padding cannot affect earlier queries. It will be overwritten
        # or masked at all later steps, just like uncommitted proposals.
        for offset in range(0, ids.numel(), self.block):
            chunk = ids[offset:offset+self.block]
            width = min(self.block, self.capacity - offset)
            if width < self.block:
                for i in range(chunk.numel()):
                    last = forward(chunk[i:i+1], offset + i)[0]
            else:
                padded = torch.nn.functional.pad(chunk, (0, width - chunk.numel()))
                last = forward(padded, offset)[chunk.numel()-1]
        return last

    @torch.inference_mode()
    def baseline(self, prompt, count, temperature=0., generator=None):
        ids = self._ids(prompt, count)
        logits = self._prefill(self.target, ids)
        tokens = []
        for i in range(count):
            token = (logits.argmax().view(1) if temperature <= 0 else
                     _draw(torch.softmax(logits / temperature, -1), generator))
            tokens.append(token)
            if i + 1 < count:
                logits = self.target(token, ids.numel() + i)[0]
        return torch.cat(tokens).cpu()

    @torch.inference_mode()
    def speculative(self, prompt, count, gamma=2, temperature=0., generator=None):
        if not 1 <= gamma <= self.max_gamma:
            raise ValueError("gamma outside captured range")
        ids = self._ids(prompt, count)
        if ids.numel() > 1:
            self._prefill(self.target, ids[:-1])
        # Draft prefill already consumes pending and gives the first proposal logits.
        first = self._prefill(self.draft, ids)
        pending = ids[-1:]
        pos = ids.numel() - 1
        stats = SpecStats()
        chunks = []
        remaining = count
        while remaining:
            g = min(gamma, remaining)
            proposals, q = [], []
            for i in range(g):
                logits = first if i == 0 else self.draft(proposals[-1], pos + i)[0]
                if temperature <= 0:
                    proposals.append(logits.argmax().view(1))
                else:
                    q.append(torch.softmax(logits / temperature, -1))
                    proposals.append(_draw(q[-1], generator))
            tokens = torch.cat(proposals)
            verify = self.target(torch.cat((pending, tokens)), pos)
            if temperature <= 0:
                best = verify.argmax(-1)
                n = _prefix(best[:-1] == tokens)
                final = best[n:n+1]
            else:
                p = torch.softmax(verify / temperature, -1)
                uniforms = torch.rand(g, generator=generator, device=self.device)
                n, dist = _verify(p, torch.stack(q), tokens, uniforms)
                final = _draw(dist, generator)
            stats.rounds += 1
            stats.drafted += g
            stats.accepted += n
            step = torch.cat((tokens[:n], final))
            chunks.append(step[:remaining])
            remaining -= min(remaining, n + 1)
            if not remaining:
                break
            # The cursor rolls both caches back to the committed prefix.
            # After full acceptance, ingest the missing last draft token
            # together with pending, saving one forward without skipping either.
            pos += n + 1
            pending = final
            if n == g:
                first = self.draft(step[-2:], pos - 1)[-1]
            else:
                first = self.draft(pending, pos)[0]
        return torch.cat(chunks).cpu(), stats
