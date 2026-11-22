"""CHAt-MaxBnd, block-routed single-token attention."""

import torch
from torch.nn import functional as F

__version__ = "0.1.0"
BLOCK_SIZE = 16


def block_extrema(key: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 max/min per visible block for a [batch, kv_heads, length, width] cache."""
    if key.ndim != 4 or not 0 < length <= key.size(2):
        raise ValueError("Expected a four-dimensional cache and a valid visible length")
    visible = key[:, :, :length].float()
    pad = -length % BLOCK_SIZE
    max_key = F.pad(visible, (0, 0, 0, pad), value=-torch.inf)
    min_key = F.pad(visible, (0, 0, 0, pad), value=torch.inf)
    shape = (*key.shape[:2], -1, BLOCK_SIZE, key.size(-1))
    return max_key.reshape(shape).amax(dim=3), min_key.reshape(shape).amin(dim=3)


def select_blocks(query, maximum, minimum, budget):
    """Select a fixed budget of visible blocks shared across query heads."""
    if budget < 1:
        raise ValueError("budget must be positive")
    batch, query_heads, width = query.shape
    _, kv_heads, blocks, _ = maximum.shape
    grouped = query.float().reshape(batch, kv_heads, query_heads // kv_heads, width)
    high = torch.einsum("bhqd,bhnd->bhqn", grouped, maximum)
    low = torch.einsum("bhqd,bhnd->bhqn", grouped, minimum)
    scores = torch.maximum(high, low).sum(dim=(1, 2))
    # Sink plus the two latest blocks, in that order when the budget is small.
    forced = list(dict.fromkeys((0, blocks - 1, max(0, blocks - 2))))
    count = min(budget, blocks)
    forced = forced[:count]
    scores[:, forced] = -torch.inf
    required = torch.tensor(forced, device=query.device).expand(batch, -1)
    chosen = torch.topk(scores, count - len(forced), dim=1).indices
    return torch.cat((required, chosen), dim=1)


def decode(query, key, value, *, length=None, budget=16, extrema=None, backend="torch"):
    """Attend one query per head. Inputs are [B, Hq, D] and [B, Hkv, L, D]."""
    if query.ndim != 3 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected [B, Hq, D] query and matching [B, Hkv, L, D] caches")
    batch, heads, width = query.shape
    kv_heads = key.size(1)
    if (batch != key.size(0) or width != key.size(-1) or not kv_heads
            or heads % kv_heads or not heads or not width):
        raise ValueError("Query and cache must agree on batch and width and have valid grouped heads")
    if query.device != key.device or key.device != value.device:
        raise ValueError("All tensors must share a device")
    length = key.size(2) if length is None else length
    if not 0 < length <= key.size(2):
        raise ValueError("length must be within the cache")
    maximum, minimum = block_extrema(key, length) if extrema is None else extrema
    expected = (batch, kv_heads, (length + BLOCK_SIZE - 1) // BLOCK_SIZE, width)
    if (maximum.shape != expected or minimum.shape != expected
            or maximum.device != key.device or minimum.device != key.device
            or maximum.dtype != torch.float32 or minimum.dtype != torch.float32):
        raise ValueError("Expected fp32 extrema for exactly the visible cache")
    routes = select_blocks(query, maximum, minimum, budget)
    if backend == "triton":
        if (not query.is_cuda or width not in (16, 32, 64, 128, 256)
                or key.stride(-1) != 1 or value.stride(-1) != 1
                or query.dtype not in (torch.float16, torch.bfloat16)
                or key.dtype != query.dtype or value.dtype != query.dtype):
            raise ValueError("Triton requires CUDA, matching fp16/bf16 and contiguous cache rows")
        from ._cuda import run_decode_attention
        out = torch.empty_like(query, memory_format=torch.contiguous_format)
        pos = torch.full((batch,), length - 1, dtype=torch.int32, device=query.device)
        run_decode_attention(query.contiguous(), key, value, routes.to(torch.int32),
                             pos, out, routes.size(1), BLOCK_SIZE)
        return out, routes
    if backend != "torch":
        raise ValueError("backend must be 'torch' or 'triton'")
    tokens = routes[..., None] * BLOCK_SIZE + torch.arange(BLOCK_SIZE, device=query.device)
    tokens = tokens.flatten(1)
    valid = tokens < length
    index = tokens.clamp(max=length - 1)[:, None, :, None].expand(-1, kv_heads, -1, width)
    selected_k = key.gather(2, index).repeat_interleave(heads // kv_heads, dim=1)
    selected_v = value.gather(2, index).repeat_interleave(heads // kv_heads, dim=1)
    logits = torch.einsum("bhd,bhtd->bht", query.float(), selected_k.float()) / width**0.5
    weights = logits.masked_fill(~valid[:, None], -torch.inf).softmax(dim=-1)
    return torch.einsum("bht,bhtd->bhd", weights, selected_v.float()).to(query.dtype), routes
