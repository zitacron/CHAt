import math

import torch
import triton
import triton.language as tl


@triton.jit
def _chat_decode_attn_strided(
    q_ptr,        # [B, H_Q, D]
    k_ptr, v_ptr, # KV cache bases, strided access
    routes_ptr,   # [B, BUDGET] int32 block indices (-1 = invalid)
    pos_ptr,      # [B] int32
    out_ptr,      # [B, H_Q, D] same dtype as q
    stride_kb, stride_kh, stride_kl, stride_vb, stride_vh, stride_vl,
    L_KV,  # runtime arg (see routing kernel)
    H_Q: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BUDGET: tl.constexpr,
    SCALE: tl.constexpr, RC: tl.constexpr,
):
    """Single-token sparse attention straight from the cache (grid=(B, H_Q)).

    Expands block routes to token indices inline and reads K/V via strides —
    no permute().contiguous() copies of the cache, no token-route build.
    Online softmax over RC-token chunks keeps registers bounded at budget 64.
    Decode is bandwidth-bound: plain vector ops, no tensor cores needed.
    """
    b = tl.program_id(0)
    head = tl.program_id(1)
    kv = head // (H_Q // H_KV)
    pos = tl.load(pos_ptr + b)
    offs_d = tl.arange(0, D)
    qv = tl.load(q_ptr + (b * H_Q + head) * D + offs_d).to(tl.float32)  # [D]
    k_b = k_ptr + b * stride_kb
    v_b = v_ptr + b * stride_vb

    RB: tl.constexpr = BUDGET * BS
    m = float("-inf")
    den = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for rc in tl.static_range(0, RB, RC):
        offs_t = rc + tl.arange(0, RC)
        rb = offs_t // BS
        blkr = tl.load(routes_ptr + b * BUDGET + rb, mask=offs_t < RB, other=-1)
        token = blkr * BS + (offs_t % BS)
        valid = (blkr >= 0) & (token <= pos) & (token < L_KV)
        tok_safe = tl.where(valid, token, 0)
        kt = tl.load(k_b + kv * stride_kh + tok_safe[:, None] * stride_kl
                     + offs_d[None, :],
                     mask=valid[:, None], other=0.0).to(tl.float32)  # [RC, D]
        sc = tl.sum(qv[None, :] * kt, 1) * SCALE                     # [RC]
        sc = tl.where(valid, sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 0))
        corr = tl.exp(m - m_new)
        den = den * corr
        acc = acc * corr
        p = tl.exp(sc - m_new)
        p = tl.where(valid, p, 0.0)
        den += tl.sum(p, 0)
        vt = tl.load(v_b + kv * stride_vh + tok_safe[:, None] * stride_vl
                     + offs_d[None, :],
                     mask=valid[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(p[:, None] * vt, 0)
        m = m_new

    out = acc / tl.maximum(den, 1.0e-20)
    tl.store(out_ptr + (b * H_Q + head) * D + offs_d,
             out.to(out_ptr.dtype.element_ty))


@triton.jit
def _chat_decode_attn_split(
    q_ptr,        # [B, H_Q, D]
    k_ptr, v_ptr, # KV cache bases, strided
    routes_ptr,   # [B, BUDGET] int32 block indices (-1 = invalid)
    pos_ptr,      # [B] int32
    pacc_ptr,     # [B, H_Q, SPLIT, D] fp32 out — unnormalized softmax numerator
    pmd_ptr,      # [B, H_Q, SPLIT, 2] fp32 out — (running max, denominator)
    stride_kb, stride_kh, stride_kl, stride_vb, stride_vh, stride_vl, L_KV,
    H_Q: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BUDGET: tl.constexpr, SPLIT: tl.constexpr,
    SCALE: tl.constexpr, RC: tl.constexpr,
):
    """Split-K half of the strided sparse attention, grid (B, H_Q, SPLIT).

    Each program handles BUDGET//SPLIT routes of one head and emits an
    online-softmax partial (m, den, acc); _chat_decode_attn_combine merges.
    Fixes SM starvation at low head counts (Qwen GQA-2: 8 programs on a
    20-SM part) and shortens the serial route chain at long context.
    """
    b = tl.program_id(0)
    head = tl.program_id(1)
    sp = tl.program_id(2)
    BUD_C: tl.constexpr = BUDGET // SPLIT
    kv = head // (H_Q // H_KV)
    pos = tl.load(pos_ptr + b)
    offs_d = tl.arange(0, D)
    qv = tl.load(q_ptr + (b * H_Q + head) * D + offs_d).to(tl.float32)
    k_b = k_ptr + b * stride_kb
    v_b = v_ptr + b * stride_vb

    RB: tl.constexpr = BUD_C * BS
    m = float("-inf")
    den = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for rc in tl.static_range(0, RB, RC):
        offs_t = rc + tl.arange(0, RC)
        in_rb = offs_t < RB   # RC need not divide RB (non-pow2 PPL budgets)
        rb = sp * BUD_C + offs_t // BS
        blkr = tl.load(routes_ptr + b * BUDGET + rb, mask=in_rb, other=-1)
        token = blkr * BS + (offs_t % BS)
        valid = in_rb & (blkr >= 0) & (token <= pos) & (token < L_KV)
        tok_safe = tl.where(valid, token, 0)
        kt = tl.load(k_b + kv * stride_kh + tok_safe[:, None] * stride_kl
                     + offs_d[None, :],
                     mask=valid[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(qv[None, :] * kt, 1) * SCALE
        sc = tl.where(valid, sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 0))
        m_safe = tl.maximum(m_new, -1.0e37)  # all-invalid chunk: keep exp finite
        corr = tl.exp(m - m_safe)
        corr = tl.where(m > float("-inf"), corr, 0.0)
        den = den * corr
        acc = acc * corr
        p = tl.exp(sc - m_safe)
        p = tl.where(valid, p, 0.0)
        den += tl.sum(p, 0)
        vt = tl.load(v_b + kv * stride_vh + tok_safe[:, None] * stride_vl
                     + offs_d[None, :],
                     mask=valid[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(p[:, None] * vt, 0)
        m = m_new
    base = (b * H_Q + head) * SPLIT + sp
    tl.store(pacc_ptr + base * D + offs_d, acc)
    tl.store(pmd_ptr + base * 2 + 0, m)
    tl.store(pmd_ptr + base * 2 + 1, den)


@triton.jit
def _chat_decode_attn_combine(
    pacc_ptr, pmd_ptr,
    out_ptr,      # [B, H_Q, D] same dtype as q
    H_Q: tl.constexpr, D: tl.constexpr, SPLIT: tl.constexpr,
):
    """Merge SPLIT online-softmax partials per head, grid (B, H_Q)."""
    b = tl.program_id(0)
    head = tl.program_id(1)
    offs_s = tl.arange(0, SPLIT)
    offs_d = tl.arange(0, D)
    base = (b * H_Q + head) * SPLIT
    m_s = tl.load(pmd_ptr + (base + offs_s) * 2 + 0)
    den_s = tl.load(pmd_ptr + (base + offs_s) * 2 + 1)
    M = tl.maximum(tl.max(m_s, 0), -1.0e37)  # all partials empty → out = 0
    w = tl.where(m_s > float("-inf"), tl.exp(m_s - M), 0.0)   # [SPLIT]
    den = tl.sum(w * den_s, 0)
    acc = tl.load(pacc_ptr + (base + offs_s)[:, None] * D + offs_d[None, :])
    out = tl.sum(w[:, None] * acc, 0) / tl.maximum(den, 1.0e-20)
    tl.store(out_ptr + (b * H_Q + head) * D + offs_d,
             out.to(out_ptr.dtype.element_ty))


def run_decode_attention(
    q_c: torch.Tensor,      # [B, H_q, D]
    key: torch.Tensor, value: torch.Tensor,
    routes: torch.Tensor,   # [B, budget] int32, -1 padded
    pos32: torch.Tensor,    # [B] int32
    out: torch.Tensor,      # [B, H_q, D] pre-allocated
    budget: int, block_size: int = 16,
) -> None:
    """Read selected blocks directly from the strided KV cache."""
    B, H_q, D = q_c.shape
    H_kv, L_kv = key.shape[1], key.shape[2]
    # split so each program covers ~128 route tokens; must be a power of two
    # (combine's tl.arange) AND divide budget (non-pow2 budgets occur in
    # PPL sweeps), so round down to pow2 then halve until it divides
    split = max(1, min(16, budget * block_size // 128))
    split = 1 << (split.bit_length() - 1)
    while budget % split:
        split //= 2
    rc = triton.next_power_of_2(min(budget * block_size // split, 128 if D < 256 else 64))
    if split == 1:
        _chat_decode_attn_strided[(B, H_q)](
            q_c, key, value, routes, pos32, out,
            key.stride(0), key.stride(1), key.stride(2),
            value.stride(0), value.stride(1), value.stride(2), L_kv,
            H_q, H_kv, D, block_size, budget, 1.0 / math.sqrt(float(D)), rc,
        )
        return
    pacc = torch.empty(B, H_q, split, D, dtype=torch.float32, device=q_c.device)
    pmd = torch.empty(B, H_q, split, 2, dtype=torch.float32, device=q_c.device)
    _chat_decode_attn_split[(B, H_q, split)](
        q_c, key, value, routes, pos32, pacc, pmd,
        key.stride(0), key.stride(1), key.stride(2),
        value.stride(0), value.stride(1), value.stride(2), L_kv,
        H_q, H_kv, D, block_size, budget, split,
        1.0 / math.sqrt(float(D)), rc,
    )
    _chat_decode_attn_combine[(B, H_q)](pacc, pmd, out, H_q, D, split)
