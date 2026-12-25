from __future__ import annotations

import math
from typing import Optional

import torch
from jaxtyping import Float, Shaped
from torch import Tensor


def precompute_freqs_cis(
        dim: int,
        end: int = int(32 * 1024),
        rope_base: float = 1e6,
        rope_scaling: Optional[dict] = None,
) -> tuple[Float[Tensor, "positions dim"], Float[Tensor, "positions dim"]]:
    """预计算 RoPE 的 cos / sin 表。

    对 i = 0..dim/2-1：角频率 θ_i = rope_base^(-2i/dim)，位置 m 的旋转角为 m·θ_i。
    表的第 i 列与第 i + dim/2 列相同（拼了两份），配合 apply_rotary_pos_emb 里的 rotate_half。

    Args:
        dim: 每个注意力头的维度 d，应为偶数。
        end: 位置数（表的行数）。
        rope_base: 频率基数。
        rope_scaling: None 为标准 RoPE；否则做 YaRN 式频率缩放（见函数内注释），读取键
            original_max_position_embeddings、factor、beta_fast、beta_slow、attention_factor。
            频率只在 end > original_max_position_embeddings 时改变；attention_factor 只要传了
            rope_scaling 就会乘到 cos / sin 上。

    Returns:
        (freqs_cos, freqs_sin)，各 [end, dim]，float32。
    """
    freqs, attn_factor = (
        1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)),
        1.0,
    )  # θ: [dim/2]
    if (
            rope_scaling is not None
    ):  # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )
        if end / orig_max > 1.0:
            # inv_dim(b)：在长度 orig_max 内恰好转 b 圈的频率下标 i（可为小数）。
            # 解 orig_max · θ_i = 2πb  ⇒  i = dim · ln(orig_max / (2πb)) / (2 · ln rope_base)
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (
                    2 * math.log(rope_base)
            )
            # i ≤ low 的高频（至少 β_fast 圈）保持不变；i ≥ high 的低频（至多 β_slow 圈）频率除以 factor；中间线性过渡
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(
                math.ceil(inv_dim(beta_slow)), dim // 2 - 1
            )
            ramp = torch.clamp(
                (torch.arange(dim // 2, device=freqs.device).float() - low)
                / max(high - low, 0.001),
                0,
                1,
            )  # γ: [dim/2]
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)  # 位置 m: [end]
    freqs = torch.outer(t, freqs).float()  # 旋转角 m·θ_i: [end, dim/2]
    freqs_cos = (
            torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    )  # [end, dim]
    freqs_sin = (
            torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    )  # [end, dim]
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(
        q: Float[Tensor, "batch seq heads head_dim"],
        k: Float[Tensor, "batch seq kv_heads head_dim"],
        *,
        cos: Float[Tensor, "seq head_dim"],
        sin: Float[Tensor, "seq head_dim"],
        unsqueeze_dim: int = 1,
) -> tuple[
    Float[Tensor, "batch seq heads head_dim"],
    Float[Tensor, "batch seq kv_heads head_dim"],
]:
    """对 q、k 施加旋转位置编码。

    每个头的向量按 (x_j, x_{j+d/2}) 配对，在位置 m 上做角度 m·θ_j 的二维旋转（j = 0..d/2-1）:
        x'_j       = x_j · cos(mθ_j)       - x_{j+d/2} · sin(mθ_j)
        x'_{j+d/2} = x_{j+d/2} · cos(mθ_j) + x_j · sin(mθ_j)
    即 x' = x ⊙ cos + rotate_half(x) ⊙ sin。

    Args:
        q: [B, T, h, d]。
        k: [B, T, h_kv, d]（与缓存拼接之前，只含本次的 T 个位置）。
        cos, sin: [T, d]，本次位置对应的表行；在 batch 维和头维上广播。
        unsqueeze_dim: cos / sin 插入头维的位置。

    Returns:
        (q_rot, k_rot)，形状与 dtype 分别同 q、k。
    """

    def rotate_half(x: Float[Tensor, "*batch dim"]) -> Float[Tensor, "*batch dim"]:
        """(x₁, x₂) → (-x₂, x₁)，x₁、x₂ 是最后一维的前后两半。"""
        return torch.cat(
            (-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1
        )

    q_embed = (
            (q * cos.unsqueeze(unsqueeze_dim))
            + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    ).to(q.dtype)
    k_embed = (
            (k * cos.unsqueeze(unsqueeze_dim))
            + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    ).to(k.dtype)
    return q_embed, k_embed


def repeat_kv(
        x: Shaped[Tensor, "batch seq kv_heads head_dim"], n_rep: int
) -> Shaped[Tensor, "batch seq heads head_dim"]:
    """分组查询注意力（GQA）：把每个 KV 头连续复制 n_rep 次，使 KV 头数等于查询头数。

    Args:
        x: [B, L, h_kv, d]。
        n_rep: h // h_kv。

    Returns:
        [B, L, h_kv · n_rep, d]，第 j 个输出头取自第 j // n_rep 个 KV 头。
        n_rep == 1 时原样返回 x（同一张量），否则返回复制出的新张量。
    """
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    # [B, L, h_kv, 1, d] → expand [B, L, h_kv, n_rep, d] → reshape [B, L, h_kv·n_rep, d]
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )
