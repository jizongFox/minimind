"""MiniMind 模型：RMSNorm、RoPE（可选 YaRN 缩放）、分组查询注意力、SwiGLU / MoE 前馈、因果语言模型与生成。

形状记号:
    B = batch，T = 本次输入的序列长度，P = KV 缓存中已有的长度，L = P + T；
    H = hidden_size，V = vocab_size，h = num_attention_heads，h_kv = num_key_value_heads，
    d = head_dim，I = intermediate_size，E = num_experts。

本文件会被 convert_model.py 原样导出给 ``trust_remote_code=True`` 使用，因此 jaxtyping 只做可选导入，
注解全部延迟求值（PEP 563）。形状注解仅作说明和静态阅读用，运行时不检查。
"""
from __future__ import annotations

import math, torch, torch.nn.functional as F
from typing import TYPE_CHECKING, Any, Optional, Union
from torch import nn, Tensor
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

try:  # 必须放在 try 里：transformers 的 check_imports 会把其他位置的 import 当作导出模型的硬依赖
    from jaxtyping import Float, Int, Shaped
except ImportError:
    pass

if TYPE_CHECKING:
    from transformers.cache_utils import Cache
    from transformers.generation.streamers import BaseStreamer

    # 单层 KV 缓存 (k, v)；k 已做过 QK-Norm 与 RoPE。输入缓存长度为 past，拼上本次位置后为 total = past + seq
    PastKeyValue = tuple[Float[Tensor, "batch past kv_heads head_dim"], Float[Tensor, "batch past kv_heads head_dim"]]
    PresentKeyValue = tuple[Float[Tensor, "batch total kv_heads head_dim"], Float[Tensor, "batch total kv_heads head_dim"]]

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class MiniMindConfig(PretrainedConfig):
    """MiniMind 超参数。

    派生默认值（均可用 kwargs 覆盖）:
        head_dim = hidden_size // num_attention_heads     （默认 768 // 8 = 96）
        intermediate_size = ⌈hidden_size · π / 64⌉ · 64    （默认 2432）
        moe_intermediate_size = intermediate_size

    这里没有读取的 kwargs（如部分脚本传入的 max_seq_len）只会被 PretrainedConfig 存成属性，
    模型本身不使用；可处理的最大长度由 max_position_embeddings（RoPE 表行数）决定。
    """

    model_type = "minimind"
    def __init__(self, hidden_size: int = 768, num_hidden_layers: int = 8, use_moe: bool = False, **kwargs: Any) -> None:
        """
        Args:
            hidden_size: 隐藏层维度 H。
            num_hidden_layers: Transformer 层数。
            use_moe: True 时每层前馈网络换成 MOEFeedForward。
            **kwargs: 其余超参数（默认值见函数体）以及 PretrainedConfig 的通用参数。
        """
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        # RoPE 基数：第 i 对维度的角频率 θ_i = rope_theta^(-2i/d)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        # True 时按下面的 YaRN 参数缩放低频分量（见 precompute_freqs_cis）
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        # True：每 token 专家数 > 1 时把 top-k 权重归一到和为 1；等于 1 时前向权重恒为 1（直通估计）
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        # MoE 负载均衡辅助损失系数 λ（见 MOEFeedForward.forward）
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    """RMSNorm：只按均方根缩放，不减均值、无偏置。

        y = w ⊙ x / sqrt(mean_d(x_d²) + ε)

    在最后一维上归一化；w 是可学习缩放，形状 [dim]，初值全 1。
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        """
        Args:
            dim: 归一化的最后一维大小。
            eps: 开方前加到均方上的 ε；模型内实际传入 config.rms_norm_eps（默认 1e-6）。
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x: Float[Tensor, "*batch dim"]) -> Float[Tensor, "*batch dim"]:
        """返回 x / sqrt(mean(x², 最后一维) + ε)，不含缩放 w；形状与 dtype 同输入。"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Float[Tensor, "*batch dim"]) -> Float[Tensor, "*batch dim"]:
        """
        Args:
            x: [..., dim]。

        Returns:
            [..., dim]，dtype 同 x。归一化在 float32 中计算，乘以 w 后再转回 x 的 dtype。
        """
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: Optional[dict] = None) -> tuple[Float[Tensor, "positions dim"], Float[Tensor, "positions dim"]]:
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
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0  # θ: [dim/2]
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            # inv_dim(b)：在长度 orig_max 内恰好转 b 圈的频率下标 i（可为小数）。
            # 解 orig_max · θ_i = 2πb  ⇒  i = dim · ln(orig_max / (2πb)) / (2 · ln rope_base)
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            # i ≤ low 的高频（至少 β_fast 圈）保持不变；i ≥ high 的低频（至多 β_slow 圈）频率除以 factor；中间线性过渡
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)  # γ: [dim/2]
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)  # 位置 m: [end]
    freqs = torch.outer(t, freqs).float()  # 旋转角 m·θ_i: [end, dim/2]
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor  # [end, dim]
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor  # [end, dim]
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(
    q: Float[Tensor, "batch seq heads head_dim"],
    k: Float[Tensor, "batch seq kv_heads head_dim"],
    cos: Float[Tensor, "seq head_dim"],
    sin: Float[Tensor, "seq head_dim"],
    unsqueeze_dim: int = 1,
) -> tuple[Float[Tensor, "batch seq heads head_dim"], Float[Tensor, "batch seq kv_heads head_dim"]]:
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
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: Shaped[Tensor, "batch seq kv_heads head_dim"], n_rep: int) -> Shaped[Tensor, "batch seq heads head_dim"]:
    """分组查询注意力（GQA）：把每个 KV 头连续复制 n_rep 次，使 KV 头数等于查询头数。

    Args:
        x: [B, L, h_kv, d]。
        n_rep: h // h_kv。

    Returns:
        [B, L, h_kv · n_rep, d]，第 j 个输出头取自第 j // n_rep 个 KV 头。
        n_rep == 1 时原样返回 x（同一张量），否则返回复制出的新张量。
    """
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    # [B, L, h_kv, 1, d] → expand [B, L, h_kv, n_rep, d] → reshape [B, L, h_kv·n_rep, d]
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    """因果多头自注意力（GQA + QK-Norm + RoPE + KV 缓存）。

        q ∈ [B, T, h, d]，k、v ∈ [B, T, h_kv, d]
        q, k ← RoPE(RMSNorm(q)), RoPE(RMSNorm(k))
        out = o_proj(concat_heads(softmax(q kᵀ / √d + 掩码) v))

    权重: q_proj [H → h·d]、k_proj / v_proj [H → h_kv·d]、o_proj [h·d → H]（均无偏置），
    以及 q_norm / k_norm 的缩放 [d]。
    """

    def __init__(self, config: MiniMindConfig) -> None:
        """h 必须能被 h_kv 整除（每个 KV 头服务 n_rep = h // h_kv 个查询头）。"""
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        # 是否允许走 PyTorch 的 scaled_dot_product_attention 快速路径
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(
        self,
        x: Float[Tensor, "batch seq hidden"],
        position_embeddings: tuple[Float[Tensor, "seq head_dim"], Float[Tensor, "seq head_dim"]],
        past_key_value: Optional[PastKeyValue] = None,
        use_cache: bool = False,
        attention_mask: Optional[Int[Tensor, "batch total"]] = None,
    ) -> tuple[Float[Tensor, "batch seq hidden"], Optional[PresentKeyValue]]:
        """
        Args:
            x: [B, T, H]，本次要计算的位置（用缓存逐 token 生成时 T = 1）。
            position_embeddings: (cos, sin)，各 [T, d]，对应绝对位置 P..P+T-1。
            past_key_value: (k, v)，各 [B, P, h_kv, d]；k 已做过 QK-Norm 与 RoPE。
            use_cache: True 时返回拼接后的 (k, v) 供下一步使用。
            attention_mask: [B, L]（L = P + T），1 = 有效，0 = padding；整数或布尔。

        Returns:
            (output, present)：output 为 [B, T, H]；present 是各 [B, L, h_kv, d] 的 (k, v)
            （复制 KV 头之前），use_cache=False 时为 None。
        """
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)  # [B, T, h·d]，[B, T, h_kv·d] ×2
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)  # QK-Norm：逐头对长度 d 的向量归一化
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        # 沿时间维拼接缓存: k、v → [B, L, h_kv, d]。缓存里的 k 已归一化并旋转过，这里不再处理
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        # 换成 [B, 头, 时间, d]；k、v 先把 h_kv 个头复制成 h 个
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # 快速路径条件：无缓存（L = T，因果掩码是方阵）、T > 1、且没有任何被屏蔽的 token
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # scores = q kᵀ / √d: [B, h, T, L]，float32
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            # 因果掩码只需加在最后 T 列（本次位置之间）：严格上三角置 -inf；前 P 列是过去，全部可见
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            # padding 掩码 [B, L] → [B, 1, 1, L]，屏蔽处加 -1e9。可见列全被屏蔽的查询（左侧 padding 位置）
            # 会退化为均匀权重而不是 NaN，其输出应由下游的 mask 丢弃
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv  # [B, h, T, d]
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)  # 拼接各头: [B, T, h·d]
        output = self.resid_dropout(self.o_proj(output))  # [B, T, H]
        return output, past_kv

class FeedForward(nn.Module):
    """门控前馈网络（SwiGLU 结构，默认激活 SiLU）:

        FFN(x) = W_down( σ(W_gate x) ⊙ (W_up x) )

    W_gate、W_up: H → I；W_down: I → H；均无偏置。σ = ACT2FN[config.hidden_act]。
    """

    def __init__(self, config: MiniMindConfig, intermediate_size: Optional[int] = None) -> None:
        """intermediate_size 为 None（或 0）时用 config.intermediate_size；MoE 专家传入 moe_intermediate_size。"""
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: Float[Tensor, "*batch hidden"]) -> Float[Tensor, "*batch hidden"]:
        """x: [..., H] → [..., H]，中间结果为 [..., I]。在 MoE 中以 [n, H] 调用。"""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    """稀疏专家混合前馈：路由器为每个 token 选 K = num_experts_per_tok 个专家。

        p = softmax(W_router x) ∈ R^E
        y = Σ_{e ∈ top-K(p)} w_e · FFN_e(x)

    前向同时把负载均衡辅助损失写到 self.aux_loss（副作用，由 MiniMindModel 累加）。
    """

    def __init__(self, config: MiniMindConfig) -> None:
        """建立路由器 gate [H → E]（无偏置）和 E 个 FeedForward 专家。"""
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: Float[Tensor, "batch seq hidden"]) -> Float[Tensor, "batch seq hidden"]:
        """
        专家权重 w:
            norm_topk_prob 且 K > 1:  w_e = p_e / (Σ_{top-K} p + 1e-20)
            norm_topk_prob 且 K = 1:  前向 w = 1（直通估计，见函数内注释）
            否则:                      w_e = p_e

        Args:
            x: [B, T, H]，需内存连续（用 view 展平）。

        Returns:
            [B, T, H]，dtype 同 x。副作用：设置标量 self.aux_loss。
        """
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)  # [n, H]，n = B·T
        scores = F.softmax(self.gate(x_flat), dim=-1)  # p: [n, E]
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)  # 各 [n, K]
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1: 
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                # w = p_top - stop_grad(p_top) + 1：前向恒为 1，反向 ∂w/∂θ = ∂p_top/∂θ。
                # p_top 由 x.detach() 重新计算，所以这条梯度只到路由器权重，不回传给 x
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        y = torch.zeros_like(x_flat)  # [n, H]
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)  # [n, K]，每行至多一个 True
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()  # 路由到专家 i 的 token 下标: [n_i]
                weight = topk_weight[mask].view(-1, 1)  # [n_i, 1]；按行优先取出，顺序与 token_idx 一致
                # y[token_idx] += w · FFN_i(x[token_idx])
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                # 本批没有 token 选中专家 i：加 0·Σθ_i 让它仍在计算图里（DDP 要求参数都参与反向）。
                # 这样其梯度是全零张量而非 None，AdamW 仍会对它做权重衰减和动量更新
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            # f_e = 选中专家 e 的 token 比例（Σ_e f_e = K），p̄_e = 路由概率对所有 token 的均值（含 padding）
            #     aux = λ · E · Σ_e f_e · p̄_e
            # 完全均衡时为 λ·K；K = 1 且全部集中到一个专家时为 λ·E。
            # f 来自离散下标、没有梯度，梯度只经 p̄ 回到路由器和 x
            # NOTE(review): 这里没有用 attention_mask，padding token 也计入负载均衡统计。
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)  # [K, E]，对 K 求和即 f
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()  # 评估时或 λ = 0：标量 0
        return y.view(batch_size, seq_len, hidden_dim)

class MiniMindBlock(nn.Module):
    """Pre-Norm Transformer 层:

        h = x + Attn(RMSNorm(x))
        y = h + FFN(RMSNorm(h))        # FFN 为 FeedForward 或 MOEFeedForward
    """

    def __init__(self, layer_id: int, config: MiniMindConfig) -> None:
        """layer_id 目前未使用。"""
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(
        self,
        hidden_states: Float[Tensor, "batch seq hidden"],
        position_embeddings: tuple[Float[Tensor, "seq head_dim"], Float[Tensor, "seq head_dim"]],
        past_key_value: Optional[PastKeyValue] = None,
        use_cache: bool = False,
        attention_mask: Optional[Int[Tensor, "batch total"]] = None,
    ) -> tuple[Float[Tensor, "batch seq hidden"], Optional[PresentKeyValue]]:
        """参数含义同 Attention.forward。返回 ([B, T, H], present_key_value)，不原地修改输入。"""
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual  # 原地加在注意力输出上: h = x + Attn(norm(x))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))  # h + FFN(norm(h))
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    """不含输出头的主干：词嵌入 → N × MiniMindBlock → RMSNorm。

    RoPE 的 cos / sin 表是非持久 buffer（不写入 state_dict），形状 [max_position_embeddings, d]。
    """

    def __init__(self, config: MiniMindConfig) -> None:
        """按 config 建立词嵌入 [V, H]、各层和 RoPE 表。"""
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
        self,
        input_ids: Int[Tensor, "batch seq"],
        attention_mask: Optional[Int[Tensor, "batch total"]] = None,
        past_key_values: Union[Cache, list[Optional[PastKeyValue]], None] = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> tuple[Float[Tensor, "batch seq hidden"], list[Optional[PresentKeyValue]], Float[Tensor, ""]]:
        """
        Args:
            input_ids: [B, T] token id（使用缓存时只传新 token）。
            attention_mask: [B, P+T]，语义同 Attention.forward。
            past_key_values: 长度为层数的列表，每项是 (k, v) 或 None。传入 Hugging Face 的
                Cache 对象（带 .layers 属性）会被直接丢弃，按无缓存处理。
            use_cache: 是否返回每层的 (k, v)。
            **kwargs: 忽略。

        Returns:
            (hidden_states, presents, aux_loss):
                hidden_states: [B, T, H]，已过最终 RMSNorm；
                presents: 长度等于层数的列表；
                aux_loss: 标量，各 MoE 层 aux_loss 之和（非 MoE 时为 0）。
        """
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0  # P
        hidden_states = self.dropout(self.embed_tokens(input_ids))  # [B, T, H]
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        # 绝对位置 P..P+T-1 对应的行，各 [T, d]；要求 P + T ≤ max_position_embeddings
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    """因果语言模型：MiniMindModel + 线性输出头 lm_head [H → V]。

    tie_word_embeddings=True 时 lm_head.weight 与词嵌入是同一个参数 [V, H]，两处梯度相加。
    """

    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: Optional[MiniMindConfig] = None) -> None:
        """config 为 None 时使用默认超参数。"""
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()

    def forward(
        self,
        input_ids: Int[Tensor, "batch seq"],
        attention_mask: Optional[Int[Tensor, "batch total"]] = None,
        past_key_values: Union[Cache, list[Optional[PastKeyValue]], None] = None,
        use_cache: bool = False,
        logits_to_keep: Union[int, Int[Tensor, " keep"]] = 0,
        labels: Optional[Int[Tensor, "batch seq"]] = None,
        **kwargs: Any,
    ) -> MoeCausalLMOutputWithPast:
        """
        Args:
            input_ids, attention_mask, past_key_values, use_cache: 见 MiniMindModel.forward。
            logits_to_keep: 整数 n 表示只对最后 n 个位置算 logits（0 = 全部）；也可传位置下标张量。
            labels: [B, T]，与 input_ids 对齐（未移位），-100 处不计损失。需要 logits_to_keep = 0。

        Returns:
            MoeCausalLMOutputWithPast:
                loss: None，或标量交叉熵
                    mean_{(b,t): y[b,t+1] ≠ -100}  -log softmax(logits[b,t])[y[b,t+1]]
                    位置 t 预测第 t+1 个 token，在整个 batch 的有效 token 上取平均（不是先按序列平均）。
                    整个 batch 没有任何有效标签时为 NaN。
                aux_loss: MoE 负载均衡损失，不包含在 loss 里，需调用方相加。
                logits: [B, keep, V]。
                past_key_values: 长度等于层数的列表。
                hidden_states: 最后一层归一化输出 [B, T, H]（不是 HF 惯例的逐层元组）。
        """
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # logits_to_keep = n → slice(-n, None)；n = 0 时即 slice(0, None)，保留全部
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])  # [B, keep, V]
        loss = None
        if labels is not None:
            # 错位对齐: logits[:, t] 对应 labels[:, t+1]
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()  # [B, T-1, V]，[B, T-1]
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(
        self,
        inputs: Optional[Int[Tensor, "batch prompt"]] = None,
        attention_mask: Optional[Int[Tensor, "batch prompt"]] = None,
        max_new_tokens: int = 8192,
        temperature: float = 0.85,
        top_p: float = 0.85,
        top_k: int = 50,
        eos_token_id: Optional[int] = 2,
        streamer: Optional[BaseStreamer] = None,
        use_cache: bool = True,
        num_return_sequences: int = 1,
        do_sample: bool = True,
        repetition_penalty: float = 1.0,
        **kwargs: Any,
    ) -> Union[Int[Tensor, "rows total"], dict[str, Any]]:
        """自回归生成（覆盖 GenerationMixin.generate，只实现下列参数）。

        每一步: z = 末位置 logits / temperature → 重复惩罚 → top-k → top-p → 采样或贪心。

        Args:
            inputs: [B, P] 左侧 padding 的 prompt；也可用关键字 input_ids 传入（优先）。
            attention_mask: [B, P]，1 = 有效，0 = padding。
            max_new_tokens: 最多生成步数。
            temperature: 采样温度，必须是有限正数；do_sample=False 时不使用。
            top_p: nucleus 阈值，≥ 1 时关闭。
            top_k: 只保留最大的 top_k 个 logit，≤ 0 时关闭。
            eos_token_id: 某行生成 EOS 后，该行后续都填 EOS；所有行结束即停止。None 关闭。
            streamer: 先接收整个 prompt，之后每步接收 [B, 1] 的新 token。
            use_cache: 是否使用 KV 缓存（False 时每步重算整个序列）。
            num_return_sequences: 整批复制 n 次，行顺序为 b0, b1, …, b0, b1, …
                （与 HF 的同一样本相邻排列不同）。
            do_sample: True 采样，False 取 argmax。
            repetition_penalty: r ≠ 1 时，对该行出现过的 token（含 prompt）: z > 0 → z / r，否则 z · r。
            **kwargs: 这里只使用 input_ids、past_key_values、return_kv；其余传给 forward，
                而 forward 忽略不认识的参数，因此 pad_token_id、max_length 等没有效果。

        Returns:
            [B·n, P + 新增长度] 的 token id（inference tensor）；return_kv=True 时返回
            {'generated_ids': 上述张量, 'past_kv': 缓存}。

        Raises:
            ValueError: do_sample=True 且 temperature 不是有限正数。
        """
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        # NOTE(review): repeat 得到 b0,b1,b0,b1，而 HF generate 是 b0,b0,b1,b1（已实测）；
        #              按 HF 顺序解析多条结果会对错样本。
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)  # 各行是否已出 EOS
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0  # 缓存覆盖的长度
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)  # 只喂缓存之后的 token
            # 为即将生成的 token 追加一列 1，使下一步的掩码长度等于 L
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]  # z: [B·n, V]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                # 小于第 top_k 大 logit 的置 -inf（与之并列的保留）
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                # mask[j]: 概率降序前 j+1 项累计 > top_p。右移一位后，使累计首次超过阈值的
                # 那个 token 仍被保留；再按 sorted_indices 写回词表原顺序
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)  # [B·n, 1]
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids
