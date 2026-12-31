from __future__ import annotations

import math
from typing import Any, Optional, Protocol, TYPE_CHECKING, Literal

import torch
from jaxtyping import Float, Int
from torch import nn, Tensor
from torch.nn import functional as F
from transformers.activations import ACT2FN

from .utils_func import apply_rotary_pos_emb, precompute_freqs_cis, repeat_kv

HiddenAct = Literal["silu", "swish", "gelu", "gelu_new", "relu", "mish"]

# 下面的元组别名都先给元素起名：直接写 tuple[Float[...], Float[...]] 时，
# PyCharm 跨文件导入后不认它是类型
# RoPE 的 (cos, sin)，各 [seq, head_dim]
CosSinTable = Float[Tensor, "seq head_dim"]
PositionEmbeddings = tuple[CosSinTable, CosSinTable]

# KVCache 中单层的 k 或 v
KVTensor = Float[Tensor, "batch cached kv_heads head_dim"]

if TYPE_CHECKING:

    class CausalSDPA(Protocol):
        """F.scaled_dot_product_attention 在本模块中的形状约定（无缓存，query 与 key 长度相同）。

        输出是 A v，A = softmax(q kᵀ / √d + 因果掩码) 为 [B, h, T, T]；输出 dtype 同 q。
        """

        def __call__(
            self,
            query: Float[Tensor, "batch heads seq head_dim"],
            key: Float[Tensor, "batch heads seq head_dim"],
            value: Float[Tensor, "batch heads seq head_dim"],
            *,
            dropout_p: float,
            is_causal: bool,
        ) -> Float[Tensor, "batch heads seq head_dim"]: ...


# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏


class KVCache:
    """整个模型的 KV 缓存：每层一对 (k, v)，各 [B, P, h_kv, d]，P 为已缓存的位置数。

    k 已做过 QK-Norm 与 RoPE；k、v 都还没有复制 KV 头。
    """

    def __init__(self, num_layers: int) -> None:
        """建立 num_layers 层的空缓存。"""
        self._layers: list[Optional[tuple[KVTensor, KVTensor]]] = [None] * num_layers

    @property
    def seq_len(self) -> int:
        """已缓存的位置数 P。只在两次前向之间读取：前向途中各层长度不一致。"""
        first = self._layers[0]
        return 0 if first is None else first[0].shape[1]

    def __str__(self) -> str:
        """返回层数和已缓存位置数；非空时附上第 0 层 k 的形状、dtype 和设备。"""
        info = f"num_layers={len(self._layers)}, seq_len={self.seq_len}"
        first = self._layers[0]
        if first is not None:
            k = first[0]
            info += f", shape={tuple(k.shape)}, dtype={k.dtype}, device={k.device}"
        return f"KVCache({info})"

    def __repr__(self) -> str:
        return str(self)

    def append(
        self, layer_id: int, k: KVTensor, v: KVTensor
    ) -> tuple[KVTensor, KVTensor]:
        """把本次 T 个位置追加到第 layer_id 层（原地更新缓存）。

        Args:
            layer_id: 层编号，从 0 开始。
            k, v: 本次位置的 k、v，各 [B, T, h_kv, d]。

        Returns:
            该层全部的 (k, v)，各 [B, P + T, h_kv, d]。
        """
        past = self._layers[layer_id]
        if past is not None:
            k = torch.cat([past[0], k], dim=1)
            v = torch.cat([past[1], v], dim=1)
        self._layers[layer_id] = (k, v)
        return k, v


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


class RotaryEmbedding(nn.Module):
    """RoPE（旋转位置编码）的 cos / sin 表管理模块。

    内部持有两张形状均为 [max_position_embeddings, dim] 的 float32 非持久 buffer
    freqs_cos、freqs_sin（persistent=False，不写入 state_dict）。forward 按绝对位置
    切片返回 [seq_length, dim] 的 cos / sin，供 Attention 对 q、k 施加旋转。
    """

    # register_buffer 注册的属性，类型检查器推断不出，这里声明
    freqs_cos: Tensor
    freqs_sin: Tensor

    def __init__(
        self,
        *,
        dim: int,
        max_position_embeddings: int,
        rope_base: float = 1e6,
        rope_scaling: Optional[dict] = None,
    ) -> None:
        """
        Args:
            dim: 每个注意力头的维度 d，应为偶数。
            max_position_embeddings: 最大位置数（表的行数）。
            rope_base: RoPE 频率基数 θ_i = rope_base^(-2i/d)。
            rope_scaling: None 为标准 RoPE；否则为 YaRN 式缩放参数字典，
                含义见 precompute_freqs_cis。
        """
        super().__init__()
        # 建表参数只存一份，forward 里重算时复用
        self._table_args: dict[str, Any] = dict(
            dim=dim,
            end=max_position_embeddings,
            rope_base=rope_base,
            rope_scaling=rope_scaling,
        )
        freqs_cos, freqs_sin = precompute_freqs_cis(**self._table_args)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, start_pos: int, seq_length: int) -> PositionEmbeddings:
        """取绝对位置 start_pos..start_pos+seq_length-1 对应的 cos / sin 行。

        Args:
            start_pos: 起始绝对位置 P（通常等于 KV 缓存已有长度）。
            seq_length: 本次序列长度 T。

        Returns:
            (freqs_cos, freqs_sin)，各 [T, d]，float32，与模块的 buffer 同设备，
            对应绝对位置 P..P+T-1；调用方需保证 P + T ≤ max_position_embeddings。
        """
        if self.freqs_cos[0, 0] == 0:
            # meta-device 初始化（transformers>=5.x）会让非持久 buffer 变成全零，
            # 此时 buffer 已在目标设备上，重算后放回原设备
            freqs_cos, freqs_sin = precompute_freqs_cis(**self._table_args)
            self.freqs_cos = freqs_cos.to(self.freqs_cos.device)
            self.freqs_sin = freqs_sin.to(self.freqs_sin.device)
        return (
            self.freqs_cos[start_pos : start_pos + seq_length],
            self.freqs_sin[start_pos : start_pos + seq_length],
        )


class RotaryEmbedding2(nn.Module):
    """
    to understand what it is.
    """

    def __init__(self, dim: int, max_position: int):
        super().__init__()
        assert dim % 2 == 0, dim
        self.dim = dim
        self.max_position = max_position
        self._n_group = dim // 2

        min_freq = torch.pi / max_position / 2
        index = torch.arange(0, max_position, dtype=torch.float32)
        # 几何级数: 第 0 对为 1，最后一对为 min_freq
        omega = min_freq ** (torch.arange(self._n_group) / max(self._n_group - 1, 1))
        self.register_buffer(
            "_sin_group", torch.sin(omega * index[:, None]), persistent=False
        )
        # import matplotlib.pyplot as plt
        # plt.plot(self._sin_group[:10].numpy().T)
        # plt.show()
        self.register_buffer(
            "_cos_group", torch.cos(omega * index[:, None]), persistent=False
        )

    def forward(self, x: Float[Tensor, "B T D"], start_position: int = 0):
        b, t, d = x.shape
        assert d == self.dim
        assert start_position >= 0 and start_position + t <= self.max_position
        sin = self._sin_group[start_position : start_position + t][None, ...]
        cos = self._cos_group[start_position : start_position + t][None, ...]
        d1 = x[:, :, ::2]
        d2 = x[:, :, 1::2]
        o1 = d1 * cos - d2 * sin
        o2 = d1 * sin + d2 * cos
        return torch.stack((o1, o2), dim=-1).flatten(-2)


class Attention(nn.Module):
    """因果多头自注意力（GQA + QK-Norm + RoPE + KV 缓存）。

        q ∈ [B, T, h, d]，k、v ∈ [B, T, h_kv, d]
        q, k ← RoPE(RMSNorm(q)), RoPE(RMSNorm(k))
        out = o_proj(concat_heads(softmax(q kᵀ / √d + 掩码) v))

    权重: q_proj [H → h·d]、k_proj / v_proj [H → h_kv·d]、o_proj [h·d → H]（均无偏置），
    以及 q_norm / k_norm 的缩放 [d]。
    """

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        dropout: float,
        flash_attn: bool,
    ) -> None:
        """
        Args:
            layer_id: 层编号，用于在 KVCache 中定位本层。
            hidden_size: 输入和输出维度 H。
            num_attention_heads: 查询头数 h。
            num_key_value_heads: KV 头数 h_kv。h 必须能被 h_kv 整除
                （每个 KV 头服务 n_rep = h // h_kv 个查询头）。
            head_dim: 每个头的维度 d。
            rms_norm_eps: q_norm / k_norm 的 ε。
            dropout: 注意力权重和输出的 dropout 概率。
            flash_attn: 是否允许走 scaled_dot_product_attention 快速路径。
        """
        super().__init__()
        self.layer_id = layer_id
        self.num_key_value_heads = num_key_value_heads
        self.n_local_heads = num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(
            hidden_size, num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            num_attention_heads * self.head_dim, hidden_size, bias=False
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.dropout = dropout
        # 是否允许走 PyTorch 的 scaled_dot_product_attention 快速路径
        self.flash = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention") and flash_attn
        )

    def forward(
        self,
        x: Float[Tensor, "batch seq hidden"],
        position_embeddings: PositionEmbeddings,
        kv_cache: Optional[KVCache] = None,
        attention_mask: Optional[Int[Tensor, "batch total"]] = None,
    ) -> Float[Tensor, "batch seq hidden"]:
        """
        Args:
            x: [B, T, H]，本次要计算的位置（用缓存逐 token 生成时 T = 1）。
            position_embeddings: (cos, sin)，各 [T, d]，对应绝对位置 P..P+T-1。
            kv_cache: 已有 P 个位置的缓存，本次 T 个位置会原地追加进去；None 表示不用缓存（P = 0）。
            attention_mask: [B, L]（L = P + T），1 = 有效，0 = padding；整数或布尔。

        Returns:
            [B, T, H]。
        """
        bsz, seq_len, _ = x.shape
        xq, xk, xv = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
        )  # [B, T, h·d]，[B, T, h_kv·d] ×2
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)  # QK-Norm：逐头对长度 d 的向量归一化
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos=cos, sin=sin)
        # 追加到缓存并取回全部位置: k、v → [B, L, h_kv, d]。缓存里的 k 已归一化并旋转过，这里不再处理
        if kv_cache is not None:
            xk, xv = kv_cache.append(self.layer_id, xk, xv)
        total_len = xk.shape[1]  # L
        # 换成 [B, 头, 时间, d]；k、v 先把 h_kv 个头复制成 h 个
        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2),
        )
        # xq: b, h, T, d
        # 快速路径条件：没有历史位置（L = T，因果掩码是方阵）、T > 1、且没有任何被屏蔽的 token
        if (
            self.flash
            and (seq_len > 1)
            and (not self.is_causal or total_len == seq_len)
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            # 有历史位置时不能走这里：is_causal 按左上角对齐掩码，T = 1 的查询只会看到第 0 个 key
            sdpa: CausalSDPA = F.scaled_dot_product_attention
            output = sdpa(
                xq,
                xk,
                xv,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.is_causal,
            )
        else:
            # scores = q kᵀ / √d: [B, h, T, L]，float32
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            # 因果掩码只需加在最后 T 列（本次位置之间）：严格上三角置 -inf；前 P 列是过去，全部可见
            if self.is_causal:
                scores[:, :, :, -seq_len:] += torch.full(
                    (seq_len, seq_len), float("-inf"), device=scores.device
                ).triu(1)
            # padding 掩码 [B, L] → [B, 1, 1, L]，屏蔽处加 -1e9。可见列全被屏蔽的查询（左侧 padding 位置）
            # 会退化为均匀权重而不是 NaN，其输出应由下游的 mask 丢弃
            if attention_mask is not None:
                scores += (
                    1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)
                ) * -1e9
            output = (
                self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
            )  # [B, h, T, d]
        output = output.transpose(1, 2).reshape(
            bsz, seq_len, -1
        )  # 拼接各头: [B, T, h·d]
        output = self.resid_dropout(self.o_proj(output))  # [B, T, H]
        return output


class FeedForward(nn.Module):
    """门控前馈网络（SwiGLU 结构，默认激活 SiLU）:

        FFN(x) = W_down( σ(W_gate x) ⊙ (W_up x) )

    W_gate、W_up: H → I；W_down: I → H；均无偏置。σ = ACT2FN[hidden_act]。
    """

    def __init__(
        self, *, hidden_size: int, intermediate_size: int, hidden_act: HiddenAct
    ) -> None:
        """
        Args:
            hidden_size: 输入和输出维度 H。
            intermediate_size: 中间维度 I；MoE 专家传入 moe_intermediate_size。
            hidden_act: 激活函数名，见 HiddenAct。
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(
        self, x: Float[Tensor, "*batch hidden"]
    ) -> Float[Tensor, "*batch hidden"]:
        """x: [..., H] → [..., H]，中间结果为 [..., I]。在 MoE 中以 [n, H] 调用。"""
        intermediate_feature = self.act_fn(self.gate_proj(x)) * self.up_proj(x)

        return self.down_proj(intermediate_feature)


class MOEFeedForward(nn.Module):
    """稀疏专家混合前馈：路由器为每个 token 从 E = num_experts 个专家里选 K = num_experts_per_tok 个。

        p = softmax(W_router x) ∈ R^E
        y = Σ_{e ∈ top-K(p)} w_e · FFN_e(x)

    前向同时把负载均衡辅助损失写到 self.aux_loss（副作用，由 MiniMindModel 累加）。
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        moe_intermediate_size: int | None = None,
        num_experts: int,
        num_experts_per_tok: int,
        hidden_act: HiddenAct,
        norm_topk_prob: bool,
        router_aux_loss_coef: float,
    ) -> None:
        """建立路由器 gate [H → E]（无偏置）和 E 个 FeedForward 专家。

        Args:
            hidden_size: 输入和输出维度 H。
            intermediate_size: 稠密 FFN 的中间维度，只在 moe_intermediate_size 为 None（或 0）时使用。
            moe_intermediate_size: 每个专家的中间维度 I。
            num_experts: 专家总数 E。
            num_experts_per_tok: 每个 token 选的专家数 K，须 ≤ num_experts。
            hidden_act: 专家内部的激活函数名，见 HiddenAct。
            norm_topk_prob: True 时按 forward 的规则归一化 top-K 权重。
            router_aux_loss_coef: 负载均衡辅助损失系数 λ，0 表示不计。
        """
        super().__init__()
        self.moe_intermediate_size = moe_intermediate_size
        self.intermediate_size = intermediate_size
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.hidden_act = hidden_act
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.router_aux_loss_coef = router_aux_loss_coef

        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                FeedForward(
                    hidden_size=hidden_size,
                    intermediate_size=moe_intermediate_size or intermediate_size,
                    hidden_act=hidden_act,
                )
                for _ in range(num_experts)
            ]
        )
        self.act_fn = ACT2FN[hidden_act]

    def forward(
        self, x: Float[Tensor, "batch seq hidden"]
    ) -> Float[Tensor, "batch seq hidden"]:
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
        k = self.num_experts_per_tok  # 公式里的 K
        topk_weight, topk_idx = torch.topk(
            scores, k=k, dim=-1, sorted=False
        )  # 各 [n, K]
        if self.norm_topk_prob:
            if k > 1:
                topk_weight = topk_weight / (
                    topk_weight.sum(dim=-1, keepdim=True) + 1e-20
                )
            else:
                # w = p_top - stop_grad(p_top) + 1：前向恒为 1，反向 ∂w/∂θ = ∂p_top/∂θ。
                # p_top 由 x.detach() 重新计算，所以这条梯度只到路由器权重，不回传给 x
                top1 = torch.topk(
                    F.softmax(self.gate(x_flat.detach()), dim=-1),
                    k=1,
                    dim=-1,
                    sorted=False,
                )[0]
                topk_weight = (
                    top1 - top1.detach() + 1.0
                )  # k=1: 1.0 forward on purpose, gradient via straight-through
        y = torch.zeros_like(x_flat)  # [n, H]
        for i, expert in enumerate(self.experts):
            mask = topk_idx == i  # [n, K]，每行至多一个 True
            if mask.any():
                token_idx = (
                    mask.any(dim=-1).nonzero().flatten()
                )  # 路由到专家 i 的 token 下标: [n_i]
                weight = topk_weight[mask].view(
                    -1, 1
                )  # [n_i, 1]；按行优先取出，顺序与 token_idx 一致
                # y[token_idx] += w · FFN_i(x[token_idx])
                y.index_add_(
                    0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype)
                )
            elif self.training:
                # 本批没有 token 选中专家 i：加 0·Σθ_i 让它仍在计算图里（DDP 要求参数都参与反向）。
                # 这样其梯度是全零张量而非 None，AdamW 仍会对它做权重衰减和动量更新
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.router_aux_loss_coef > 0:
            # f_e = 选中专家 e 的 token 比例（Σ_e f_e = K），p̄_e = 路由概率对所有 token 的均值（含 padding）
            #     aux = λ · E · Σ_e f_e · p̄_e
            # 完全均衡时为 λ·K；K = 1 且全部集中到一个专家时为 λ·E。
            # f 来自离散下标、没有梯度，梯度只经 p̄ 回到路由器和 x
            # NOTE(review): 这里没有用 attention_mask，padding token 也计入负载均衡统计。
            load = (
                F.one_hot(topk_idx, self.num_experts).float().mean(0)
            )  # [K, E]，对 K 求和即 f
            self.aux_loss = (
                (load * scores.mean(0)).sum()
                * self.num_experts
                * self.router_aux_loss_coef
            )
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()  # 评估时或 λ = 0：标量 0
        return y.view(batch_size, seq_len, hidden_dim)


class MiniMindBlock(nn.Module):
    """Pre-Norm Transformer 层:

    h = x + Attn(RMSNorm(x))
    y = h + FFN(RMSNorm(h))        # FFN 为 FeedForward 或 MOEFeedForward
    """

    def __init__(
        self,
        layer_id: int,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        dropout: float,
        flash_attn: bool,
        intermediate_size: int,
        hidden_act: HiddenAct,
        use_moe: bool,
        moe_intermediate_size: int | None,
        num_experts: int,
        num_experts_per_tok: int,
        norm_topk_prob: bool,
        router_aux_loss_coef: float,
    ) -> None:
        """构造自注意力、两处残差分支的 RMSNorm 和前馈网络。

        Args:
            layer_id: 层编号，用于在 KVCache 中定位本层。
            hidden_size: 输入和输出的隐藏维度 H。
            num_attention_heads: 查询头数 h，须能被 KV 头数整除。
            num_key_value_heads: KV 头数 h_kv；等于 h 时为普通多头注意力。
            head_dim: 每个头的维度 d，须与 RoPE 表的最后一维一致。
            rms_norm_eps: Q/K 和两处残差分支的 RMSNorm 共用的 ε。
            dropout: 注意力权重和注意力输出的 dropout 概率。
            flash_attn: 是否允许使用 scaled_dot_product_attention 快速路径。
            intermediate_size: 稠密 FFN 的中间维度，也是专家宽度的回退值。
            hidden_act: 稠密 FFN 或专家使用的激活函数名。
            use_moe: True 时使用 MoE 前馈层，以下专家参数仅在此时生效。
            moe_intermediate_size: 专家中间维度；None 或 0 时使用 intermediate_size。
            num_experts: 专家总数。
            num_experts_per_tok: 每个 token 选中的专家数，须在 1 到 num_experts 之间。
            norm_topk_prob: 是否按 MOEFeedForward 的规则归一化选中专家的权重。
            router_aux_loss_coef: 负载均衡辅助损失系数，0 表示不计。
        """
        super().__init__()
        self.self_attn = Attention(
            layer_id=layer_id,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            dropout=dropout,
            flash_attn=flash_attn,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = (
            FeedForward(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=hidden_act,
            )
            if not use_moe
            else MOEFeedForward(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                moe_intermediate_size=moe_intermediate_size,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_act=hidden_act,
                norm_topk_prob=norm_topk_prob,
                router_aux_loss_coef=router_aux_loss_coef,
            )
        )

    def forward(
        self,
        hidden_states: Float[Tensor, "batch seq hidden"],
        position_embeddings: PositionEmbeddings,
        kv_cache: Optional[KVCache] = None,
        attention_mask: Optional[Int[Tensor, "batch total"]] = None,
    ) -> Float[Tensor, "batch seq hidden"]:
        """依次应用 Pre-Norm 注意力和 Pre-Norm 前馈网络，并各自加回残差。

        Args:
            hidden_states: 本次处理的隐藏状态 [B, T, H]，不会被原地修改。
            position_embeddings: 当前 T 个位置的 RoPE (cos, sin)，各为 [T, d]。
            kv_cache: 见 Attention.forward。
            attention_mask: [B, P + T]，1 表示有效，0 表示 padding。

        Returns:
            [B, T, H]。
        """
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            kv_cache,
            attention_mask,
        )
        hidden_states += residual  # 原地加在注意力输出上: h = x + Attn(norm(x))
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )  # h + FFN(norm(h))
        return hidden_states
