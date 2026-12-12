import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    # Transformers 4.57 scans even type-only imports in exported model files.
    # It treats imports inside try blocks as optional dependencies.
    try:
        from jaxtyping import Bool, Float, Int32, Int64, Num
    except ImportError:
        raise
    from torch import Tensor
    from transformers.cache_utils import Cache
    from transformers.generation.streamers import BaseStreamer

    TokenIds = Int32[Tensor, "batch seq"] | Int64[Tensor, "batch seq"]
    GeneratedIds = Int32[Tensor, "expanded_batch output_seq"] | Int64[Tensor, "expanded_batch output_seq"]
    Hidden = Float[Tensor, "batch seq hidden"]
    RotaryTables = tuple[Float[Tensor, "positions head_dim"], Float[Tensor, "positions head_dim"]]
    Mask = Bool[Tensor, "batch total_seq"] | Num[Tensor, "batch total_seq"]
    PastKV = Float[Tensor, "batch past_seq kv_heads head_dim"]
    PresentKV = Float[Tensor, "batch total_seq kv_heads head_dim"]
    PastCache = tuple[PastKV, PastKV]
    PresentCache = tuple[PresentKV, PresentKV]

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size: int = 768, num_hidden_layers: int = 8, use_moe: bool = False, **kwargs: Any) -> None:
        """Set the residual width, decoder depth, and expert routing mode.

        Keyword overrides configure attention, feed-forward layers, token IDs,
        and RoPE, and are also forwarded to the Transformers config.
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
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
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
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        """Initialize one unit gain per feature and store the RMS stabilizer."""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x: 'Float[Tensor, "*leading features"]') -> 'Float[Tensor, "*leading features"]':
        """Compute x / sqrt(mean(x²) + eps) along the last axis, preserving shape."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: 'Float[Tensor, "*leading features"]') -> 'Float[Tensor, "*leading features"]':
        """Normalize (*leading, features) in float32, apply gain, and cast back."""
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(
    dim: int, end: int = int(32 * 1024), rope_base: float = 1e6,
    rope_scaling: dict[str, float | str] | None = None,
) -> 'RotaryTables':
    """Return float32 cosine and sine tables of shape (end, dim) for even dim.

    Pair index i has angular frequency rope_base ** (-2i/dim). With scaling
    enabled beyond the original context length, a clamped ramp blends that
    frequency with frequency / factor. Both tables include attention_factor.
    """
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            # Map a rotation count b over orig_max positions to a frequency index.
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(
    q: 'Float[Tensor, "*q_axes head_dim"]', k: 'Float[Tensor, "*k_axes head_dim"]',
    cos: 'Float[Tensor, "seq head_dim"]', sin: 'Float[Tensor, "seq head_dim"]', unsqueeze_dim: int = 1,
) -> 'tuple[Float[Tensor, "*q_axes head_dim"], Float[Tensor, "*k_axes head_dim"]]':
    """Rotate Q and K without changing their shapes or dtypes.

    The decoder passes (batch, seq, heads, head_dim) with potentially different
    Q and K head counts. The (seq, head_dim) tables gain a singleton head axis
    at unsqueeze_dim and broadcast over batch and heads.
    """
    def rotate_half(x: 'Float[Tensor, "*leading head_dim"]') -> 'Float[Tensor, "*leading head_dim"]':
        """Map the two feature halves (u, v) to (-v, u), preserving shape."""
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: 'Float[Tensor, "batch seq kv_heads head_dim"]', n_rep: int) -> 'Float[Tensor, "batch seq repeated_heads head_dim"]':
    """Repeat each KV head n_rep times, mapping (B, T, H, D) to (B, T, H*n_rep, D)."""
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig) -> None:
        """Build grouped-query projections, per-head norms, and dropout layers."""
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
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(
        self, x: 'Hidden', position_embeddings: 'RotaryTables',
        past_key_value: 'PastCache | None' = None, use_cache: bool = False,
        attention_mask: 'Mask | None' = None,
    ) -> 'tuple[Hidden, PresentCache | None]':
        """Apply causal grouped-query attention to x (batch, seq, hidden).

        RoPE tables each have shape (seq, head_dim). The optional past K/V
        each have shape (batch, past_seq, kv_heads, head_dim). The optional
        0/1 mask covers (batch, past_seq + seq), with 1 for a visible key.
        Returns projected states of the input shape and, when use_cache is
        true, K/V with cached and new positions concatenated along axis 1.
        The explicit path normalizes QKᵀ / sqrt(head_dim) across keys.
        """
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int | None = None) -> None:
        """Build a gated MLP with an optional intermediate-width override."""
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: 'Float[Tensor, "*leading hidden"]') -> 'Float[Tensor, "*leading hidden"]':
        """Project act(gate(x)) * up(x) back to (*leading, hidden)."""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig) -> None:
        """Build a token router and independent gated feed-forward experts."""
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: 'Hidden') -> 'Hidden':
        """Route (batch, seq, hidden) tokens and sum weighted expert outputs.

        With top-1 normalization the forward weight is 1, and the straight-through
        router gradient uses detached inputs. During training, aux_loss is the
        sum of slot-wise expert frequencies times mean router probabilities,
        scaled by expert count and the configured coefficient. It is scalar.
        """
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1: 
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)

class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig) -> None:
        """Build pre-norm attention and the configured dense or expert MLP.

        layer_id identifies the decoder position at the construction site.
        """
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(
        self, hidden_states: 'Hidden', position_embeddings: 'RotaryTables',
        past_key_value: 'PastCache | None' = None, use_cache: bool = False,
        attention_mask: 'Mask | None' = None,
    ) -> 'tuple[Hidden, PresentCache | None]':
        """Apply attention and MLP residuals to (batch, seq, hidden) states.

        RoPE tables are (seq, head_dim), the mask is (batch, past_seq + seq),
        and optional K/V are (batch, cache_seq, kv_heads, head_dim). The
        returned states preserve input shape. Returned K/V cover past_seq + seq.
        """
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig) -> None:
        """Build token embeddings, decoder layers, and nonpersistent RoPE tables."""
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
        self, input_ids: 'TokenIds', attention_mask: 'Mask | None' = None,
        past_key_values: 'Sequence[PastCache | None] | Cache | None' = None,
        use_cache: bool = False, **kwargs: Any,
    ) -> 'tuple[Hidden, list[PresentCache | None], Float[Tensor, ""]]':
        """Decode token IDs (batch, seq) into (batch, seq, hidden) states.

        A nonempty legacy cache must supply one entry per decoder layer, all
        with the same past_seq. Each K/V has shape (batch, past_seq, kv_heads,
        head_dim). Entries returned with use_cache include the new seq positions.
        Objects with a layers attribute are discarded. The optional mask spans
        (batch, past_seq + seq). The third result is scalar summed router loss.
        Extra keywords are accepted for caller compatibility.
        """
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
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
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: MiniMindConfig | None = None) -> None:
        """Initialize the decoder and LM head, optionally tying embedding weights."""
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()

    def forward(
        self, input_ids: 'TokenIds', attention_mask: 'Mask | None' = None,
        past_key_values: 'Sequence[PastCache | None] | Cache | None' = None,
        use_cache: bool = False, logits_to_keep: 'int | slice | Int32[Tensor, "selected"] | Int64[Tensor, "selected"]' = 0,
        labels: 'Int64[Tensor, "batch label_seq"] | None' = None, **kwargs: Any,
    ) -> MoeCausalLMOutputWithPast:
        """Project decoder states to logits (batch, selected, vocab).

        IDs are (batch, seq), the mask is (batch, total_seq), and each K/V
        entry is (batch, cache_seq, kv_heads, head_dim). Supply one entry per
        decoder layer with the same prefix length. A zero logit count
        keeps all positions. Labels (batch, label_seq) must align with the
        selected positions when supplied. Cross-entropy compares logits up
        to the penultimate position with labels from the second position,
        ignoring -100. The output also carries (batch, seq, hidden) states,
        per-layer optional K/V pairs, and scalar auxiliary and optional LM losses.
        """
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(
        self, inputs: 'TokenIds | None' = None, attention_mask: 'Mask | None' = None,
        max_new_tokens: int = 8192, temperature: float = 0.85, top_p: float = 0.85, top_k: int = 50,
        eos_token_id: int | None = 2, streamer: 'BaseStreamer | None' = None, use_cache: bool = True,
        num_return_sequences: int = 1, do_sample: bool = True, repetition_penalty: float = 1.0, **kwargs: Any,
    ) -> 'GeneratedIds | dict[str, GeneratedIds | Sequence[PastCache | None] | None]':
        """Extend (batch, prompt_seq) IDs from inputs or the input_ids keyword.

        The mask aligns with the prompt. Rows are repeated in whole-batch
        order. The output includes the prompt and up to max_new_tokens new
        IDs per row. Finished rows emit EOS until the whole batch finishes.
        Sampling requires a finite positive temperature and a positive top_k
        must not exceed the vocabulary size. top_p filters cumulative token
        probability. Greedy decoding takes the largest logit.
        The repetition penalty rescales logits of previously seen IDs.
        A streamer receives CPU prompt IDs and then (expanded_batch, 1) steps.
        With return_kv, return generated_ids and past_kv, which may be None.
        Cached K/V have shape (expanded_batch, cache_seq, kv_heads, head_dim).
        They cover the last forward pass, before the final sampled token.
        """
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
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
