import torch
from torch import optim, nn
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from os import PathLike
    from typing import Callable
    from jaxtyping import Float
    from torch import Tensor
    from transformers import PreTrainedModel


# 定义Lora网络结构
class LoRA(nn.Module):
    """Low-rank update ΔW = (alpha/r) BA for a frozen or trainable base W.

    A[r,in] and B[out,r] use r*(in+out) parameters. For a column vector x
    the wrapped layer computes Wx + ΔWx (Hu et al., arXiv 2106.09685, Eq. 3
    and the scaling convention below it). This module returns ΔWx alone.
    """
    def __init__(self, in_features: int, out_features: int, rank: int, lora_alpha: float | None = None) -> None:
        """Initialize rank-r A and zero B with scaling alpha/r, or 1 when alpha is omitted."""
        super().__init__()
        self.rank = rank  # LoRA的秩（rank），控制低秩矩阵的大小
        scaling = (rank if lora_alpha is None else lora_alpha) / rank
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        # 初始 ΔW=0。首轮反向时 ∂L/∂A 含 Bᵀ 因而为零，∂L/∂B 可通过非零的 Ax 获得信号。
        self.B.weight.data.zero_()

    def forward(self, x: 'Float[Tensor, "*leading in_features"]') -> 'Float[Tensor, "*leading out_features"]':
        """Apply scaled B(A(x)), mapping (*leading, in_features) to (*leading, out_features)."""
        # PyTorch 把样本存为行向量，因此实际计算 (x Aᵀ) Bᵀ，最后一维从 in 经 r 到 out。
        return self.B(self.A(x)) * self.scaling


def apply_lora(model: 'PreTrainedModel', rank: int = 16, lora_alpha: float | None = None) -> None:
    """Attach adapters on model.device and wrap square linear projections in place."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 显式绑定
            def forward_with_lora(
                x: 'Float[Tensor, "*leading features"]',
                layer1: 'Callable[[Float[Tensor, "*leading features"]], Float[Tensor, "*leading features"]]' = original_forward,
                layer2: 'LoRA' = lora,
            ) -> 'Float[Tensor, "*leading features"]':
                """Add the captured base and adapter outputs, each (*leading, features)."""
                # 两条分支接收同一个 x，逐元素相加等价于用 W + (α/r)BA 做一次线性投影。
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


def load_lora(model: 'PreTrainedModel', path: 'str | PathLike[str]') -> None:
    """Load matching entries into attached adapters on the model device, non-strictly."""
    state_dict = torch.load(path, map_location=model.device)
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state, strict=False)


def save_lora(model: nn.Module, path: 'str | PathLike[str]') -> None:
    """Save CPU adapter weights in float16 and adapter buffers in float32."""
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, 'lora'):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()
                          for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)


def merge_lora(model: 'PreTrainedModel', lora_path: 'str | PathLike[str]', save_path: 'str | PathLike[str]') -> None:
    """Load adapters into model and write standalone weights with scaled BA added.

    The delta and sum use float32 before the merged checkpoint is cast to float16.
    """
    load_lora(model, lora_path)
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
            if hasattr(module, 'lora'):
                # [out,r] @ [r,in] → [out,in]，可直接与权重相加。合并后半精度舍入可能改变末位。
                delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
                state_dict[f'{name}.weight'] += delta.cpu()
            state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()
    torch.save(state_dict, save_path)
