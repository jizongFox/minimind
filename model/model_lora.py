"""LoRA：给输入输出维度相同的线性层挂低秩旁路，并提供保存 / 加载 / 合并。

    h = W x + (α / r) · B (A x)，   A ∈ R^{r×in}，B ∈ R^{out×r}

W 是原权重（由训练脚本冻结），A、B 是 LoRA 参数。参见 Hu et al., LoRA, arXiv:2106.09685, 式 (3) 与 §4.1。
"""

import torch
from typing import TYPE_CHECKING, Callable, Optional, cast
from torch import optim, nn, Tensor
from jaxtyping import Float

if TYPE_CHECKING:
    from transformers import PreTrainedModel


# 定义Lora网络结构
class LoRA(nn.Module):
    """低秩增量 ΔW x = scaling · B (A x)，scaling = α / r。

    A 以 N(0, 0.02²) 初始化、B 全零，所以刚挂上时增量恒为 0。
    scaling 是 buffer：随 state_dict 保存，但不训练。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        lora_alpha: Optional[float] = None,
    ) -> None:
        """
        Args:
            in_features: 输入维度 in。
            out_features: 输出维度 out。
            rank: 秩 r。
            lora_alpha: α；None 时取 r，即 scaling = 1。
        """
        super().__init__()
        self.rank = rank  # LoRA的秩（rank），控制低秩矩阵的大小
        scaling = (rank if lora_alpha is None else lora_alpha) / rank
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        # A.weight: [r, in]，B.weight: [out, r]
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        self.B.weight.data.zero_()

    def forward(
        self, x: Float[Tensor, "*batch in_features"]
    ) -> Float[Tensor, "*batch out_features"]:
        """返回 scaling · B(A(x))（不含原线性层输出）；中间结果 A(x) 为 [..., r]。"""
        return self.B(self.A(x)) * self.scaling


def apply_lora(
    model: "PreTrainedModel", rank: int = 16, lora_alpha: Optional[float] = None
) -> None:
    """原地给模型里所有方阵 nn.Linear（in_features == out_features）挂 LoRA 旁路。

    命中的模块新增子模块 `lora`（参数名如 "….q_proj.lora.A.weight"），实例的 forward 被替换为
    原 forward + lora。默认 MiniMind 配置下只命中每层的 q_proj 和 o_proj（H → H）；k_proj / v_proj
    是 H → h_kv·d，FFN 与 lm_head 也不是方阵。本函数不冻结原参数。

    Args:
        model: 需要有 .device（PreTrainedModel）。
        rank: 秩 r。
        lora_alpha: α，None 时等于 r。
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(
                module.in_features,
                module.out_features,
                rank=rank,
                lora_alpha=lora_alpha,
            ).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 显式绑定
            def forward_with_lora(
                x: Float[Tensor, "*batch dim"],
                layer1: Callable = original_forward,
                layer2: LoRA = lora,
            ) -> Float[Tensor, "*batch dim"]:
                """原线性层输出 + LoRA 增量。默认参数在定义时绑定当前模块，避免闭包晚绑定。"""
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


def load_lora(model: "PreTrainedModel", path: str) -> None:
    """把 save_lora 保存的权重原地载入已经 apply_lora 过的模型。

    去掉键名开头的 "module."（DDP 前缀），按模块名取 "{name}.lora." 下的子键加载；
    strict=False，缺失的键静默跳过。文件里的 scaling 会覆盖 apply_lora 按 α 设置的值。
    """
    state_dict = torch.load(path, map_location=model.device)
    state_dict = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }

    for name, module in model.named_modules():
        if hasattr(module, "lora"):
            lora_state = {
                k.replace(f"{name}.lora.", ""): v
                for k, v in state_dict.items()
                if f"{name}.lora." in k
            }
            cast(LoRA, module.lora).load_state_dict(lora_state, strict=False)


def save_lora(model: nn.Module, path: str) -> None:
    """只保存 LoRA 状态到 CPU：A / B 权重转 float16，scaling 保持 float32。

    先剥掉 torch.compile 的 _orig_mod；DDP 包装带来的 "module." 前缀从键名里去掉。
    键名格式: "{模块名}.lora.{A.weight | B.weight | scaling}"。
    """
    raw_model = getattr(model, "_orig_mod", model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, "lora"):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {
                f"{clean_name}.lora.{k}": (
                    v.cpu().half() if k.endswith(".weight") else v.cpu().float()
                )
                for k, v in module.lora.state_dict().items()
            }
            state_dict.update(lora_state)
    torch.save(state_dict, path)


def merge_lora(model: "PreTrainedModel", lora_path: str, save_path: str) -> None:
    """把 LoRA 增量合并进基座权重，保存为不含 LoRA 键的 float16 state_dict。

        W' = W + (α / r) · B A        （[out, in]，与原 W 同形状）

    Args:
        model: 已载入基座权重并 apply_lora 过的模型。
        lora_path: save_lora 产生的文件。
        save_path: 合并结果保存路径。
    """
    load_lora(model, lora_path)
    raw_model = getattr(model, "_orig_mod", model)
    state_dict = {
        k: v.cpu().half()
        for k, v in raw_model.state_dict().items()
        if ".lora." not in k
    }
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and ".lora." not in name:
            # 在 float32 里做 W + scaling · (B @ A)，再转回 float16
            state_dict[f"{name}.weight"] = module.weight.data.clone().cpu().float()
            if hasattr(module, "lora"):
                delta = (
                    cast(LoRA, module.lora).B.weight.data.float()
                    @ cast(LoRA, module.lora).A.weight.data.float()
                ) * cast(
                    LoRA, module.lora
                ).scaling.float()  # [out, in]
                state_dict[f"{name}.weight"] += delta.cpu()
            state_dict[f"{name}.weight"] = state_dict[f"{name}.weight"].half()
    torch.save(state_dict, save_path)
