from __future__ import annotations

from jaxtyping import Float

import torch
from torch import nn, Tensor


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
