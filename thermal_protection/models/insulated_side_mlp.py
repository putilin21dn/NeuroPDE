"""Сеть ``(x, y, t) -> T`` с точно теплоизолированными боковыми сторонами."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class InsulatedSideMLP(nn.Module):
    """``y`` входит только через ``cos(nπy/W)``, поэтому ``T_y = 0`` при ``y = 0`` и ``y = W``.

    ``x`` и ``t`` приводятся к ``[-1, 1]``. Умножение на ``t`` даёт точное
    нулевое начальное поле.
    """

    def __init__(
        self, hidden_dim: int, num_hidden_layers: int, x_min: float, x_max: float, width: float, t_max: float,
        num_harmonics: int = 6,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_features = 2 + num_harmonics
        for _ in range(num_hidden_layers):
            blocks += [nn.Linear(in_features, hidden_dim), nn.Tanh()]
            in_features = hidden_dim
        blocks.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*blocks)
        gain = nn.init.calculate_gain("tanh")
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=gain if module.out_features != 1 else 1.0)
                nn.init.zeros_(module.bias)
        self.x_min, self.x_span, self.t_max = x_min, x_max - x_min, t_max
        self.register_buffer("frequencies", math.pi / width * torch.arange(1, num_harmonics + 1))

    def forward(self, x: Tensor, y: Tensor, t: Tensor) -> Tensor:
        unit_t = t / self.t_max
        features = (2.0 * (x - self.x_min) / self.x_span - 1.0, torch.cos(y * self.frequencies), 2.0 * unit_t - 1.0)
        return unit_t * self.network(torch.cat(features, dim=1))
