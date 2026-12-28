"""Полносвязная сеть ``(x, t) -> T`` для одной однородной области."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class CoordinateMLP(nn.Module):
    """MLP с ``tanh`` и фиксированным аффинным входом в ``[-1, 1]``.

    Нормализация координат стоит внутри ``forward``. Автодифференцирование
    по исходным ``x`` и ``t`` учитывает её через цепное правило.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        x_min: float = 0.0,
        x_max: float = 1.0,
        t_min: float = 0.0,
        t_max: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or num_hidden_layers < 1:
            raise ValueError("hidden_dim and num_hidden_layers must be positive")
        if x_max <= x_min or t_max <= t_min:
            raise ValueError("domain bounds must be strictly increasing")

        blocks: list[nn.Module] = []
        in_features = 2
        for _ in range(num_hidden_layers):
            blocks.append(nn.Linear(in_features, hidden_dim))
            blocks.append(nn.Tanh())
            in_features = hidden_dim
        blocks.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*blocks)
        self._initialize()

        self.register_buffer("x_min", torch.tensor(float(x_min)))
        self.register_buffer("x_span", torch.tensor(float(x_max - x_min)))
        self.register_buffer("t_min", torch.tensor(float(t_min)))
        self.register_buffer("t_span", torch.tensor(float(t_max - t_min)))

    def _initialize(self) -> None:
        linears = [module for module in self.network if isinstance(module, nn.Linear)]
        tanh_gain = nn.init.calculate_gain("tanh")
        for layer in linears[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=tanh_gain)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(linears[-1].weight, gain=1.0)
        nn.init.zeros_(linears[-1].bias)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 1 or t.shape != x.shape:
            raise ValueError(f"x and t must both have shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}")
        x_unit = 2.0 * (x - self.x_min) / self.x_span - 1.0
        t_unit = 2.0 * (t - self.t_min) / self.t_span - 1.0
        return self.network(torch.cat((x_unit, t_unit), dim=1))


class SpatialMLP(nn.Module):
    """Стационарная MLP ``x -> T`` на отрезке одного слоя.

    Время в сеть не подаётся: у стационарного уравнения нет эволюции,
    и фиктивная координата ``t`` не нужна. ``CoordinateMLP`` не изменяется.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        x_min: float = 0.0,
        x_max: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or num_hidden_layers < 1:
            raise ValueError("hidden_dim and num_hidden_layers must be positive")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")

        blocks: list[nn.Module] = []
        in_features = 1
        for _ in range(num_hidden_layers):
            blocks.append(nn.Linear(in_features, hidden_dim))
            blocks.append(nn.Tanh())
            in_features = hidden_dim
        blocks.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*blocks)
        self._initialize()
        self.register_buffer("x_min", torch.tensor(float(x_min)))
        self.register_buffer("x_span", torch.tensor(float(x_max - x_min)))

    def _initialize(self) -> None:
        linears = [module for module in self.network if isinstance(module, nn.Linear)]
        tanh_gain = nn.init.calculate_gain("tanh")
        for layer in linears[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=tanh_gain)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(linears[-1].weight, gain=1.0)
        nn.init.zeros_(linears[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 1:
            raise ValueError(f"x must have shape (N, 1), got {tuple(x.shape)}")
        x_unit = 2.0 * (x - self.x_min) / self.x_span - 1.0
        return self.network(x_unit)
