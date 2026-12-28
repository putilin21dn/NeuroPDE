"""Локальная поправка около стыка поверх жёсткого начального условия.

Поле слоя

``T(x, t) = sin(πx) + t N(x, t) + t w(x) M(x, t)``,

``w(x) = exp(-(x-ξ)^2 / (2ε^2))``.

Множитель ``t`` оставляет ``T(x, 0) = sin(πx)`` и ``T_x(x, 0) = π cos(πx)``
при любом конечном ``N`` и ``M``. Окно ``w`` затухает при удалении от стыка.
Это представление, а не доказанная физическая поправка: невязка уравнения и
условия стыка проверяются так же, как у обычной сети. Непрерывность ``T_t``
на стыке в момент нуля не встраивается.

Режим ``head`` — один ствол и два выхода, ``N`` и ``M``.
Режим ``network`` — отдельная сеть для ``M``.
Время внутри сетей нормируется на весь отрезок задачи, как у варианта B
эксперимента 4.3. В уравнение подставляется физическое ``t``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.multilayer import TwoLayerTransient

MODE_HEAD = "head"
MODE_NETWORK = "network"
MODES = (MODE_HEAD, MODE_NETWORK)


class DualCoordinateMLP(nn.Module):
    """Ствол ``CoordinateMLP`` с двумя выходами.

    Нормировка ``(x, t)`` в ``[-1, 1]`` та же. Автодифференцирование по
    физическим координатам проходит через неё по цепному правилу.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_hidden_layers: int,
        x_min: float,
        x_max: float,
        t_min: float,
        t_max: float,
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
        blocks.append(nn.Linear(hidden_dim, 2))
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


class LocalCorrectionLayer(nn.Module):
    """Один слой: жёсткий синус, основная сеть и локальное окно."""

    def __init__(
        self,
        problem: TwoLayerTransient,
        x_min: float,
        x_max: float,
        *,
        mode: str,
        epsilon: float,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        main_network: nn.Module | None = None,
        local_network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if problem.initial_profile != "sine":
            raise ValueError("local correction is implemented for the sine profile")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        width = min(float(problem.interface - problem.x_left), float(problem.x_right - problem.interface))
        if not math.isfinite(epsilon) or float(epsilon) <= 0.0 or float(epsilon) >= width:
            raise ValueError("epsilon must be finite, positive and narrower than either layer")
        self.mode = mode
        self.problem = problem
        duration = float(problem.t_final - problem.t_min)
        if main_network is None:
            if mode == MODE_HEAD:
                main_network = DualCoordinateMLP(
                    hidden_dim,
                    num_hidden_layers,
                    x_min,
                    x_max,
                    problem.t_min,
                    problem.t_min + duration,
                )
            else:
                main_network = CoordinateMLP(
                    hidden_dim=hidden_dim,
                    num_hidden_layers=num_hidden_layers,
                    x_min=x_min,
                    x_max=x_max,
                    t_min=problem.t_min,
                    t_max=problem.t_min + duration,
                )
        if mode == MODE_NETWORK and local_network is None:
            local_network = CoordinateMLP(
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                x_min=x_min,
                x_max=x_max,
                t_min=problem.t_min,
                t_max=problem.t_min + duration,
            )
        if mode == MODE_HEAD and local_network is not None:
            raise ValueError("head mode uses the second output of the main network, not a second module")
        self.main = main_network
        self.local = local_network
        self.register_buffer("t_min", torch.tensor(float(problem.t_min)))
        self.register_buffer("epsilon", torch.tensor(float(epsilon)))
        self.register_buffer("interface", torch.tensor(float(problem.interface)))

    def initial_field(self, x: Tensor) -> Tensor:
        return self.problem.initial_temperature(x)

    def window(self, x: Tensor) -> Tensor:
        distance = x - self.interface
        return torch.exp(-distance.square() / (2.0 * self.epsilon.square()))

    def components(self, x: Tensor, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Вернуть ``N``, ``M`` и локальную поправку ``S = t w M``."""
        if x.ndim != 2 or x.shape[1] != 1 or t.shape != x.shape:
            raise ValueError(f"x and t must both have shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}")
        if self.mode == MODE_HEAD:
            raw = self.main(x, t)
            if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] != x.shape[0]:
                raise ValueError(f"head network must return shape (N, 2), got {tuple(raw.shape)}")
            amplitude = raw[:, :1]
            local_amplitude = raw[:, 1:]
        else:
            if self.local is None:
                raise RuntimeError("network mode requires a local network")
            amplitude = self.main(x, t)
            local_amplitude = self.local(x, t)
            if amplitude.shape != x.shape or local_amplitude.shape != x.shape:
                raise ValueError("main and local networks must return shape (N, 1)")
        correction = (t - self.t_min) * self.window(x) * local_amplitude
        return amplitude, local_amplitude, correction

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        amplitude, _local_amplitude, correction = self.components(x, t)
        return self.initial_field(x) + (t - self.t_min) * amplitude + correction


def build_local_pair(
    problem: TwoLayerTransient,
    *,
    mode: str,
    epsilon: float,
    hidden_dim: int = 64,
    num_hidden_layers: int = 4,
    device: torch.device | None = None,
) -> tuple[LocalCorrectionLayer, LocalCorrectionLayer]:
    """Две независимые сети слоя. Общей неизвестной на стыке нет."""
    common = {
        "problem": problem,
        "mode": mode,
        "epsilon": epsilon,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": num_hidden_layers,
    }
    layer_1 = LocalCorrectionLayer(x_min=problem.x_left, x_max=problem.interface, **common)
    layer_2 = LocalCorrectionLayer(x_min=problem.interface, x_max=problem.x_right, **common)
    if device is not None:
        layer_1 = layer_1.to(device)
        layer_2 = layer_2.to(device)
    return layer_1, layer_2
