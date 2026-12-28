"""Параметризация времени на входе сети при жёстком начальном условии.

Физическое время ``t`` остаётся множителем hard initial condition и
переменной, по которой autograd считает ``T_t`` и поток. В ``CoordinateMLP``
попадает только ``τ(t)``, уже лежащий в ``[-1, 1]``: границы сети равны
``[-1, 1]``, поэтому повторная нормировка времени — тождественное отображение.

При ``γ < 1`` производная ``dτ/dt`` неограничена в нуле. Значение ``τ(0)``
конечно. Клиппинга нет: формула степени применяется как есть.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.multilayer import TwoLayerTransient

LINEAR = "linear"
LOGARITHMIC = "logarithmic"
POWER = "power"
KINDS = (LINEAR, LOGARITHMIC, POWER)
LOG_ALPHA = 99.0


class TimeMap(nn.Module):
    """Гладкое или степенное отображение ``t → τ ∈ [-1, 1]``."""

    def __init__(
        self,
        kind: str,
        t_min: float,
        t_max: float,
        *,
        alpha: float = LOG_ALPHA,
        gamma: float = 1.0,
    ) -> None:
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"time map must be one of {KINDS}")
        if not math.isfinite(t_min) or not math.isfinite(t_max) or t_max <= t_min:
            raise ValueError("t_max must be finite and greater than t_min")
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive")
        self.kind = kind
        self.register_buffer("t_min", torch.tensor(float(t_min)))
        self.register_buffer("t_max", torch.tensor(float(t_max)))
        self.register_buffer("alpha", torch.tensor(float(alpha)))
        self.register_buffer("gamma", torch.tensor(float(gamma)))

    @property
    def duration(self) -> Tensor:
        return self.t_max - self.t_min

    def tau(self, t: Tensor) -> Tensor:
        shifted = t - self.t_min
        duration = self.duration
        if self.kind == LINEAR:
            return 2.0 * shifted / duration - 1.0
        if self.kind == LOGARITHMIC:
            return 2.0 * torch.log1p(self.alpha * shifted / duration) / torch.log1p(self.alpha) - 1.0
        return 2.0 * (shifted / duration).pow(self.gamma) - 1.0

    def derivative(self, t: Tensor) -> Tensor:
        """Аналитическая ``dτ/dt``. При ``γ < 1`` и ``t = t_min`` это ``+inf``."""
        shifted = t - self.t_min
        duration = self.duration
        if self.kind == LINEAR:
            return torch.full_like(shifted, 2.0) / duration
        if self.kind == LOGARITHMIC:
            return (2.0 * self.alpha) / (duration * (1.0 + self.alpha * shifted / duration) * torch.log1p(self.alpha))
        ratio = shifted / duration
        power = self.gamma - 1.0
        slope = (2.0 * self.gamma) / duration * ratio.pow(power)
        at_start = shifted == 0
        if not bool(torch.any(at_start)):
            return slope
        if float(self.gamma) > 1.0:
            slope = torch.where(at_start, torch.zeros_like(slope), slope)
        elif float(self.gamma) < 1.0:
            slope = torch.where(at_start, torch.full_like(slope, math.inf), slope)
        return slope

    def forward(self, t: Tensor) -> Tensor:
        return self.tau(t)


class TimeParameterizedLayer(nn.Module):
    """``T = sin(πx) + t N(x, τ(t))`` на одном слое."""

    def __init__(
        self,
        problem: TwoLayerTransient,
        x_min: float,
        x_max: float,
        time_map: TimeMap,
        *,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if problem.initial_profile != "sine":
            raise ValueError("hard initial condition is implemented for the sine profile")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        if network is None:
            network = CoordinateMLP(
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                x_min=x_min,
                x_max=x_max,
                t_min=-1.0,
                t_max=1.0,
            )
        self.problem = problem
        self.time_map = time_map
        self.network = network

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 1 or t.shape != x.shape:
            raise ValueError(f"x and t must both have shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}")
        gate = t - self.time_map.t_min
        return self.problem.initial_temperature(x) + gate * self.network(x, self.time_map.tau(t))


def build_time_pair(
    problem: TwoLayerTransient,
    time_map: TimeMap,
    *,
    hidden_dim: int = 64,
    num_hidden_layers: int = 4,
    device: torch.device | None = None,
) -> tuple[TimeParameterizedLayer, TimeParameterizedLayer]:
    """Две независимые сети с одним и тем же законом ``τ``, но разными весами."""
    common = {
        "problem": problem,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": num_hidden_layers,
    }
    layer_1 = TimeParameterizedLayer(
        x_min=problem.x_left,
        x_max=problem.interface,
        time_map=_copy_map(time_map),
        **common,
    )
    layer_2 = TimeParameterizedLayer(
        x_min=problem.interface,
        x_max=problem.x_right,
        time_map=_copy_map(time_map),
        **common,
    )
    if device is not None:
        layer_1 = layer_1.to(device)
        layer_2 = layer_2.to(device)
    return layer_1, layer_2


def linear_map(problem: TwoLayerTransient) -> TimeMap:
    return TimeMap(LINEAR, problem.t_min, problem.t_final)


def logarithmic_map(problem: TwoLayerTransient, alpha: float = LOG_ALPHA) -> TimeMap:
    return TimeMap(LOGARITHMIC, problem.t_min, problem.t_final, alpha=alpha)


def power_map(problem: TwoLayerTransient, gamma: float) -> TimeMap:
    return TimeMap(POWER, problem.t_min, problem.t_final, gamma=gamma)


def _copy_map(time_map: TimeMap) -> TimeMap:
    return TimeMap(
        time_map.kind,
        float(time_map.t_min),
        float(time_map.t_max),
        alpha=float(time_map.alpha),
        gamma=float(time_map.gamma),
    )
