"""Жёсткое начальное условие для нестационарных двух слоёв.

Температура слоя записывается как

``T(x, t) = T_0(x) + g(t) N(x, t)``,

где ``T_0`` — заданный синус, ``g(0) = 0``, а ``N`` — обычная ``CoordinateMLP``.
При любом конечном ``N`` выполняются ``T(x, 0) = T_0(x)`` и
``T_x(x, 0) = T_0'(x)``. Временная производная в нуле равна ``g'(0) N(x, 0)``
и архитектурой не задаётся.

Масштаб ``t_scale`` меняет только нормировку времени внутри сети:
физическое ``t`` по-прежнему приходит в ``forward``, а буфер ``t_span``
сети равен ``t_scale``. Автодифференцирование по физическому ``t`` само
вносит множитель ``1 / t_scale``. Уравнение в масштабированном времени
не переписывается.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.multilayer import TwoLayerTransient

GATE_LINEAR = "linear"
GATE_EXPONENTIAL = "exponential"
GATE_RATIONAL = "rational"
GATES = (GATE_LINEAR, GATE_EXPONENTIAL, GATE_RATIONAL)


class HardInitialLayer(nn.Module):
    """Один слой с точным начальным полем ``T_0 + g(t) N``."""

    def __init__(
        self,
        problem: TwoLayerTransient,
        x_min: float,
        x_max: float,
        *,
        gate: str = GATE_LINEAR,
        tau: float | None = None,
        t_scale: float | None = None,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if problem.initial_profile != "sine":
            raise ValueError("hard initial condition is implemented for the sine profile")
        if gate not in GATES:
            raise ValueError(f"gate must be one of {GATES}")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        duration = float(problem.t_final - problem.t_min)
        scale = duration if t_scale is None else float(t_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("t_scale must be finite and positive")
        if gate == GATE_LINEAR:
            stored_tau = 0.0
        else:
            if tau is None or not math.isfinite(float(tau)) or float(tau) <= 0.0:
                raise ValueError("tau must be finite and positive for a nonlinear gate")
            stored_tau = float(tau)

        self.gate_name = gate
        self.problem = problem
        if network is None:
            network = CoordinateMLP(
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                x_min=x_min,
                x_max=x_max,
                t_min=problem.t_min,
                t_max=problem.t_min + scale,
            )
        self.network = network
        self.register_buffer("t_scale", torch.tensor(scale))
        self.register_buffer("t_min", torch.tensor(float(problem.t_min)))
        self.register_buffer("tau", torch.tensor(stored_tau))

    def initial_field(self, x: Tensor) -> Tensor:
        return self.problem.initial_temperature(x)

    def gate(self, t: Tensor) -> Tensor:
        shifted = t - self.t_min
        if self.gate_name == GATE_LINEAR:
            return shifted
        if self.gate_name == GATE_EXPONENTIAL:
            return 1.0 - torch.exp(-shifted / self.tau)
        return shifted / (shifted + self.tau)

    def gate_derivative(self, t: Tensor) -> Tensor:
        """Явная ``g'(t)``. Для проверки, не для подстановки в невязку."""
        shifted = t - self.t_min
        if self.gate_name == GATE_LINEAR:
            return torch.ones_like(shifted)
        if self.gate_name == GATE_EXPONENTIAL:
            return torch.exp(-shifted / self.tau) / self.tau
        return self.tau / (shifted + self.tau).square()

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 1 or t.shape != x.shape:
            raise ValueError(f"x and t must both have shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}")
        return self.initial_field(x) + self.gate(t) * self.network(x, t)

    def forward_tau(self, x: Tensor, tau: Tensor) -> Tensor:
        """То же поле как функция ``τ = (t - t_min) / t_scale``.

        Физическое время восстанавливается умножением на ``t_scale``.
        Производная по ``τ``, делённая на ``t_scale``, совпадает с
        производной по физическому ``t``.
        """
        physical_time = self.t_min + tau * self.t_scale
        return self.forward(x, physical_time)


def build_hard_pair(
    problem: TwoLayerTransient,
    *,
    gate: str = GATE_LINEAR,
    tau: float | None = None,
    t_scale: float | None = None,
    hidden_dim: int = 64,
    num_hidden_layers: int = 4,
    device: torch.device | None = None,
) -> tuple[HardInitialLayer, HardInitialLayer]:
    """Две независимые сети, по одной на слой, с общим законом ``g``."""
    common = {
        "problem": problem,
        "gate": gate,
        "tau": tau,
        "t_scale": t_scale,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": num_hidden_layers,
    }
    layer_1 = HardInitialLayer(x_min=problem.x_left, x_max=problem.interface, **common)
    layer_2 = HardInitialLayer(x_min=problem.interface, x_max=problem.x_right, **common)
    if device is not None:
        layer_1 = layer_1.to(device)
        layer_2 = layer_2.to(device)
    return layer_1, layer_2
