"""Потери стационарной двухслойной задачи.

Стык сравнивает ``k dT/dx`` с одной и той же осью ``x``. Знак на правом слое
не переворачивается: это не внешняя нормаль, а непрерывность потока проекта.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from thermal_protection.collocation.two_layer import TwoLayerCollocation
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerSteady


@dataclass
class TwoLayerLosses:
    physics_1: Tensor
    physics_2: Tensor
    boundary: Tensor
    interface_temperature: Tensor
    interface_flux: Tensor

    def values(self) -> dict[str, float]:
        return {
            "physics_1": float(self.physics_1.detach()),
            "physics_2": float(self.physics_2.detach()),
            "boundary": float(self.boundary.detach()),
            "interface_temperature": float(self.interface_temperature.detach()),
            "interface_flux": float(self.interface_flux.detach()),
        }

    def weighted(self, weights: dict[str, float]) -> Tensor:
        return (
            weights["physics_1"] * self.physics_1
            + weights["physics_2"] * self.physics_2
            + weights["boundary"] * self.boundary
            + weights["interface_temperature"] * self.interface_temperature
            + weights["interface_flux"] * self.interface_flux
        )


def compute_two_layer_losses(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TwoLayerCollocation,
    problem: TwoLayerSteady,
) -> TwoLayerLosses:
    physics_1 = _physics_loss(model_layer_1, batch.x_interior_1, problem.conductivity_1)
    physics_2 = _physics_loss(model_layer_2, batch.x_interior_2, problem.conductivity_2)
    left_gap = model_layer_1(batch.x_left) - problem.temperature_left
    right_gap = model_layer_2(batch.x_right) - problem.temperature_right
    boundary = torch.mean(left_gap.square()) + torch.mean(right_gap.square())

    temperature_1, flux_1 = _temperature_and_flux(model_layer_1, batch.x_interface, problem.conductivity_1)
    temperature_2, flux_2 = _temperature_and_flux(model_layer_2, batch.x_interface, problem.conductivity_2)
    interface_temperature = torch.mean((temperature_1 - temperature_2).square())
    interface_flux = torch.mean((flux_1 - flux_2).square())
    return TwoLayerLosses(
        physics_1=physics_1,
        physics_2=physics_2,
        boundary=boundary,
        interface_temperature=interface_temperature,
        interface_flux=interface_flux,
    )


def balance_two_layer_weights(components: TwoLayerLosses, floor: float = 1e-4, cap: float = 100.0) -> dict[str, float]:
    """Зафиксировать веса так, чтобы стартовый вклад каждой компоненты был около единицы.

    Веса не обучаются. Правило воспроизводимо: ``clip(1 / max(L_i, floor), 1/cap, cap)``.
    """
    weights: dict[str, float] = {}
    for name, value in components.values().items():
        raw = 1.0 / max(value, floor)
        weights[name] = float(min(cap, max(1.0 / cap, raw)))
    return weights


def _physics_loss(model: nn.Module, x: Tensor, conductivity: float) -> Tensor:
    _temperature, _gradient, second = _derivatives(model, x)
    residual = conductivity * second
    return torch.mean(residual.square())


def _temperature_and_flux(model: nn.Module, x: Tensor, conductivity: float) -> tuple[Tensor, Tensor]:
    temperature, gradient, _second = _derivatives(model, x)
    return temperature, conductivity * gradient


def _derivatives(model: nn.Module, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    temperature = model(x)
    gradient = partial(temperature, x)
    if gradient.requires_grad:
        second = partial(gradient, x)
    else:
        # У аффинного поля первая производная не зависит от x, поэтому
        # вторая равна нулю и не остаётся в графе autograd.
        second = torch.zeros_like(gradient)
    return temperature, gradient, second
