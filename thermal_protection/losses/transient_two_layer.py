"""Потери нестационарной двухслойной задачи.

Невязка считается в потоковой форме ``ρ c T_t - ∂_x(k(T) T_x)``.
При постоянном ``k`` это совпадает с ``ρ c T_t - k T_xx``. Член ``k'(T) (T_x)^2``
появляется сам, если проводимость зависит от температуры: подменять
дивергенцию произведением ``k(T) T_xx`` нельзя.

Веса фиксируются до цикла и не обучаются. Правило то же, что в эксперименте 3:
``clip(1 / max(L_i, floor), 1/cap, cap)``. ``log_sigma`` и ``DynamicLossWeights``
не используются.

Начальный поток на стыке — отдельная компонента. Потеря стыка сравнивает
``q1`` и ``q2`` между собой на всей сетке времени, включая одну точку ``t = 0``,
и не заставляет каждый из них равняться производной известного начального поля.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient

LOSS_FLOOR = 1e-4
LOSS_WEIGHT_CAP = 100.0
PHYSICS_COMPONENTS = ("physics_1", "physics_2")


@dataclass
class TransientTwoLayerLosses:
    physics_1: Tensor
    physics_2: Tensor
    boundary: Tensor
    initial: Tensor
    interface_temperature: Tensor
    interface_flux: Tensor
    initial_flux: Tensor
    track_initial_flux: bool = False
    include_initial: bool = True

    def values(self) -> dict[str, float]:
        """Шесть компонент эксперимента 4. Начальный поток сюда не входит.

        Баланс весов и старые тесты читают именно этот набор. Иначе правило
        ``1/L_i`` начало бы назначать вес новой компоненте и изменило бы
        эксперимент 4.
        """
        return {
            "physics_1": float(self.physics_1.detach()),
            "physics_2": float(self.physics_2.detach()),
            "boundary": float(self.boundary.detach()),
            "initial": float(self.initial.detach()),
            "interface_temperature": float(self.interface_temperature.detach()),
            "interface_flux": float(self.interface_flux.detach()),
        }

    def logged_values(self) -> dict[str, float]:
        data = self.values()
        if self.track_initial_flux:
            data["initial_flux"] = float(self.initial_flux.detach())
        return data

    def tensors(self) -> dict[str, Tensor]:
        data = {
            "physics_1": self.physics_1,
            "physics_2": self.physics_2,
            "boundary": self.boundary,
            "initial": self.initial,
            "interface_temperature": self.interface_temperature,
            "interface_flux": self.interface_flux,
        }
        if self.track_initial_flux:
            data["initial_flux"] = self.initial_flux
        return data

    def weighted(self, weights: dict[str, float]) -> Tensor:
        if self.include_initial:
            total = (
                weights["physics_1"] * self.physics_1
                + weights["physics_2"] * self.physics_2
                + weights["boundary"] * self.boundary
                + weights["initial"] * self.initial
                + weights["interface_temperature"] * self.interface_temperature
                + weights["interface_flux"] * self.interface_flux
            )
        else:
            total = (
                weights["physics_1"] * self.physics_1
                + weights["physics_2"] * self.physics_2
                + weights["boundary"] * self.boundary
                + weights["interface_temperature"] * self.interface_temperature
                + weights["interface_flux"] * self.interface_flux
            )
        flux_weight = float(weights.get("initial_flux", 0.0))
        if flux_weight != 0.0:
            if not self.track_initial_flux:
                raise RuntimeError("initial_flux weight is set, but the term was not built")
            total = total + flux_weight * self.initial_flux
        return total


@dataclass(frozen=True)
class WeightReport:
    initial_losses: dict[str, float]
    raw_weights: dict[str, float]
    weights: dict[str, float]
    loss_floor: float
    weight_cap: float
    weight_floor: float
    physics_on_floor: tuple[str, ...]
    components_on_floor: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "initial_losses": self.initial_losses,
            "raw_weights": self.raw_weights,
            "weights": self.weights,
            "loss_floor": self.loss_floor,
            "weight_cap": self.weight_cap,
            "weight_floor": self.weight_floor,
            "physics_on_floor": list(self.physics_on_floor),
            "components_on_floor": list(self.components_on_floor),
        }


def compute_transient_losses(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    problem: TwoLayerTransient,
    material_1: object | None = None,
    material_2: object | None = None,
    include_initial_flux: bool = False,
    include_initial: bool = True,
) -> TransientTwoLayerLosses:
    if material_1 is None:
        material_1 = ConstantMaterial(
            problem.conductivity_1,
            problem.density_1,
            problem.specific_heat_1,
            name="layer_1",
        )
    if material_2 is None:
        material_2 = ConstantMaterial(
            problem.conductivity_2,
            problem.density_2,
            problem.specific_heat_2,
            name="layer_2",
        )
    physics_1 = torch.mean(layer_residual(model_layer_1, batch.x_interior_1, batch.t_interior_1, material_1).square())
    physics_2 = torch.mean(layer_residual(model_layer_2, batch.x_interior_2, batch.t_interior_2, material_2).square())

    left_gap = model_layer_1(batch.x_left, batch.t_left) - problem.temperature_left
    right_gap = model_layer_2(batch.x_right, batch.t_right) - problem.temperature_right
    boundary = torch.mean(left_gap.square()) + torch.mean(right_gap.square())

    if include_initial:
        initial_gap_1 = model_layer_1(batch.x_initial_1, batch.t_initial_1) - problem.initial_temperature(batch.x_initial_1)
        initial_gap_2 = model_layer_2(batch.x_initial_2, batch.t_initial_2) - problem.initial_temperature(batch.x_initial_2)
        initial = torch.mean(initial_gap_1.square()) + torch.mean(initial_gap_2.square())
    else:
        initial = physics_1.detach().new_zeros(())

    temperature_1, flux_1 = _temperature_and_flux(model_layer_1, batch.x_interface, batch.t_interface, material_1)
    temperature_2, flux_2 = _temperature_and_flux(model_layer_2, batch.x_interface, batch.t_interface, material_2)
    interface_temperature = torch.mean((temperature_1 - temperature_2).square())
    interface_flux = torch.mean((flux_1 - flux_2).square())
    if include_initial_flux:
        initial_flux = initial_interface_flux_loss(
            model_layer_1,
            model_layer_2,
            problem,
            material_1,
            material_2,
            device=batch.x_interface.device,
            dtype=batch.x_interface.dtype,
        )
    else:
        initial_flux = physics_1.detach().new_zeros(())
    return TransientTwoLayerLosses(
        physics_1=physics_1,
        physics_2=physics_2,
        boundary=boundary,
        initial=initial,
        interface_temperature=interface_temperature,
        interface_flux=interface_flux,
        initial_flux=initial_flux,
        track_initial_flux=include_initial_flux,
        include_initial=include_initial,
    )


def initial_interface_slope(problem: TwoLayerTransient) -> float:
    """Производная заданного начального поля в точке стыка.

    Считается в ``float64`` от той же функции, которой пользуется начальное
    условие. Для ``sin(π x)`` на ``x = 0.5`` это нуль. Цель не берётся из
    ответа сети и не подменяется произвольной константой.
    """
    if problem.initial_profile == "constant":
        return 0.0
    x = torch.tensor([[problem.interface]], dtype=torch.float64, requires_grad=True)
    slope = partial(problem.initial_temperature(x), x)
    value = float(slope.detach())
    if not math.isfinite(value):
        raise RuntimeError("initial interface slope is not finite")
    return value


def initial_interface_flux_loss(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    material_1: object,
    material_2: object,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """``MSE(k1 T1_x(ξ, 0) - q1*) + MSE(k2 T2_x(ξ, 0) - q2*)``.

    ``q*`` — поток известного начального поля, ``k(T(x, 0)) T_x(x, 0)``.
    В этой постановке обе цели равны нулю. Одна точка даёт честный квадрат:
    усреднять её вместе с поздними временами стыка нельзя, иначе начальный
    слой снова получит вес ``1/N``.
    """
    slope = initial_interface_slope(problem)
    loss_1, _flux_1 = _flux_gap_at_initial_interface(model_layer_1, problem, material_1, slope, device, dtype)
    loss_2, _flux_2 = _flux_gap_at_initial_interface(model_layer_2, problem, material_2, slope, device, dtype)
    return loss_1 + loss_2


def _flux_gap_at_initial_interface(
    model: nn.Module,
    problem: TwoLayerTransient,
    material: object,
    slope: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    x = torch.full((1, 1), problem.interface, device=device, dtype=dtype, requires_grad=True)
    t = torch.full((1, 1), problem.t_min, device=device, dtype=dtype)
    _temperature, flux = _temperature_and_flux(model, x, t, material)
    reference_temperature = problem.initial_temperature(x.detach())
    conductivity = material.thermal_conductivity(reference_temperature)
    target = (conductivity * slope).detach()
    return torch.mean((flux - target).square()), flux


def balance_transient_weights(
    components: TransientTwoLayerLosses,
    floor: float = LOSS_FLOOR,
    cap: float = LOSS_WEIGHT_CAP,
) -> WeightReport:
    """Зафиксировать веса по стартовым невязкам и отметить упор физики в пол."""
    raw_weights: dict[str, float] = {}
    weights: dict[str, float] = {}
    weight_floor = 1.0 / cap
    named_losses = components.values()
    if not components.include_initial:
        named_losses = {name: value for name, value in named_losses.items() if name != "initial"}
    for name, value in named_losses.items():
        raw = 1.0 / max(value, floor)
        raw_weights[name] = float(raw)
        weights[name] = float(min(cap, max(weight_floor, raw)))
    on_floor = tuple(name for name, value in weights.items() if abs(value - weight_floor) <= 1e-12)
    physics_on_floor = tuple(name for name in on_floor if name in PHYSICS_COMPONENTS)
    return WeightReport(
        initial_losses=components.values(),
        raw_weights=raw_weights,
        weights=weights,
        loss_floor=floor,
        weight_cap=cap,
        weight_floor=weight_floor,
        physics_on_floor=physics_on_floor,
        components_on_floor=on_floor,
    )


def layer_residual(model: nn.Module, x: Tensor, t: Tensor, material: ConstantMaterial | object) -> Tensor:
    """Потоковая невязка одного слоя.

    ``material`` — любой объект с ``thermal_conductivity`` и
    ``volumetric_heat_capacity``. Для постоянного ``k`` результат совпадает
    со скалярной формой. Если первая производная не зависит от ``x``,
    вторая равна нулю и в графе её нет: так же, как в стационарном эксперименте.
    """
    temperature = model(x, t)
    temperature_t = partial(temperature, t)
    temperature_x = partial(temperature, x)
    conductivity = material.thermal_conductivity(temperature)
    flux = conductivity * temperature_x
    if flux.requires_grad:
        divergence = partial(flux, x)
    else:
        divergence = torch.zeros_like(temperature)
    capacity = material.volumetric_heat_capacity(temperature)
    return capacity * temperature_t - divergence


def _temperature_and_flux(model: nn.Module, x: Tensor, t: Tensor, material: object) -> tuple[Tensor, Tensor]:
    temperature = model(x, t)
    gradient = partial(temperature, x)
    conductivity = material.thermal_conductivity(temperature)
    return temperature, conductivity * gradient
