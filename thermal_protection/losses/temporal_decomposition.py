"""Потери временной декомпозиции.

Невязка слоя — та же потоковая форма, что в эксперименте 4:
``ρ c T_t - ∂_x(k T_x)``. Веса считаются один раз от стартовых значений и
дальше не меняются. ``log_sigma`` и ``DynamicLossWeights`` не используются.
Правило отсечения то же: ``clip(1 / max(L, floor), 1/cap, cap)``.

Начальный синус входит только в ранний сегмент. Поздний сегмент получает
температуру раннего решения на ``t_cut`` либо как мягкую стыковку при
совместном обучении, либо как замороженное начальное условие. Производная по
времени в потерю не входит, пока это не запрошено отдельно.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from thermal_protection.collocation.temporal_segments import DecompositionCollocation, SegmentCollocation
from thermal_protection.losses.transient_two_layer import LOSS_FLOOR, LOSS_WEIGHT_CAP, layer_residual
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient


@dataclass
class DecompositionLosses:
    components: dict[str, Tensor]
    weights_source: tuple[str, ...]

    def floats(self) -> dict[str, float]:
        return {name: float(value.detach()) for name, value in self.components.items()}

    def weighted(self, weights: dict[str, float]) -> Tensor:
        missing = set(self.components) - set(weights)
        if missing:
            raise ValueError(f"weights are missing components: {sorted(missing)}")
        total = torch.zeros((), device=_device(self.components), dtype=_dtype(self.components))
        for name, value in self.components.items():
            total = total + float(weights[name]) * value
        return total


@dataclass(frozen=True)
class DecompositionWeightReport:
    initial_losses: dict[str, float]
    raw_weights: dict[str, float]
    weights: dict[str, float]
    loss_floor: float
    weight_cap: float
    weight_floor: float
    components_on_floor: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "initial_losses": self.initial_losses,
            "raw_weights": self.raw_weights,
            "weights": self.weights,
            "loss_floor": self.loss_floor,
            "weight_cap": self.weight_cap,
            "weight_floor": self.weight_floor,
            "components_on_floor": list(self.components_on_floor),
        }


def compute_joint_losses(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    batch: DecompositionCollocation,
    problem: TwoLayerTransient,
    match_time_derivative: bool = False,
) -> DecompositionLosses:
    """Совместная потеря раннего сегмента, позднего и стыка по времени.

    Поздний сегмент не сравнивается с ``sin(πx)``. Непрерывность температуры
    на ``t_cut`` связывает живые ранние и поздние сети. Непрерывность ``T_t``
    добавляется только при ``match_time_derivative``.
    """
    material_1, material_2 = _materials(problem)
    parts: dict[str, Tensor] = {}
    parts.update(_segment_terms(early_layer_1, early_layer_2, batch.early, problem, material_1, material_2, "early", sine_initial=True))
    parts.update(_segment_terms(late_layer_1, late_layer_2, batch.late, problem, material_1, material_2, "late", sine_initial=False))
    time_terms = _time_coupling(
        early_layer_1,
        early_layer_2,
        late_layer_1,
        late_layer_2,
        batch,
        match_time_derivative=match_time_derivative,
    )
    parts.update(time_terms)
    return DecompositionLosses(components=parts, weights_source=tuple(parts))


def compute_early_losses(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    batch: DecompositionCollocation,
    problem: TwoLayerTransient,
) -> DecompositionLosses:
    """Ранний сегмент до появления поздних сетей. Синус только при ``t = 0``."""
    material_1, material_2 = _materials(problem)
    parts = _segment_terms(
        early_layer_1,
        early_layer_2,
        batch.early,
        problem,
        material_1,
        material_2,
        "early",
        sine_initial=True,
    )
    return DecompositionLosses(components=parts, weights_source=tuple(parts))


def compute_late_losses(
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    batch: DecompositionCollocation,
    problem: TwoLayerTransient,
    target_1: Tensor,
    target_2: Tensor,
    match_time_derivative: bool = False,
    early_layer_1: nn.Module | None = None,
    early_layer_2: nn.Module | None = None,
) -> DecompositionLosses:
    """Поздний сегмент. Начальное условие — температура на ``t_cut``, не синус.

    ``target_*`` должны быть отделены от ранних параметров. Если запрошена
    непрерывность ``T_t``, ранние сети передаются только как замороженный
    источник производной; их параметры не должны требовать градиент.
    """
    material_1, material_2 = _materials(problem)
    parts = _segment_terms(
        late_layer_1,
        late_layer_2,
        batch.late,
        problem,
        material_1,
        material_2,
        "late",
        sine_initial=False,
    )
    if target_1.shape != batch.x_time_1.shape or target_2.shape != batch.x_time_2.shape:
        raise ValueError("late targets must match the time-coupling grid")
    if target_1.requires_grad or target_2.requires_grad:
        raise ValueError("late targets must be detached from the early networks")
    gap_1 = late_layer_1(batch.x_time_1, batch.t_time) - target_1
    gap_2 = late_layer_2(batch.x_time_2, batch.t_time) - target_2
    parts["late_initial"] = torch.mean(gap_1.square()) + torch.mean(gap_2.square())
    if match_time_derivative:
        if early_layer_1 is None or early_layer_2 is None:
            raise ValueError("derivative matching needs the frozen early networks")
        parts["time_derivative"] = _frozen_derivative_gap(
            early_layer_1,
            early_layer_2,
            late_layer_1,
            late_layer_2,
            batch,
        )
    return DecompositionLosses(components=parts, weights_source=tuple(parts))


def balance_decomposition_weights(
    components: DecompositionLosses,
    floor: float = LOSS_FLOOR,
    cap: float = LOSS_WEIGHT_CAP,
) -> DecompositionWeightReport:
    raw_weights: dict[str, float] = {}
    weights: dict[str, float] = {}
    weight_floor = 1.0 / cap
    for name, value in components.floats().items():
        raw = 1.0 / max(value, floor)
        raw_weights[name] = float(raw)
        weights[name] = float(min(cap, max(weight_floor, raw)))
    on_floor = tuple(name for name, value in weights.items() if abs(value - weight_floor) <= 1e-12)
    return DecompositionWeightReport(
        initial_losses=components.floats(),
        raw_weights=raw_weights,
        weights=weights,
        loss_floor=floor,
        weight_cap=cap,
        weight_floor=weight_floor,
        components_on_floor=on_floor,
    )


def temperature_and_flux(model: nn.Module, x: Tensor, t: Tensor, material: object) -> tuple[Tensor, Tensor]:
    """Температура и поток ``k(T) T_x`` без смены знака."""
    temperature = model(x, t)
    gradient = partial(temperature, x)
    conductivity = material.thermal_conductivity(temperature)
    return temperature, conductivity * gradient


def frozen_cut_targets(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    batch: DecompositionCollocation,
) -> tuple[Tensor, Tensor]:
    """Температура ранних сетей на разрезе, отделённая от их параметров."""
    was_training = (early_layer_1.training, early_layer_2.training)
    early_layer_1.eval()
    early_layer_2.eval()
    with torch.no_grad():
        target_1 = early_layer_1(batch.x_time_1, batch.t_time).detach()
        target_2 = early_layer_2(batch.x_time_2, batch.t_time).detach()
    early_layer_1.train(was_training[0])
    early_layer_2.train(was_training[1])
    return target_1, target_2


def _segment_terms(
    model_1: nn.Module,
    model_2: nn.Module,
    segment: SegmentCollocation,
    problem: TwoLayerTransient,
    material_1: ConstantMaterial,
    material_2: ConstantMaterial,
    prefix: str,
    sine_initial: bool,
) -> dict[str, Tensor]:
    physics_1 = torch.mean(layer_residual(model_1, segment.x_interior_1, segment.t_interior_1, material_1).square())
    physics_2 = torch.mean(layer_residual(model_2, segment.x_interior_2, segment.t_interior_2, material_2).square())
    left_gap = model_1(segment.x_left, segment.t_left) - problem.temperature_left
    right_gap = model_2(segment.x_right, segment.t_right) - problem.temperature_right
    boundary = torch.mean(left_gap.square()) + torch.mean(right_gap.square())
    temperature_1, flux_1 = temperature_and_flux(model_1, segment.x_interface, segment.t_interface, material_1)
    temperature_2, flux_2 = temperature_and_flux(model_2, segment.x_interface, segment.t_interface, material_2)
    terms = {
        f"{prefix}_physics_1": physics_1,
        f"{prefix}_physics_2": physics_2,
        f"{prefix}_boundary": boundary,
        f"{prefix}_interface_temperature": torch.mean((temperature_1 - temperature_2).square()),
        f"{prefix}_interface_flux": torch.mean((flux_1 - flux_2).square()),
    }
    if sine_initial:
        if not segment.has_initial:
            raise ValueError("the sine initial condition needs initial points")
        assert segment.x_initial_1 is not None and segment.t_initial_1 is not None
        assert segment.x_initial_2 is not None and segment.t_initial_2 is not None
        gap_1 = model_1(segment.x_initial_1, segment.t_initial_1) - problem.initial_temperature(segment.x_initial_1)
        gap_2 = model_2(segment.x_initial_2, segment.t_initial_2) - problem.initial_temperature(segment.x_initial_2)
        terms[f"{prefix}_initial"] = torch.mean(gap_1.square()) + torch.mean(gap_2.square())
    return terms


def _time_coupling(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    batch: DecompositionCollocation,
    match_time_derivative: bool,
) -> dict[str, Tensor]:
    temperature_early_1 = early_layer_1(batch.x_time_1, batch.t_time)
    temperature_late_1 = late_layer_1(batch.x_time_1, batch.t_time)
    temperature_early_2 = early_layer_2(batch.x_time_2, batch.t_time)
    temperature_late_2 = late_layer_2(batch.x_time_2, batch.t_time)
    terms = {
        "time_temperature": torch.mean((temperature_early_1 - temperature_late_1).square())
        + torch.mean((temperature_early_2 - temperature_late_2).square()),
    }
    if match_time_derivative:
        derivative_early_1 = partial(temperature_early_1, batch.t_time)
        derivative_late_1 = partial(temperature_late_1, batch.t_time)
        derivative_early_2 = partial(temperature_early_2, batch.t_time)
        derivative_late_2 = partial(temperature_late_2, batch.t_time)
        terms["time_derivative"] = torch.mean((derivative_early_1 - derivative_late_1).square()) + torch.mean(
            (derivative_early_2 - derivative_late_2).square()
        )
    return terms


def _frozen_derivative_gap(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    batch: DecompositionCollocation,
) -> Tensor:
    # Производная ранней сети нужна как число. ``no_grad`` здесь нельзя:
    # иначе граф по ``t`` не строится и ``partial`` не считается.
    early_1 = early_layer_1(batch.x_time_1, batch.t_time)
    early_2 = early_layer_2(batch.x_time_2, batch.t_time)
    target_1 = partial(early_1, batch.t_time).detach()
    target_2 = partial(early_2, batch.t_time).detach()
    late_1 = late_layer_1(batch.x_time_1, batch.t_time)
    late_2 = late_layer_2(batch.x_time_2, batch.t_time)
    gap_1 = partial(late_1, batch.t_time) - target_1
    gap_2 = partial(late_2, batch.t_time) - target_2
    return torch.mean(gap_1.square()) + torch.mean(gap_2.square())


def _materials(problem: TwoLayerTransient) -> tuple[ConstantMaterial, ConstantMaterial]:
    return (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )


def _device(components: dict[str, Tensor]) -> torch.device:
    return next(iter(components.values())).device


def _dtype(components: dict[str, Tensor]) -> torch.dtype:
    return next(iter(components.values())).dtype
