"""Интегральный баланс энергии и гибрид с потоковой невязкой.

Для постоянного ``k`` потоковая форма ``ρ c T_t - ∂_x(k T_x)`` совпадает
с ``ρ c T_t - k T_xx``. Интегральный остаток — это интеграл той же невязки
по контрольному объёму. Деление на меру ``Δx Δt`` переводит абсолютный
дисбаланс энергии в среднюю невязку той же размерности, что и точечная
форма. Нуль при этом не сдвигается: удельный остаток нулевой тогда и
только тогда, когда нулевой интегральный баланс.

Начальное условие в сумму не входит. Непрерывность ``T_t`` на стыке
не требуется.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from thermal_protection.collocation.control_volumes import ControlVolumes
from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.losses.transient_two_layer import LOSS_FLOOR, LOSS_WEIGHT_CAP, _temperature_and_flux
from thermal_protection.numerics.quadrature import gauss_legendre, integrate_nodes, map_interval
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient

PURE_WEAK_FRACTION = 1.0
HYBRID_FRACTIONS = (0.75, 0.5, 0.25)


@dataclass
class ConservativeLosses:
    weak_1: Tensor
    weak_2: Tensor
    strong_1: Tensor
    strong_2: Tensor
    boundary: Tensor
    interface_temperature: Tensor
    interface_flux: Tensor

    @property
    def weak(self) -> Tensor:
        return self.weak_1 + self.weak_2

    @property
    def strong(self) -> Tensor:
        return self.strong_1 + self.strong_2

    def logged(self) -> dict[str, float]:
        return {
            "weak_1": float(self.weak_1.detach()),
            "weak_2": float(self.weak_2.detach()),
            "weak": float(self.weak.detach()),
            "strong_1": float(self.strong_1.detach()),
            "strong_2": float(self.strong_2.detach()),
            "strong": float(self.strong.detach()),
            "boundary": float(self.boundary.detach()),
            "interface_temperature": float(self.interface_temperature.detach()),
            "interface_flux": float(self.interface_flux.detach()),
        }

    def total(self, weights: dict[str, float]) -> Tensor:
        return (
            float(weights["weak"]) * self.weak
            + float(weights["strong"]) * self.strong
            + float(weights["boundary"]) * self.boundary
            + float(weights["interface_temperature"]) * self.interface_temperature
            + float(weights["interface_flux"]) * self.interface_flux
        )


def material_for_layer(problem: TwoLayerTransient, layer_index: int) -> ConstantMaterial:
    if layer_index == 0:
        return ConstantMaterial(
            problem.conductivity_1,
            problem.density_1,
            problem.specific_heat_1,
            name="layer_1",
        )
    if layer_index == 1:
        return ConstantMaterial(
            problem.conductivity_2,
            problem.density_2,
            problem.specific_heat_2,
            name="layer_2",
        )
    raise ValueError("layer_index must be 0 or 1")


def weak_balance(
    model: nn.Module,
    volumes: ControlVolumes,
    material: ConstantMaterial,
    nodes: Tensor,
    weights: Tensor,
) -> tuple[Tensor, Tensor]:
    """Абсолютный остаток ``R`` и удельный остаток ``R / (Δx Δt)``.

    Обе части баланса имеют размерность ``ρ c T Δx``: это энергия на единицу
    площади в одномерной постановке. Удельный остаток имеет размерность
    ``ρ c T / Δt``, как точечная невязка уравнения.
    """
    if len(volumes) == 0:
        raise ValueError("weak balance needs at least one control volume")
    capacity = material.volumetric_heat_capacity(volumes.x_a)
    storage = capacity * _temperature_jump_integral(model, volumes, nodes, weights)
    flow = _flux_jump_integral(model, volumes, material, nodes, weights)
    raw = storage - flow
    measure = volumes.dx * volumes.dt
    return raw, raw / measure


def strong_mean_square(
    model: nn.Module,
    x: Tensor,
    t: Tensor,
    material: ConstantMaterial,
    *,
    create_graph: bool,
) -> Tensor:
    """``E[(ρ c T_t - ∂_x(k T_x))^2]`` на переданных точках."""
    if x.shape != t.shape or x.ndim != 2 or x.shape[1] != 1:
        raise ValueError("x and t must both have shape (N, 1)")
    x_leaf = x.detach().requires_grad_(True)
    t_leaf = t.detach().requires_grad_(True)
    temperature = model(x_leaf, t_leaf)
    temperature_t = _derivative(temperature, t_leaf, create_graph=create_graph)
    temperature_x = _derivative(temperature, x_leaf, create_graph=True)
    flux = material.thermal_conductivity(temperature) * temperature_x
    divergence = _derivative(flux, x_leaf, create_graph=create_graph)
    capacity = material.volumetric_heat_capacity(temperature)
    residual = capacity * temperature_t - divergence
    loss = torch.mean(residual.square())
    if create_graph:
        return loss
    return loss.detach()


def strong_residual_values(
    model: nn.Module,
    x: Tensor,
    t: Tensor,
    material: ConstantMaterial,
) -> Tensor:
    """Точечная невязка без графа по параметрам. Форма совпадает с ``x``."""
    x_leaf = x.detach().requires_grad_(True)
    t_leaf = t.detach().requires_grad_(True)
    temperature = model(x_leaf, t_leaf)
    temperature_t = _derivative(temperature, t_leaf, create_graph=False)
    temperature_x = _derivative(temperature, x_leaf, create_graph=True)
    flux = material.thermal_conductivity(temperature) * temperature_x
    divergence = _derivative(flux, x_leaf, create_graph=False)
    capacity = material.volumetric_heat_capacity(temperature)
    return (capacity * temperature_t - divergence).detach()


def boundary_loss(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    problem: TwoLayerTransient,
) -> Tensor:
    left_gap = model_layer_1(batch.x_left, batch.t_left) - problem.temperature_left
    right_gap = model_layer_2(batch.x_right, batch.t_right) - problem.temperature_right
    return torch.mean(left_gap.square()) + torch.mean(right_gap.square())


def interface_losses(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    x_interface: Tensor,
    t_interface: Tensor,
    problem: TwoLayerTransient,
) -> tuple[Tensor, Tensor]:
    """Непрерывность температуры и потока ``k T_x`` без смены знака."""
    material_1 = material_for_layer(problem, 0)
    material_2 = material_for_layer(problem, 1)
    temperature_1, flux_1 = _temperature_and_flux(model_layer_1, x_interface, t_interface, material_1)
    temperature_2, flux_2 = _temperature_and_flux(model_layer_2, x_interface, t_interface, material_2)
    return torch.mean((temperature_1 - temperature_2).square()), torch.mean((flux_1 - flux_2).square())


def compute_conservative_losses(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    volumes: ControlVolumes,
    problem: TwoLayerTransient,
    nodes: Tensor,
    weights: Tensor,
    *,
    include_strong_graph: bool,
    include_weak_graph: bool = True,
) -> ConservativeLosses:
    """Собрать компоненты. Начальный штраф не создаётся.

    ``include_weak_graph=False`` оставляет удельный остаток в истории, но
    отсоединяет его от параметров. Так чистая strong-form не получает
    градиент интегрального члена. Поток внутри остатка по-прежнему считается
    автодифференцированием: отсоединяется уже скаляр потери.
    """
    weak_1 = _layer_weak_loss(model_layer_1, volumes, problem, 0, nodes, weights)
    weak_2 = _layer_weak_loss(model_layer_2, volumes, problem, 1, nodes, weights)
    if not include_weak_graph:
        weak_1 = weak_1.detach()
        weak_2 = weak_2.detach()
    strong_1 = strong_mean_square(
        model_layer_1,
        batch.x_interior_1,
        batch.t_interior_1,
        material_for_layer(problem, 0),
        create_graph=include_strong_graph,
    )
    strong_2 = strong_mean_square(
        model_layer_2,
        batch.x_interior_2,
        batch.t_interior_2,
        material_for_layer(problem, 1),
        create_graph=include_strong_graph,
    )
    boundary = boundary_loss(model_layer_1, model_layer_2, batch, problem)
    interface_temperature, interface_flux = interface_losses(
        model_layer_1,
        model_layer_2,
        batch.x_interface,
        batch.t_interface,
        problem,
    )
    return ConservativeLosses(
        weak_1=weak_1,
        weak_2=weak_2,
        strong_1=strong_1,
        strong_2=strong_2,
        boundary=boundary,
        interface_temperature=interface_temperature,
        interface_flux=interface_flux,
    )


def energy_statement(
    model: nn.Module,
    x_a: Tensor,
    x_b: Tensor,
    t_a: Tensor,
    t_b: Tensor,
    material: ConstantMaterial,
    nodes: Tensor,
    weights: Tensor,
) -> dict[str, Tensor]:
    """Баланс одного отрезка: запас минус интеграл разности потоков на концах."""
    volumes = ControlVolumes(
        x_a=x_a,
        x_b=x_b,
        t_a=t_a,
        t_b=t_b,
        layer_index=torch.zeros(x_a.shape[0], dtype=torch.long, device=x_a.device),
        dx=x_b - x_a,
        dt=t_b - t_a,
        distance_to_interface=torch.zeros_like(x_a),
        spatial_class=tuple("custom" for _ in range(x_a.shape[0])),
        temporal_class=tuple("custom" for _ in range(x_a.shape[0])),
    )
    raw, specific = weak_balance(model, volumes, material, nodes, weights)
    capacity = material.volumetric_heat_capacity(x_a)
    storage = capacity * _temperature_jump_integral(model, volumes, nodes, weights)
    flow = _flux_jump_integral(model, volumes, material, nodes, weights)
    return {"storage": storage, "flow": flow, "raw": raw, "specific": specific}


def global_energy_statement(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    t_a: float,
    t_b: float,
    nodes: Tensor,
    weights: Tensor,
) -> dict[str, Tensor]:
    """Глобальный баланс и баланс каждого слоя на одном временном интервале.

    Внутренние потоки сокращаются в сумме слоёв только если поток на стыке
    непрерывен. Их вклад сохраняется отдельным интегралом.
    """
    device = nodes.device
    dtype = nodes.dtype
    t_start = torch.full((1, 1), t_a, device=device, dtype=dtype)
    t_stop = torch.full((1, 1), t_b, device=device, dtype=dtype)
    layer_1 = energy_statement(
        model_layer_1,
        torch.full((1, 1), problem.x_left, device=device, dtype=dtype),
        torch.full((1, 1), problem.interface, device=device, dtype=dtype),
        t_start,
        t_stop,
        material_for_layer(problem, 0),
        nodes,
        weights,
    )
    layer_2 = energy_statement(
        model_layer_2,
        torch.full((1, 1), problem.interface, device=device, dtype=dtype),
        torch.full((1, 1), problem.x_right, device=device, dtype=dtype),
        t_start,
        t_stop,
        material_for_layer(problem, 1),
        nodes,
        weights,
    )
    interface_flow = _interface_flux_integral(
        model_layer_1,
        model_layer_2,
        problem,
        t_start,
        t_stop,
        nodes,
        weights,
    )
    storage = layer_1["storage"] + layer_2["storage"]
    boundary_flow = _boundary_flux_integral(model_layer_1, model_layer_2, problem, t_start, t_stop, nodes, weights)
    raw = storage - boundary_flow
    return {
        "storage": storage,
        "boundary_flow": boundary_flow,
        "raw": raw,
        "layer_1_raw": layer_1["raw"],
        "layer_2_raw": layer_2["raw"],
        "interface_flux_integral": interface_flow,
        "layer_1_storage": layer_1["storage"],
        "layer_2_storage": layer_2["storage"],
    }


def resolve_weights(opening: dict[str, float], weak_fraction: float) -> dict[str, object]:
    """Зафиксировать веса до цикла и разделить физический бюджет.

    Сначала каждая компонента получает вес ``clip(1 / max(L, floor))`` —
    то же правило, что в экспериментах 3 и 4. Для гибрида сумма физики
    равна полусумме двух уже сбалансированных вкладов, а заданная доля
    делит именно этот один бюджет. Так 75/25 не удваивает физику
    относительно чистой интегральной потери. Чистая strong-form
    (``weak_fraction = 0``) берёт бюджет только из точечной невязки,
    симметрично чистой weak-form. Повторная отсечка после деления не
    делается: она сломала бы долю.
    """
    if not math.isfinite(weak_fraction) or weak_fraction < 0.0 or weak_fraction > 1.0:
        raise ValueError("weak_fraction must lie in [0, 1]")
    strong_fraction = 0.0 if weak_fraction == 1.0 else 1.0 - weak_fraction
    names = ("weak", "strong", "boundary", "interface_temperature", "interface_flux")
    missing = [name for name in names if name not in opening]
    if missing:
        raise ValueError(f"opening losses are missing {missing}")
    raw: dict[str, float] = {}
    balanced: dict[str, float] = {}
    weight_floor = 1.0 / LOSS_WEIGHT_CAP
    for name in names:
        value = float(opening[name])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"opening loss {name} must be finite and non-negative")
        raw_weight = 1.0 / max(value, LOSS_FLOOR)
        raw[name] = float(raw_weight)
        balanced[name] = float(min(LOSS_WEIGHT_CAP, max(weight_floor, raw_weight)))
    weak_contribution = balanced["weak"] * float(opening["weak"])
    strong_contribution = balanced["strong"] * float(opening["strong"])
    if weak_fraction == 1.0:
        budget = weak_contribution
    elif weak_fraction == 0.0:
        budget = strong_contribution
    else:
        budget = 0.5 * (weak_contribution + strong_contribution)
    if (weak_fraction > 0.0 and float(opening["weak"]) == 0.0) or (
        strong_fraction > 0.0 and float(opening["strong"]) == 0.0
    ):
        raise ValueError("cannot split a zero physics loss")
    effective = dict(balanced)
    effective["weak"] = float(weak_fraction * budget / float(opening["weak"])) if weak_fraction > 0.0 else 0.0
    effective["strong"] = float(strong_fraction * budget / float(opening["strong"])) if strong_fraction > 0.0 else 0.0
    initial_weighted = {name: effective[name] * float(opening[name]) for name in names}
    return {
        "opening": {name: float(opening[name]) for name in names},
        "raw_weights": raw,
        "balanced_weights": balanced,
        "weights": effective,
        "weak_fraction": float(weak_fraction),
        "strong_fraction": float(strong_fraction),
        "physics_budget": float(budget),
        "initial_weighted": initial_weighted,
        "loss_floor": LOSS_FLOOR,
        "weight_cap": LOSS_WEIGHT_CAP,
        "weight_floor": weight_floor,
        "on_floor": [name for name, value in balanced.items() if abs(value - weight_floor) <= 1e-12],
        "on_cap": [name for name, value in balanced.items() if abs(value - LOSS_WEIGHT_CAP) <= 1e-12],
    }


def quadrature_rule(order: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    return gauss_legendre(order, dtype=dtype, device=device)


def _layer_weak_loss(
    model: nn.Module,
    volumes: ControlVolumes,
    problem: TwoLayerTransient,
    layer_index: int,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    layer_volumes = volumes.layer(layer_index)
    _raw, specific = weak_balance(model, layer_volumes, material_for_layer(problem, layer_index), nodes, weights)
    return torch.mean(specific.square())


def _temperature_jump_integral(model: nn.Module, volumes: ControlVolumes, nodes: Tensor, weights: Tensor) -> Tensor:
    x_quad = map_interval(volumes.x_a, volumes.x_b, nodes)
    temperature_late = _evaluate_temperature(model, x_quad, volumes.t_b)
    temperature_early = _evaluate_temperature(model, x_quad, volumes.t_a)
    return integrate_nodes(temperature_late - temperature_early, weights, volumes.x_a, volumes.x_b)


def _flux_jump_integral(
    model: nn.Module,
    volumes: ControlVolumes,
    material: ConstantMaterial,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    t_quad = map_interval(volumes.t_a, volumes.t_b, nodes)
    flux_right = _evaluate_flux(model, volumes.x_b, t_quad, material)
    flux_left = _evaluate_flux(model, volumes.x_a, t_quad, material)
    return integrate_nodes(flux_right - flux_left, weights, volumes.t_a, volumes.t_b)


def _evaluate_temperature(model: nn.Module, x_quad: Tensor, time: Tensor) -> Tensor:
    count, order = x_quad.shape
    x_flat = x_quad.reshape(-1, 1)
    t_flat = time.repeat_interleave(order, dim=0)
    return model(x_flat, t_flat).reshape(count, order)


def _evaluate_flux(model: nn.Module, x_end: Tensor, t_quad: Tensor, material: ConstantMaterial) -> Tensor:
    count, order = t_quad.shape
    x_flat = x_end.repeat_interleave(order, dim=0).detach().requires_grad_(True)
    t_flat = t_quad.reshape(-1, 1)
    temperature = model(x_flat, t_flat)
    slope = _derivative(temperature, x_flat, create_graph=True)
    conductivity = material.thermal_conductivity(temperature)
    return (conductivity * slope).reshape(count, order)


def _boundary_flux_integral(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    t_a: Tensor,
    t_b: Tensor,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    """``∫ (q(x_right) - q(x_left)) dt``."""
    t_quad = map_interval(t_a, t_b, nodes)
    right = _evaluate_flux(model_layer_2, _filled(problem.x_right, t_a), t_quad, material_for_layer(problem, 1))
    left = _evaluate_flux(model_layer_1, _filled(problem.x_left, t_a), t_quad, material_for_layer(problem, 0))
    return integrate_nodes(right - left, weights, t_a, t_b)


def _interface_flux_integral(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    t_a: Tensor,
    t_b: Tensor,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    """``∫ (q_1(ξ) - q_2(ξ)) dt``. При непрерывном потоке интеграл нулевой."""
    t_quad = map_interval(t_a, t_b, nodes)
    x_interface = _filled(problem.interface, t_a)
    flux_1 = _evaluate_flux(model_layer_1, x_interface, t_quad, material_for_layer(problem, 0))
    flux_2 = _evaluate_flux(model_layer_2, x_interface, t_quad, material_for_layer(problem, 1))
    return integrate_nodes(flux_1 - flux_2, weights, t_a, t_b)


def _filled(value: float, like: Tensor) -> Tensor:
    return torch.full_like(like, value)


def _derivative(outputs: Tensor, inputs: Tensor, *, create_graph: bool) -> Tensor:
    if outputs.shape[0] != inputs.shape[0]:
        raise ValueError("derivative batch sizes must match")
    if not inputs.requires_grad:
        raise ValueError("derivative expects a differentiable input")
    (derivative,) = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=create_graph,
        retain_graph=True,
    )
    return derivative
