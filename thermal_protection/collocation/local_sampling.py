"""Коллокация с заранее заданным сгущением у стыка и в начальном окне.

Общее число точек совпадает с экспериментом 4. Сгущение — это перераспределение
того же бюджета, а не добавка точек и не адаптация по уже посчитанной невязке.

Пространство, режим ``interface``. Доля ``local_fraction`` координат слоя
берётся равномерно из полосы ширины ``ε`` у стыка, остальные — равномерно
по всему слою. Полоса первого слоя — ``[ξ-ε, ξ)``, второго — ``[ξ, ξ+ε)``.
Зазора между слоями нет: стык по-прежнему одна точка ``ξ``.

Время, режим ``early``. Доля ``early_fraction`` времён берётся равномерно из
``[t_min, t_min + window)``, остальные — равномерно из всего отрезка.
Тот же закон применяется к сетке стыка. Торцы остаются равномерными на
всём отрезке: их бюджет не переносится в угол ``(ξ, 0)``.

При обоих режимах ``uniform`` выборка совпадает с ``sample_transient_two_layer``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from thermal_protection.collocation.transient_two_layer import (
    TransientTwoLayerCollocation,
    sample_transient_two_layer,
)
from thermal_protection.physics.multilayer import TwoLayerTransient

SPACE_UNIFORM = "uniform"
SPACE_INTERFACE = "interface"
TIME_UNIFORM = "uniform"
TIME_EARLY = "early"


def enrichment_ratio(fraction: float, wide: float, narrow: float) -> float:
    """Во сколько раз плотность в узкой зоне выше плотности вне неё.

    Доля ``fraction`` точек лежит равномерно в отрезке длины ``narrow``,
    доля ``1 - fraction`` — равномерно во всём отрезке длины ``wide``.
    """
    if not math.isfinite(fraction) or fraction <= 0.0 or fraction > 1.0:
        raise ValueError("fraction must lie in (0, 1]")
    if not math.isfinite(wide) or not math.isfinite(narrow) or wide <= 0.0 or narrow <= 0.0:
        raise ValueError("widths must be finite and positive")
    if narrow > wide + 1e-12:
        raise ValueError("narrow zone cannot be wider than the whole interval")
    if fraction == 1.0:
        return math.inf
    return 1.0 + (fraction / (1.0 - fraction)) * (wide / narrow)


def sample_local_two_layer(
    problem: TwoLayerTransient,
    n_interior: int,
    n_boundary: int,
    n_initial: int,
    n_interface: int,
    seed: int,
    device: torch.device,
    *,
    space: str = SPACE_UNIFORM,
    time_law: str = TIME_UNIFORM,
    epsilon: float | None = None,
    time_window: float | None = None,
    local_fraction: float = 0.5,
    early_fraction: float = 0.5,
    dtype: torch.dtype = torch.float32,
) -> TransientTwoLayerCollocation:
    """Собрать выборку. При равномерном законе путь совпадает с экспериментом 4."""
    if space not in {SPACE_UNIFORM, SPACE_INTERFACE}:
        raise ValueError("space must be uniform or interface")
    if time_law not in {TIME_UNIFORM, TIME_EARLY}:
        raise ValueError("time_law must be uniform or early")
    if space == SPACE_UNIFORM and time_law == TIME_UNIFORM:
        return sample_transient_two_layer(
            problem,
            n_interior,
            n_boundary,
            n_initial,
            n_interface,
            seed,
            device,
            dtype=dtype,
        )
    if min(n_interior, n_boundary, n_initial, n_interface) < 2:
        raise ValueError("collocation counts must be at least 2")
    _check_fraction(local_fraction, "local_fraction")
    _check_fraction(early_fraction, "early_fraction")
    if space == SPACE_INTERFACE:
        _check_epsilon(problem, epsilon)
    if time_law == TIME_EARLY:
        _check_window(problem, time_window)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x_interior_1, t_interior_1 = _layer_interior(
        n_interior,
        problem.x_left,
        problem.interface,
        problem,
        generator,
        device,
        dtype,
        space,
        time_law,
        epsilon,
        time_window,
        local_fraction,
        early_fraction,
        left_of_interface=True,
    )
    x_interior_2, t_interior_2 = _layer_interior(
        n_interior,
        problem.interface,
        problem.x_right,
        problem,
        generator,
        device,
        dtype,
        space,
        time_law,
        epsilon,
        time_window,
        local_fraction,
        early_fraction,
        left_of_interface=False,
    )
    t_left = torch.linspace(problem.t_min, problem.t_final, n_boundary, device=device, dtype=dtype).view(-1, 1)
    t_right = torch.linspace(problem.t_min, problem.t_final, n_boundary, device=device, dtype=dtype).view(-1, 1)
    x_left = torch.full((n_boundary, 1), problem.x_left, device=device, dtype=dtype)
    x_right = torch.full((n_boundary, 1), problem.x_right, device=device, dtype=dtype)
    x_initial_1 = torch.linspace(problem.x_left, problem.interface, n_initial, device=device, dtype=dtype).view(-1, 1)
    x_initial_2 = torch.linspace(problem.interface, problem.x_right, n_initial, device=device, dtype=dtype).view(-1, 1)
    t_initial_1 = torch.full((n_initial, 1), problem.t_min, device=device, dtype=dtype)
    t_initial_2 = torch.full((n_initial, 1), problem.t_min, device=device, dtype=dtype)
    if time_law == TIME_EARLY:
        t_interface = _mixed_time_grid(
            n_interface,
            float(problem.t_min),
            float(problem.t_final),
            float(time_window),
            early_fraction,
            device,
            dtype,
        )
    else:
        t_interface = torch.linspace(problem.t_min, problem.t_final, n_interface, device=device, dtype=dtype).view(-1, 1)
    x_interface = torch.full((n_interface, 1), problem.interface, device=device, dtype=dtype).requires_grad_(True)
    return TransientTwoLayerCollocation(
        x_interior_1=x_interior_1,
        t_interior_1=t_interior_1,
        x_interior_2=x_interior_2,
        t_interior_2=t_interior_2,
        x_left=x_left,
        t_left=t_left,
        x_right=x_right,
        t_right=t_right,
        x_initial_1=x_initial_1,
        t_initial_1=t_initial_1,
        x_initial_2=x_initial_2,
        t_initial_2=t_initial_2,
        x_interface=x_interface,
        t_interface=t_interface,
    )


def _layer_interior(
    count: int,
    x_low: float,
    x_high: float,
    problem: TwoLayerTransient,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    space: str,
    time_law: str,
    epsilon: float | None,
    time_window: float | None,
    local_fraction: float,
    early_fraction: float,
    left_of_interface: bool,
) -> tuple[Tensor, Tensor]:
    if space == SPACE_INTERFACE:
        band_low, band_high = _band(problem, float(epsilon), left_of_interface)
        n_local = _share(count, local_fraction)
        n_bulk = count - n_local
        x_parts = []
        if n_bulk:
            x_parts.append(_uniform(n_bulk, x_low, x_high, generator))
        if n_local:
            x_parts.append(_uniform(n_local, band_low, band_high, generator))
        x_values = torch.cat(x_parts, dim=0)
    else:
        x_values = _uniform(count, x_low, x_high, generator)
    if time_law == TIME_EARLY:
        n_early = _share(count, early_fraction)
        n_rest = count - n_early
        t_parts = []
        if n_rest:
            t_parts.append(_uniform(n_rest, problem.t_min, problem.t_final, generator))
        if n_early:
            t_parts.append(_uniform(n_early, problem.t_min, float(problem.t_min) + float(time_window), generator))
        t_values = torch.cat(t_parts, dim=0)
    else:
        t_values = _uniform(count, problem.t_min, problem.t_final, generator)
    if x_values.shape[0] != count or t_values.shape[0] != count:
        raise RuntimeError("local collocation did not keep the requested point count")
    x_tensor = x_values.to(device=device, dtype=dtype).requires_grad_(True)
    t_tensor = t_values.to(device=device, dtype=dtype).requires_grad_(True)
    return x_tensor, t_tensor


def _band(problem: TwoLayerTransient, epsilon: float, left_of_interface: bool) -> tuple[float, float]:
    if left_of_interface:
        return max(float(problem.x_left), float(problem.interface) - epsilon), float(problem.interface)
    return float(problem.interface), min(float(problem.x_right), float(problem.interface) + epsilon)


def _mixed_time_grid(
    count: int,
    t_min: float,
    t_final: float,
    window: float,
    fraction: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    n_early = _share(count, fraction)
    n_rest = count - n_early
    parts: list[Tensor] = []
    if n_early:
        parts.append(torch.linspace(t_min, t_min + window, n_early, device=device, dtype=dtype))
    if n_rest:
        if n_early:
            rest = torch.linspace(t_min, t_final, n_rest + 1, device=device, dtype=dtype)[1:]
        else:
            rest = torch.linspace(t_min, t_final, n_rest, device=device, dtype=dtype)
        parts.append(rest)
    values = torch.cat(parts)
    if values.numel() != count:
        raise RuntimeError(f"interface time grid has {values.numel()} points, expected {count}")
    return values.view(-1, 1)


def _share(count: int, fraction: float) -> int:
    share = int(round(count * fraction))
    return min(max(share, 0), count)


def _uniform(count: int, low: float, high: float, generator: torch.Generator) -> Tensor:
    if count < 1:
        raise ValueError("uniform draw must contain at least one point")
    if high <= low:
        raise ValueError("uniform interval must have positive length")
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    return low + (high - low) * draw


def _check_fraction(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"{name} must lie in (0, 1]")


def _check_epsilon(problem: TwoLayerTransient, epsilon: float | None) -> None:
    width = min(float(problem.interface - problem.x_left), float(problem.x_right - problem.interface))
    if epsilon is None or not math.isfinite(epsilon) or epsilon <= 0.0 or epsilon >= width:
        raise ValueError("epsilon must be finite, positive and narrower than either layer")


def _check_window(problem: TwoLayerTransient, window: float | None) -> None:
    duration = float(problem.t_final - problem.t_min)
    if window is None or not math.isfinite(window) or window <= 0.0 or window >= duration:
        raise ValueError("time window must be finite, positive and shorter than the time interval")
