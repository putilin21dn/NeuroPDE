"""Точки нестационарной двухслойной задачи.

Внутренние точки, торцы, начальный слой и стык не смешиваются.
Точки стыка — пары ``(ξ, t_j)`` с разными ``t_j``, а не копии одной точки.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from thermal_protection.collocation.time_sampling import TimeSampling, sample_random_times, time_grid
from thermal_protection.physics.multilayer import TwoLayerTransient


@dataclass
class TransientTwoLayerCollocation:
    x_interior_1: Tensor
    t_interior_1: Tensor
    x_interior_2: Tensor
    t_interior_2: Tensor
    x_left: Tensor
    t_left: Tensor
    x_right: Tensor
    t_right: Tensor
    x_initial_1: Tensor
    t_initial_1: Tensor
    x_initial_2: Tensor
    t_initial_2: Tensor
    x_interface: Tensor
    t_interface: Tensor


def sample_transient_two_layer(
    problem: TwoLayerTransient,
    n_interior: int,
    n_boundary: int,
    n_initial: int,
    n_interface: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    time_sampling: TimeSampling | None = None,
) -> TransientTwoLayerCollocation:
    """Собрать выборку с фиксированным seed.

    Первый слой: ``x ∈ [x_left, interface)``. Второй: ``x ∈ [interface, x_right)``.
    Время внутренних точек лежит в ``[t_min, t_final)``. Торцы и стык —
    сетки по времени, включая оба конца, без повторов. При ``time_sampling is None``
    или ``kind='uniform'`` это равномерные сетки эксперимента 4.
    Начальное условие берётся сеткой по своему отрезку при ``t = t_min``.

    Пространственные случайные точки потребляют генератор в том же порядке,
    что и раньше. Другой закон времени не сдвигает ``x``.
    """
    if min(n_interior, n_boundary, n_initial, n_interface) < 2:
        raise ValueError("collocation counts must be at least 2")
    sampling = time_sampling if time_sampling is not None else TimeSampling("uniform")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x_interior_1 = _uniform(n_interior, problem.x_left, problem.interface, generator, device, dtype).requires_grad_(True)
    t_interior_1 = _interior_time(n_interior, problem, sampling, generator, device, dtype)
    x_interior_2 = _uniform(n_interior, problem.interface, problem.x_right, generator, device, dtype).requires_grad_(True)
    t_interior_2 = _interior_time(n_interior, problem, sampling, generator, device, dtype)
    t_left = _boundary_time(n_boundary, problem, sampling, device, dtype)
    t_right = _boundary_time(n_boundary, problem, sampling, device, dtype)
    x_left = torch.full((n_boundary, 1), problem.x_left, device=device, dtype=dtype)
    x_right = torch.full((n_boundary, 1), problem.x_right, device=device, dtype=dtype)

    x_initial_1 = torch.linspace(problem.x_left, problem.interface, n_initial, device=device, dtype=dtype).view(-1, 1)
    x_initial_2 = torch.linspace(problem.interface, problem.x_right, n_initial, device=device, dtype=dtype).view(-1, 1)
    t_initial_1 = torch.full((n_initial, 1), problem.t_min, device=device, dtype=dtype)
    t_initial_2 = torch.full((n_initial, 1), problem.t_min, device=device, dtype=dtype)
    t_interface = _boundary_time(n_interface, problem, sampling, device, dtype)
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


def _interior_time(
    count: int,
    problem: TwoLayerTransient,
    sampling: TimeSampling,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if sampling.kind == "uniform":
        return _uniform(count, problem.t_min, problem.t_final, generator, device, dtype).requires_grad_(True)
    return sample_random_times(
        count,
        problem.t_min,
        problem.t_final,
        sampling,
        generator,
        device,
        dtype,
    ).requires_grad_(True)


def _boundary_time(
    count: int,
    problem: TwoLayerTransient,
    sampling: TimeSampling,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if sampling.kind == "uniform":
        return torch.linspace(problem.t_min, problem.t_final, count, device=device, dtype=dtype).view(-1, 1)
    return time_grid(count, problem.t_min, problem.t_final, sampling, device, dtype)


def _uniform(
    count: int,
    low: float,
    high: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    values = low + (high - low) * draw
    return values.to(device=device, dtype=dtype)
