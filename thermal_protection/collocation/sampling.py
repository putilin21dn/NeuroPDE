"""Фиксированная выборка точек для одной прямоугольной области."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from thermal_protection.physics.problems import Domain


@dataclass
class CollocationBatch:
    x_interior: Tensor
    t_interior: Tensor
    x_left: Tensor
    t_left: Tensor
    x_right: Tensor
    t_right: Tensor
    x_initial: Tensor
    t_initial: Tensor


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


def sample_collocation(
    domain: Domain,
    n_interior: int,
    n_boundary: int,
    n_initial: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> CollocationBatch:
    """Собрать внутренние, граничные и начальные точки.

    Внутренние ``x`` и ``t`` требуют градиент: по ним считается невязка.
    Начальное условие берётся равномерной сеткой по ``x``.
    """
    if min(n_interior, n_boundary, n_initial) < 2:
        raise ValueError("collocation counts must be at least 2")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    x_interior = _uniform(n_interior, domain.x_min, domain.x_max, generator, device, dtype).requires_grad_(True)
    t_interior = _uniform(n_interior, domain.t_min, domain.t_max, generator, device, dtype).requires_grad_(True)
    t_left = _uniform(n_boundary, domain.t_min, domain.t_max, generator, device, dtype)
    t_right = _uniform(n_boundary, domain.t_min, domain.t_max, generator, device, dtype)
    x_left = torch.full((n_boundary, 1), domain.x_min, device=device, dtype=dtype)
    x_right = torch.full((n_boundary, 1), domain.x_max, device=device, dtype=dtype)
    x_initial = torch.linspace(domain.x_min, domain.x_max, n_initial, device=device, dtype=dtype).view(-1, 1)
    t_initial = torch.full((n_initial, 1), domain.t_min, device=device, dtype=dtype)
    return CollocationBatch(
        x_interior=x_interior,
        t_interior=t_interior,
        x_left=x_left,
        t_left=t_left,
        x_right=x_right,
        t_right=t_right,
        x_initial=x_initial,
        t_initial=t_initial,
    )
