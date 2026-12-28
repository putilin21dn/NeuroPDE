"""Точки стационарной двухслойной задачи."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from thermal_protection.physics.multilayer import TwoLayerSteady


@dataclass
class TwoLayerCollocation:
    x_interior_1: Tensor
    x_interior_2: Tensor
    x_left: Tensor
    x_right: Tensor
    x_interface: Tensor


def sample_two_layer(
    problem: TwoLayerSteady,
    n_interior: int,
    n_interface: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> TwoLayerCollocation:
    """Внутренние точки каждого слоя и отдельные точки торцов и стыка.

    Внутренние точки первого слоя лежат в ``[x_left, interface)``, второго —
    в ``[interface, x_right)``. Стык и торцы задаются отдельно, поэтому
    невязка слоя не подменяет граничное условие.
    """
    if n_interior < 2 or n_interface < 1:
        raise ValueError("n_interior must be at least 2 and n_interface at least 1")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x_interior_1 = _uniform(n_interior, problem.x_left, problem.interface, generator, device, dtype).requires_grad_(True)
    x_interior_2 = _uniform(n_interior, problem.interface, problem.x_right, generator, device, dtype).requires_grad_(True)
    x_left = torch.full((1, 1), problem.x_left, device=device, dtype=dtype)
    x_right = torch.full((1, 1), problem.x_right, device=device, dtype=dtype)
    x_interface = torch.full((n_interface, 1), problem.interface, device=device, dtype=dtype).requires_grad_(True)
    return TwoLayerCollocation(
        x_interior_1=x_interior_1,
        x_interior_2=x_interior_2,
        x_left=x_left,
        x_right=x_right,
        x_interface=x_interface,
    )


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
