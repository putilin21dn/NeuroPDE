"""Потери уравнения, Дирихле и начального условия."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from thermal_protection.collocation.sampling import CollocationBatch
from thermal_protection.physics.problems import ConstantDiffusivityHeat, LinearConductivityHeat

HeatProblem = ConstantDiffusivityHeat | LinearConductivityHeat


@dataclass
class ComponentLosses:
    physics: Tensor
    boundary: Tensor
    initial: Tensor

    def values(self) -> dict[str, float]:
        return {
            "physics": float(self.physics.detach()),
            "boundary": float(self.boundary.detach()),
            "initial": float(self.initial.detach()),
        }

    def weighted(self, weights: dict[str, float]) -> Tensor:
        return (
            weights["physics"] * self.physics
            + weights["boundary"] * self.boundary
            + weights["initial"] * self.initial
        )


def compute_components(model: nn.Module, batch: CollocationBatch, problem: HeatProblem) -> ComponentLosses:
    residual = problem.residual(model, batch.x_interior, batch.t_interior)
    physics = torch.mean(residual.square())
    left = model(batch.x_left, batch.t_left) - problem.left(batch.t_left)
    right = model(batch.x_right, batch.t_right) - problem.right(batch.t_right)
    boundary = torch.mean(left.square()) + torch.mean(right.square())
    initial_error = model(batch.x_initial, batch.t_initial) - problem.initial(batch.x_initial)
    initial = torch.mean(initial_error.square())
    return ComponentLosses(physics=physics, boundary=boundary, initial=initial)


def balance_weights(components: ComponentLosses, floor: float = 1e-4, cap: float = 100.0) -> dict[str, float]:
    """Подобрать постоянные веса так, чтобы стартовые вклады были одного порядка.

    Веса считаются один раз и дальше не обучаются. Слишком малая стартовая
    компонента не получает вес выше ``cap``.
    """
    floored = {name: max(value, floor) for name, value in components.values().items()}
    anchor = sorted(floored.values())[len(floored) // 2]
    return {name: float(min(cap, max(1.0 / cap, anchor / value))) for name, value in floored.items()}
