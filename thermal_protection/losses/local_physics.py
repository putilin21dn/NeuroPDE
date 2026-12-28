"""Локальная strong-form добавка поверх неизменной базовой потери.

``L_local = MSE(R_1) + MSE(R_2)`` считается по своим точкам каждого слоя.
Точки слоёв не склеиваются. Базовая потеря — тот же ``compute_transient_losses``,
что в E4.8, и сюда только прибавляется. FD-поле в этот модуль не входит.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from thermal_protection.collocation.local_band import LocalPoints
from thermal_protection.losses.transient_two_layer import TransientTwoLayerLosses, layer_residual
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient


def materials_for_problem(problem: TwoLayerTransient) -> tuple[ConstantMaterial, ConstantMaterial]:
    """Те же постоянные коэффициенты, что у базовой невязки. Они не обучаются."""
    return (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )


def local_physics_loss(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    points: LocalPoints,
    problem: TwoLayerTransient,
) -> Tensor:
    """Сумма двух MSE. Каждый MSE видит только свой слой и физические ``(x, t)``."""
    if points.x_1.shape[0] != points.x_2.shape[0]:
        raise RuntimeError("local MSE terms require equal point counts")
    material_1, material_2 = materials_for_problem(problem)
    residual_1 = layer_residual(model_layer_1, points.x_1, points.t_1, material_1)
    residual_2 = layer_residual(model_layer_2, points.x_2, points.t_2, material_2)
    if residual_1.shape[0] != points.x_1.shape[0] or residual_2.shape[0] != points.x_2.shape[0]:
        raise RuntimeError("residual batch was mixed or resized")
    loss_1 = torch.mean(residual_1.square())
    loss_2 = torch.mean(residual_2.square())
    total = loss_1 + loss_2
    if not bool(torch.isfinite(total.detach())):
        raise RuntimeError("local physics loss is not finite")
    return total


def weighted_physics(components: TransientTwoLayerLosses, weights: dict[str, float]) -> float:
    """Взвешенная базовая физика ``w_1 L_1 + w_2 L_2`` без интерфейса и границ."""
    value = float(weights["physics_1"]) * float(components.physics_1.detach())
    value += float(weights["physics_2"]) * float(components.physics_2.detach())
    if not math.isfinite(value) or value < 0.0:
        raise RuntimeError("weighted physics loss is not a finite non-negative number")
    return value


def lambda_from_physics_fraction(alpha: float, weighted_physics_loss: float, local_mse: float) -> float:
    """``λ``, при котором на старте ``λ L_local = α`` от взвешенной базовой физики.

    ``α`` — доля, например 0.1 или 0.3. ``λ`` замораживается и дальше не
    подстраивается. Обучаемых ``log_sigma`` здесь нет.
    """
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")
    if not math.isfinite(weighted_physics_loss) or weighted_physics_loss <= 0.0:
        raise ValueError("weighted physics loss must be finite and positive")
    if not math.isfinite(local_mse) or local_mse <= 0.0:
        raise ValueError("local MSE must be finite and positive")
    value = float(alpha) * float(weighted_physics_loss) / float(local_mse)
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError("lambda_local is not finite and positive")
    return value


def total_loss(
    components: TransientTwoLayerLosses,
    weights: dict[str, float],
    local: Tensor,
    lambda_local: float,
) -> Tensor:
    """``L_base + λ L_local``. Базовые веса не переписываются."""
    if not math.isfinite(lambda_local) or lambda_local < 0.0:
        raise ValueError("lambda_local must be finite and non-negative")
    base = components.weighted(weights)
    if local.ndim != 0:
        raise ValueError("local loss must be a scalar")
    if local.device != base.device or local.dtype != base.dtype:
        raise RuntimeError("local loss device or dtype does not match the base loss")
    if not bool(torch.isfinite(local.detach())) or not bool(torch.isfinite(base.detach())):
        raise RuntimeError("base or local loss is not finite")
    return base + float(lambda_local) * local
