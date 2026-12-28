"""Дополнительные метрики эксперимента 4.7 поверх оценки эксперимента 4.3."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation import field_metrics
from thermal_protection.evaluation.early_time import range_mask
from thermal_protection.evaluation.smooth_control import temperature_by_distance
from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.losses.conservative import global_energy_statement
from thermal_protection.models.time_parameterization import TimeMap
from thermal_protection.numerics.quadrature import gauss_legendre
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerTransient

ENERGY_INTERVALS = (
    (0.0, 0.001),
    (0.0, 0.01),
    (0.0, 0.1),
    (0.01, 0.1),
)


def extend_score(score: dict[str, float], dense: TransientEvaluation, problem: TwoLayerTransient) -> dict[str, float]:
    """Добавить раннее окно, ошибку слоёв, максимум потока и невязку без t = 0."""
    extended = dict(score)
    extended["early_relative_l2"] = _window_relative_l2(dense, 0.0, 0.001, False)
    extended["flux_max_abs"] = _flux_max_abs(dense)
    left = dense.x < problem.interface
    layer_1 = field_metrics(dense.pinn[:, left], dense.reference[:, left])
    layer_2 = field_metrics(dense.pinn[:, ~left], dense.reference[:, ~left])
    extended["layer_1_relative_l2"] = layer_1.relative_l2
    extended["layer_2_relative_l2"] = layer_2.relative_l2
    extended["layer_1_rmse"] = layer_1.rmse
    extended["layer_2_rmse"] = layer_2.rmse
    zero = np.abs(dense.t) <= 1e-12
    positive = ~zero
    extended["residual_rmse_excluding_t0"] = 0.5 * (
        _rmse(dense.residual_1[positive]) + _rmse(dense.residual_2[positive])
    )
    if np.any(zero):
        extended["residual_row_at_zero_finite"] = float(
            np.isfinite(dense.residual_1[zero]).all() and np.isfinite(dense.residual_2[zero]).all()
        )
    else:
        extended["residual_row_at_zero_finite"] = 1.0
    return extended


def distance_rows(dense: TransientEvaluation, problem: TwoLayerTransient) -> list[dict[str, float | str]]:
    return temperature_by_distance(dense.pinn, dense.reference, dense.x, problem.interface)


def energy_rows(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    device: torch.device,
) -> list[dict[str, float]]:
    nodes, weights = gauss_legendre(8, dtype=torch.float32, device=device)
    rows = []
    for t_a, t_b in ENERGY_INTERVALS:
        statement = global_energy_statement(model_layer_1, model_layer_2, problem, t_a, t_b, nodes, weights)
        storage = float(statement["storage"].detach())
        boundary = float(statement["boundary_flow"].detach())
        scale = max(abs(storage), abs(boundary), 1e-12)
        rows.append(
            {
                "t_a": t_a,
                "t_b": t_b,
                "storage": storage,
                "boundary_flow": boundary,
                "global_raw": float(statement["raw"].detach()),
                "global_relative": float(statement["raw"].detach()) / scale,
                "layer_1_raw": float(statement["layer_1_raw"].detach()),
                "layer_2_raw": float(statement["layer_2_raw"].detach()),
            }
        )
    return rows


def zero_time_derivative_finite(model: nn.Module, problem: TwoLayerTransient, device: torch.device) -> bool:
    x = torch.tensor([[0.25], [problem.interface]], dtype=torch.float32, device=device, requires_grad=True)
    t = torch.zeros_like(x, requires_grad=True)
    rate = partial(model(x, t), t)
    return bool(torch.isfinite(rate).all())


def derivative_scale(time_map: TimeMap, times: torch.Tensor) -> dict[str, float]:
    """Масштаб dτ/dt и произведения t dτ/dt на положительных временах выборки."""
    positive = times.detach().reshape(-1)
    positive = positive[positive > 0]
    slope = time_map.derivative(positive.view(-1, 1)).detach().reshape(-1)
    product = positive * slope
    return {
        "count": float(positive.numel()),
        "t_min": float(positive.min()),
        "derivative_min": float(slope.min()),
        "derivative_max": float(slope.max()),
        "product_max": float(product.max()),
        "derivative_finite": float(torch.isfinite(slope).all()),
    }


def _window_relative_l2(dense: TransientEvaluation, start: float, stop: float, right_closed: bool) -> float:
    mask = range_mask(dense.t, start, stop, right_closed)
    if not np.any(mask):
        return math.nan
    return field_metrics(dense.pinn[mask], dense.reference[mask]).relative_l2


def _flux_max_abs(dense: TransientEvaluation) -> float:
    error = np.concatenate(
        (
            dense.interface_flux_1 - dense.interface_flux_reference,
            dense.interface_flux_2 - dense.interface_flux_reference,
        )
    )
    return float(np.max(np.abs(error)))


def _rmse(values: np.ndarray) -> float:
    if values.size == 0 or not np.isfinite(values).all():
        return math.nan
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))
