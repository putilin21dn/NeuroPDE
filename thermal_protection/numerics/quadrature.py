"""Квадратура Гаусса–Лежандра, сохраняющая autograd.

Узлы и веса заданы на ``[-1, 1]``. На отрезок ``[a, b]`` они переносятся
аффинным отображением, поэтому множитель ``(b - a) / 2`` стоит снаружи суммы.
Узлы — константы. Градиент идёт через значения функции, а не через узлы.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor


def gauss_legendre(order: int, *, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
    """Узлы и веса Гаусса–Лежандра порядка ``order`` на ``[-1, 1]``."""
    if order < 1:
        raise ValueError("quadrature order must be positive")
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(order))
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    return nodes, weights


def map_interval(left: Tensor, right: Tensor, nodes: Tensor) -> Tensor:
    """Перенести узлы ``[-1, 1]`` в каждый отрезок.

    ``left`` и ``right`` имеют форму ``(N, 1)``, ``nodes`` — ``(Q,)``.
    Результат имеет форму ``(N, Q)`` и лежит внутри соответствующего отрезка.
    """
    _require_ends(left, right)
    if nodes.ndim != 1:
        raise ValueError(f"nodes must have shape (Q,), got {tuple(nodes.shape)}")
    return 0.5 * (left + right) + 0.5 * (right - left) * nodes.view(1, -1)


def integrate_nodes(values: Tensor, weights: Tensor, left: Tensor, right: Tensor) -> Tensor:
    """Проинтегрировать значения уже в узлах Гаусса.

    ``values`` имеет форму ``(N, Q)``, ``weights`` — ``(Q,)`` на ``[-1, 1]``.
    Результат имеет форму ``(N, 1)``.
    """
    _require_ends(left, right)
    if values.ndim != 2:
        raise ValueError(f"values must have shape (N, Q), got {tuple(values.shape)}")
    if weights.ndim != 1 or weights.shape[0] != values.shape[1]:
        raise ValueError("weights must match the quadrature axis of values")
    if left.shape[0] != values.shape[0]:
        raise ValueError("left and values must have the same batch size")
    length = right - left
    return 0.5 * length * torch.sum(values * weights.view(1, -1), dim=1, keepdim=True)


def integrate_callable(
    function,
    left: Tensor,
    right: Tensor,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    """``∫_left^right function(x) dx`` по строкам батча."""
    samples = map_interval(left, right, nodes)
    values = function(samples)
    if values.shape != samples.shape:
        raise ValueError("function must keep the (N, Q) shape of the quadrature nodes")
    return integrate_nodes(values, weights, left, right)


def analytic_quadrature_errors(orders: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """Максимальная абсолютная ошибка на гладких интегралах с известным ответом.

    Считается в ``float64`` на CPU. Это проверка квадратуры, а не модели.
    """
    if not orders:
        raise ValueError("at least one quadrature order is required")
    report: dict[str, dict[str, float]] = {}
    for order in orders:
        nodes, weights = gauss_legendre(order, dtype=torch.float64, device=torch.device("cpu"))
        errors = [
            _one_dimensional_error(nodes, weights, lambda x: x**3, 0.0, 1.0, 0.25),
            _one_dimensional_error(nodes, weights, lambda x: torch.sin(math.pi * x), 0.0, 1.0, 2.0 / math.pi),
            _one_dimensional_error(nodes, weights, lambda t: torch.exp(-t), 0.0, 0.1, 1.0 - math.exp(-0.1)),
            _space_time_error(nodes, weights),
        ]
        report[str(order)] = {
            "max_abs_error": float(max(errors)),
            "x3": errors[0],
            "sine": errors[1],
            "exponential": errors[2],
            "space_time": errors[3],
        }
    return report


def _one_dimensional_error(nodes: Tensor, weights: Tensor, function, left: float, right: float, exact: float) -> float:
    ends_left = torch.tensor([[left]], dtype=torch.float64)
    ends_right = torch.tensor([[right]], dtype=torch.float64)
    estimate = integrate_callable(function, ends_left, ends_right, nodes, weights)
    return abs(float(estimate) - exact)


def _space_time_error(nodes: Tensor, weights: Tensor) -> float:
    """``∫_0^{0.5} ∫_0^{0.1} sin(π x) exp(-t) dt dx = (1/π) (1 - exp(-0.1))``."""
    x_left = torch.tensor([[0.0]], dtype=torch.float64)
    x_right = torch.tensor([[0.5]], dtype=torch.float64)
    t_left = torch.tensor([[0.0]], dtype=torch.float64)
    t_right = torch.tensor([[0.1]], dtype=torch.float64)
    spatial = integrate_callable(lambda x: torch.sin(math.pi * x), x_left, x_right, nodes, weights)
    temporal = integrate_callable(lambda t: torch.exp(-t), t_left, t_right, nodes, weights)
    exact = (1.0 / math.pi) * (1.0 - math.exp(-0.1))
    return abs(float(spatial * temporal) - exact)


def _require_ends(left: Tensor, right: Tensor) -> None:
    if left.ndim != 2 or left.shape[1] != 1 or right.shape != left.shape:
        raise ValueError(f"left and right must have shape (N, 1), got {tuple(left.shape)} and {tuple(right.shape)}")
    if torch.any(right <= left):
        raise ValueError("every right endpoint must be greater than the left endpoint")
