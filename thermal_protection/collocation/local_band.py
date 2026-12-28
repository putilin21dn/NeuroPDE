"""Дополнительные точки локальной strong-form потери.

Базовая коллокация эксперимента 4.8 не меняется. Здесь только отдельная
выборка внутри одного прямоугольника ``t`` и ``|x − ξ|``. Слои не
смешиваются: первый слой лежит строго левее стыка, второй — строго правее.
Координаты физические, не ``τ``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from thermal_protection.physics.multilayer import TwoLayerTransient

OPEN_INSET = 1e-6


@dataclass(frozen=True)
class LocalBand:
    """Полуинтервал времени и открытая полоса у стыка.

    ``t_start <= t < t_stop`` и ``|x − ξ| < distance``. Точка стыка в выборку
    не входит.
    """

    name: str
    t_start: float
    t_stop: float
    distance: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("local band needs a name")
        for value in (self.t_start, self.t_stop, self.distance):
            if not math.isfinite(value):
                raise ValueError("local band bounds must be finite")
        if self.t_stop <= self.t_start:
            raise ValueError("t_stop must be greater than t_start")
        if self.distance <= 0.0:
            raise ValueError("distance must be positive")

    def as_dict(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "t_start": self.t_start,
            "t_stop": self.t_stop,
            "distance": self.distance,
        }


TARGET_BAND = LocalBand("target", 1e-4, 1e-3, 5e-3)
CONTROL_BAND = LocalBand("control", 1e-2, 2e-2, 5e-3)


@dataclass
class LocalPoints:
    x_1: Tensor
    t_1: Tensor
    x_2: Tensor
    t_2: Tensor
    band: LocalBand
    seed: int

    def counts(self) -> dict[str, int]:
        return {"layer_1": int(self.x_1.shape[0]), "layer_2": int(self.x_2.shape[0])}


def sample_local_band(
    problem: TwoLayerTransient,
    band: LocalBand,
    n_points: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> LocalPoints:
    """Одинаковое число точек в каждом слое.

    Генератор на CPU и один и тот же порядок: ``x`` слоя 1, ``t`` слоя 1,
    ``x`` слоя 2, ``t`` слоя 2. При одном seed единичные числа совпадают,
    а в физические координаты их переводит уже граница области.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    _check_band_inside_layers(problem, band)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    x_1 = _affine(n_points, problem.interface - band.distance, problem.interface, generator, device, dtype)
    t_1 = _affine(n_points, band.t_start, band.t_stop, generator, device, dtype)
    x_2 = _affine(n_points, problem.interface, problem.interface + band.distance, generator, device, dtype)
    t_2 = _affine(n_points, band.t_start, band.t_stop, generator, device, dtype)
    points = LocalPoints(x_1=x_1, t_1=t_1, x_2=x_2, t_2=t_2, band=band, seed=int(seed))
    validate_local_points(points, problem)
    return points


def validate_local_points(points: LocalPoints, problem: TwoLayerTransient) -> None:
    """Маски времени, расстояния и принадлежности слою. Исключение, если точка вышла."""
    band = points.band
    _require_column(points.x_1, "x_1")
    _require_column(points.t_1, "t_1")
    _require_column(points.x_2, "x_2")
    _require_column(points.t_2, "t_2")
    if points.x_1.shape[0] != points.x_2.shape[0]:
        raise RuntimeError("local layers must have the same number of points")
    if points.x_1.shape != points.t_1.shape or points.x_2.shape != points.t_2.shape:
        raise RuntimeError("local x and t shapes must match inside each layer")
    _require_time(points.t_1, band)
    _require_time(points.t_2, band)
    _require_layer(points.x_1, problem.interface, band.distance, left=True)
    _require_layer(points.x_2, problem.interface, band.distance, left=False)
    for tensor in (points.x_1, points.t_1, points.x_2, points.t_2):
        if not tensor.requires_grad:
            raise RuntimeError("local coordinates must require grad so the residual uses autograd")
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError("local coordinates are not finite")


def local_audit(points: LocalPoints, problem: TwoLayerTransient) -> dict[str, float | bool | str]:
    """Сводка масок. Вызывающий код уже прогнал ``validate_local_points``."""
    validate_local_points(points, problem)
    band = points.band
    distance_1 = (points.x_1 - problem.interface).abs()
    distance_2 = (points.x_2 - problem.interface).abs()
    return {
        "band": band.name,
        "count_layer_1": float(points.x_1.shape[0]),
        "count_layer_2": float(points.x_2.shape[0]),
        "counts_equal": points.x_1.shape[0] == points.x_2.shape[0],
        "x1_min": float(points.x_1.detach().min()),
        "x1_max": float(points.x_1.detach().max()),
        "x2_min": float(points.x_2.detach().min()),
        "x2_max": float(points.x_2.detach().max()),
        "t1_min": float(points.t_1.detach().min()),
        "t1_max": float(points.t_1.detach().max()),
        "t2_min": float(points.t_2.detach().min()),
        "t2_max": float(points.t_2.detach().max()),
        "max_distance_layer_1": float(distance_1.detach().max()),
        "max_distance_layer_2": float(distance_2.detach().max()),
        "layer_1_left_of_interface": bool(torch.all(points.x_1 < problem.interface)),
        "layer_2_right_of_interface": bool(torch.all(points.x_2 > problem.interface)),
        "time_half_open": bool(
            torch.all((points.t_1 >= band.t_start) & (points.t_1 < band.t_stop))
            and torch.all((points.t_2 >= band.t_start) & (points.t_2 < band.t_stop))
        ),
        "inside_distance": bool(torch.all(distance_1 < band.distance) and torch.all(distance_2 < band.distance)),
        "requires_grad": bool(points.x_1.requires_grad and points.t_1.requires_grad and points.x_2.requires_grad and points.t_2.requires_grad),
        "physical_time": bool(float(points.t_1.max()) <= problem.t_final and float(points.t_1.min()) >= problem.t_min),
    }


def _check_band_inside_layers(problem: TwoLayerTransient, band: LocalBand) -> None:
    if band.t_start < problem.t_min or band.t_stop > problem.t_final + 1e-12:
        raise ValueError("local time window must lie inside the problem interval")
    half = min(problem.interface - problem.x_left, problem.x_right - problem.interface)
    if band.distance >= half:
        raise ValueError("local distance reaches the outer boundary or the other layer")


def _unit(count: int, generator: torch.Generator) -> Tensor:
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    return OPEN_INSET + (1.0 - 2.0 * OPEN_INSET) * draw


def _affine(
    count: int,
    low: float,
    high: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    unit = _unit(count, generator).to(device=device, dtype=dtype)
    return (low + (high - low) * unit).requires_grad_(True)


def _require_column(tensor: Tensor, name: str) -> None:
    if tensor.ndim != 2 or tensor.shape[1] != 1:
        raise RuntimeError(f"{name} must have shape (N, 1)")


def _require_time(time: Tensor, band: LocalBand) -> None:
    if not bool(torch.all((time >= band.t_start) & (time < band.t_stop))):
        raise RuntimeError(f"time left the half-open window [{band.t_start}, {band.t_stop})")


def _require_layer(x: Tensor, interface: float, distance: float, left: bool) -> None:
    if left:
        inside = torch.all(x < interface) and torch.all(x > interface - distance)
    else:
        inside = torch.all(x > interface) and torch.all(x < interface + distance)
    if not bool(inside):
        raise RuntimeError("local points left their layer or reached the interface")
    if not bool(torch.all((x - interface).abs() < distance)):
        raise RuntimeError("local points left the distance band")
