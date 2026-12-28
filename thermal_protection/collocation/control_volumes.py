"""Контрольные объёмы, которые не пересекают пространственный стык.

Обучающий набор заранее стратифицирован: каждый пространственный размер
встречается одинаковое число раз, а увеличение порядка квадратуры не
меняется вместе с числом объёмов. Случайные временные интервалы
разыгрываются один раз от отдельного генератора.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from thermal_protection.physics.multilayer import TwoLayerTransient

DX_VALUES = (0.005, 0.01, 0.02, 0.05)
EARLY_INTERVALS = (
    (0.0, 0.0001),
    (0.0, 0.0005),
    (0.0, 0.001),
    (0.0, 0.005),
    (0.0, 0.01),
)
LATE_INTERVALS = (
    (0.02, 0.03),
    (0.05, 0.06),
    (0.09, 0.1),
)
INTERIOR_INTERVALS = (
    (0.001, 0.002),
    (0.01, 0.02),
    (0.04, 0.05),
)
RANDOM_DURATIONS = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02)
FAR_CLEARANCE = 0.05
VOLUMES_PER_DX = 8
SPATIAL_NEAR = "near"
SPATIAL_FAR = "far"
SPATIAL_MID = "mid"
SPATIAL_OUTER = "outer"
TEMPORAL_INITIAL = "initial"
TEMPORAL_LATE = "late"
TEMPORAL_RANDOM = "random"
TEMPORAL_INTERIOR = "interior"


@dataclass
class ControlVolumes:
    """Пакет отрезков ``[x_a, x_b] × [t_a, t_b]`` одного вычислительного dtype."""

    x_a: Tensor
    x_b: Tensor
    t_a: Tensor
    t_b: Tensor
    layer_index: Tensor
    dx: Tensor
    dt: Tensor
    distance_to_interface: Tensor
    spatial_class: tuple[str, ...]
    temporal_class: tuple[str, ...]

    def __post_init__(self) -> None:
        count = int(self.x_a.shape[0])
        tensors = (
            self.x_a,
            self.x_b,
            self.t_a,
            self.t_b,
            self.dx,
            self.dt,
            self.distance_to_interface,
        )
        for tensor in tensors:
            if tensor.shape != (count, 1):
                raise ValueError(f"control-volume tensors must have shape {(count, 1)}")
        if self.layer_index.shape != (count,):
            raise ValueError("layer_index must have shape (N,)")
        if len(self.spatial_class) != count or len(self.temporal_class) != count:
            raise ValueError("class labels must match the batch size")
        if torch.any(self.x_b <= self.x_a) or torch.any(self.t_b <= self.t_a):
            raise ValueError("control volumes must have positive width")

    def __len__(self) -> int:
        return int(self.x_a.shape[0])

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> ControlVolumes:
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return ControlVolumes(
            x_a=self.x_a.to(**kwargs),
            x_b=self.x_b.to(**kwargs),
            t_a=self.t_a.to(**kwargs),
            t_b=self.t_b.to(**kwargs),
            layer_index=self.layer_index.to(device=device),
            dx=self.dx.to(**kwargs),
            dt=self.dt.to(**kwargs),
            distance_to_interface=self.distance_to_interface.to(**kwargs),
            spatial_class=self.spatial_class,
            temporal_class=self.temporal_class,
        )

    def subset(self, mask: Tensor) -> ControlVolumes:
        if mask.dtype != torch.bool or mask.shape != (len(self),):
            raise ValueError("mask must be a boolean vector of the batch size")
        indices = mask.nonzero(as_tuple=False).view(-1).tolist()
        if not indices:
            raise ValueError("control-volume mask is empty")
        picker = mask.to(device=self.x_a.device)
        return ControlVolumes(
            x_a=self.x_a[picker],
            x_b=self.x_b[picker],
            t_a=self.t_a[picker],
            t_b=self.t_b[picker],
            layer_index=self.layer_index[picker],
            dx=self.dx[picker],
            dt=self.dt[picker],
            distance_to_interface=self.distance_to_interface[picker],
            spatial_class=tuple(self.spatial_class[index] for index in indices),
            temporal_class=tuple(self.temporal_class[index] for index in indices),
        )

    def layer(self, layer_index: int) -> ControlVolumes:
        return self.subset(self.layer_index == layer_index)


def sample_training_volumes(
    problem: TwoLayerTransient,
    *,
    per_dx: int = VOLUMES_PER_DX,
    seed: int = 0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> ControlVolumes:
    """Одинаковое число объёмов на каждый ``Δx``, слой и пространственный класс.

    Временной класс чередуется: начальный слой, поздний интервал, случайный
    интервал внутри ``[t_min, t_final]``. Объём около стыка заканчивается
    на стыке и не заходит в другой слой.
    """
    if per_dx < 1:
        raise ValueError("per_dx must be positive")
    _validate_widths(problem)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    rows: list[tuple[float, float, float, float, int, str, str]] = []
    for layer_index, low, high in _layer_bounds(problem):
        for dx in DX_VALUES:
            for spatial_class in (SPATIAL_NEAR, SPATIAL_FAR):
                for copy_index in range(per_dx):
                    x_a, x_b = _spatial_ends(low, high, problem.interface, dx, spatial_class, copy_index, per_dx)
                    t_a, t_b, temporal_class = _training_time(problem, copy_index, generator)
                    rows.append((x_a, x_b, t_a, t_b, layer_index, spatial_class, temporal_class))
    volumes = _pack(rows, problem.interface, dtype=torch.float64)
    _reject_crossings(volumes, problem)
    target_device = device if device is not None else torch.device("cpu")
    return volumes.to(target_device, dtype)


def sample_evaluation_volumes(
    problem: TwoLayerTransient,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> ControlVolumes:
    """Полная решётка размеров для диагностики. Она не входит в обучение.

    Три положения: вплотную к стыку, середина слоя, внешняя граница.
    Временные интервалы — начальные, поздние и внутренние, не только от нуля.
    """
    _validate_widths(problem)
    intervals = (
        tuple((pair, TEMPORAL_INITIAL) for pair in EARLY_INTERVALS)
        + tuple((pair, TEMPORAL_LATE) for pair in LATE_INTERVALS)
        + tuple((pair, TEMPORAL_INTERIOR) for pair in INTERIOR_INTERVALS)
    )
    rows: list[tuple[float, float, float, float, int, str, str]] = []
    for layer_index, low, high in _layer_bounds(problem):
        for dx in DX_VALUES:
            for spatial_class in (SPATIAL_NEAR, SPATIAL_MID, SPATIAL_OUTER):
                x_a, x_b = _spatial_ends(low, high, problem.interface, dx, spatial_class, 0, 1)
                for (t_a, t_b), temporal_class in intervals:
                    rows.append((x_a, x_b, t_a, t_b, layer_index, spatial_class, temporal_class))
    volumes = _pack(rows, problem.interface, dtype=torch.float64)
    _reject_crossings(volumes, problem)
    target_device = device if device is not None else torch.device("cpu")
    return volumes.to(target_device, dtype)


def volumes_cross_interface(volumes: ControlVolumes, interface: float, tolerance: float = 1e-8) -> bool:
    """Истина, если хотя бы один отрезок содержит точки по обе стороны стыка."""
    left = volumes.x_a.detach().cpu().reshape(-1)
    right = volumes.x_b.detach().cpu().reshape(-1)
    crosses = (left < interface - tolerance) & (right > interface + tolerance)
    return bool(torch.any(crosses))


def _layer_bounds(problem: TwoLayerTransient) -> tuple[tuple[int, float, float], tuple[int, float, float]]:
    return (
        (0, float(problem.x_left), float(problem.interface)),
        (1, float(problem.interface), float(problem.x_right)),
    )


def _validate_widths(problem: TwoLayerTransient) -> None:
    duration = float(problem.t_final - problem.t_min)
    for t_a, t_b in EARLY_INTERVALS + LATE_INTERVALS + INTERIOR_INTERVALS:
        if t_b <= t_a:
            raise ValueError("time intervals must be positive")
        if t_a < problem.t_min - 1e-12 or t_b > problem.t_final + 1e-12:
            raise ValueError("a preset time interval leaves the problem domain")
    for dx in DX_VALUES:
        if dx <= 0.0 or dx >= min(problem.length_1, problem.length_2):
            raise ValueError("spatial width must fit inside either layer")
    for duration_value in RANDOM_DURATIONS:
        if duration_value <= 0.0 or duration_value >= duration:
            raise ValueError("random duration must fit inside the time domain")


def _spatial_ends(
    low: float,
    high: float,
    interface: float,
    dx: float,
    spatial_class: str,
    copy_index: int,
    per_dx: int,
) -> tuple[float, float]:
    if spatial_class == SPATIAL_NEAR:
        if high == interface:
            return high - dx, high
        return low, low + dx
    if spatial_class == SPATIAL_OUTER:
        if high == interface:
            return low, low + dx
        return high - dx, high
    if spatial_class == SPATIAL_MID:
        center = 0.5 * (low + high)
        return center - 0.5 * dx, center + 0.5 * dx
    if spatial_class != SPATIAL_FAR:
        raise ValueError(f"unknown spatial class {spatial_class}")
    far_edge = high - FAR_CLEARANCE if high == interface else low + FAR_CLEARANCE
    if high == interface:
        slot_low = low
        slot_high = far_edge - dx
    else:
        slot_low = far_edge
        slot_high = high - dx
    if slot_high < slot_low - 1e-12:
        raise ValueError("far region cannot host this control volume")
    if per_dx == 1 or slot_high <= slot_low:
        x_a = slot_low
    else:
        fraction = copy_index / (per_dx - 1)
        x_a = slot_low + (slot_high - slot_low) * fraction
    return x_a, x_a + dx


def _training_time(
    problem: TwoLayerTransient,
    copy_index: int,
    generator: torch.Generator,
) -> tuple[float, float, str]:
    kind = copy_index % 3
    if kind == 0:
        t_a, t_b = EARLY_INTERVALS[copy_index % len(EARLY_INTERVALS)]
        return t_a, t_b, TEMPORAL_INITIAL
    if kind == 1:
        t_a, t_b = LATE_INTERVALS[copy_index % len(LATE_INTERVALS)]
        return t_a, t_b, TEMPORAL_LATE
    duration = RANDOM_DURATIONS[int(torch.randint(0, len(RANDOM_DURATIONS), (1,), generator=generator).item())]
    span = float(problem.t_final - problem.t_min) - duration
    fraction = float(torch.rand(1, generator=generator).item())
    t_a = float(problem.t_min) + span * fraction
    return t_a, t_a + duration, TEMPORAL_RANDOM


def _pack(
    rows: list[tuple[float, float, float, float, int, str, str]],
    interface: float,
    *,
    dtype: torch.dtype,
) -> ControlVolumes:
    x_a = torch.tensor([[row[0]] for row in rows], dtype=dtype)
    x_b = torch.tensor([[row[1]] for row in rows], dtype=dtype)
    t_a = torch.tensor([[row[2]] for row in rows], dtype=dtype)
    t_b = torch.tensor([[row[3]] for row in rows], dtype=dtype)
    layer_index = torch.tensor([row[4] for row in rows], dtype=torch.long)
    distance = torch.empty((len(rows), 1), dtype=dtype)
    for index, row in enumerate(rows):
        left, right = row[0], row[1]
        if left <= interface <= right:
            value = 0.0
        else:
            value = min(abs(left - interface), abs(right - interface))
        distance[index, 0] = value
    return ControlVolumes(
        x_a=x_a,
        x_b=x_b,
        t_a=t_a,
        t_b=t_b,
        layer_index=layer_index,
        dx=x_b - x_a,
        dt=t_b - t_a,
        distance_to_interface=distance,
        spatial_class=tuple(row[5] for row in rows),
        temporal_class=tuple(row[6] for row in rows),
    )


def _reject_crossings(volumes: ControlVolumes, problem: TwoLayerTransient) -> None:
    if volumes_cross_interface(volumes, problem.interface):
        raise RuntimeError("a control volume crosses the interface")
    layer_1 = volumes.layer_index == 0
    layer_2 = volumes.layer_index == 1
    left = volumes.x_a.view(-1)
    right = volumes.x_b.view(-1)
    if torch.any(left[layer_1] < problem.x_left - 1e-8) or torch.any(right[layer_1] > problem.interface + 1e-8):
        raise RuntimeError("a layer-1 volume leaves its layer")
    if torch.any(left[layer_2] < problem.interface - 1e-8) or torch.any(right[layer_2] > problem.x_right + 1e-8):
        raise RuntimeError("a layer-2 volume leaves its layer")
