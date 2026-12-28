"""Выборка двух временных сегментов.

Ранние точки лежат в ``[t_min, t_cut)``, поздние в ``(t_cut, t_final]``.
Точка ``t = t_cut`` не входит ни в одну из этих сеток: для неё есть отдельный
набор пространственных точек сопряжения. Начальный синус ставится только при
``t = t_min``.

Бюджет внутренних точек, торцов и стыка делится между сегментами. Доля раннего
сегмента зафиксирована и не равна его доле длины: отрезок ``[0, t_cut]`` короче
позднего в 9–39 раз, но на нём происходит весь рост потока. Пропорция по длине
оставила бы ранней сети слишком мало точек, а равное число сделало бы длинный
сегмент чрезмерно редким. Доля 0.40 даёт раннему сегменту плотность выше, чем у
равномерной выборки эксперимента 4, и оставляет большинству точек поздний интервал.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from thermal_protection.physics.multilayer import TwoLayerTransient

EARLY_POINT_FRACTION = 0.40


@dataclass
class SegmentCollocation:
    """Точки одного временного сегмента и обоих пространственных слоёв."""

    x_interior_1: Tensor
    t_interior_1: Tensor
    x_interior_2: Tensor
    t_interior_2: Tensor
    x_left: Tensor
    t_left: Tensor
    x_right: Tensor
    t_right: Tensor
    x_interface: Tensor
    t_interface: Tensor
    x_initial_1: Tensor | None = None
    t_initial_1: Tensor | None = None
    x_initial_2: Tensor | None = None
    t_initial_2: Tensor | None = None

    @property
    def has_initial(self) -> bool:
        return self.x_initial_1 is not None


@dataclass
class DecompositionCollocation:
    early: SegmentCollocation
    late: SegmentCollocation
    x_time_1: Tensor
    x_time_2: Tensor
    t_time: Tensor
    t_cut: float
    counts: dict[str, int]


def allocate_count(total: int, early_fraction: float = EARLY_POINT_FRACTION) -> tuple[int, int]:
    """Разделить бюджет. Оба слагаемых не меньше 2 и в сумме равны ``total``."""
    if total < 4:
        raise ValueError("total must be at least 4")
    if not 0.0 < float(early_fraction) < 1.0:
        raise ValueError("early_fraction must lie in (0, 1)")
    early = int(round(total * float(early_fraction)))
    early = min(max(early, 2), total - 2)
    return early, total - early


def sample_decomposition(
    problem: TwoLayerTransient,
    t_cut: float,
    n_interior: int,
    n_boundary: int,
    n_initial: int,
    n_interface: int,
    n_time: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    early_fraction: float = EARLY_POINT_FRACTION,
) -> DecompositionCollocation:
    """Собрать ранний и поздний сегменты одним seed.

    ``n_interior``, ``n_boundary`` и ``n_interface`` — бюджеты на оба сегмента
    вместе, по одному пространственному слою или одному торцу. Они делятся
    ``early_fraction``. ``n_initial`` целиком остаётся при ``t = 0``: делить
    синус между сегментами нельзя. ``n_time`` — отдельная линия ``x`` при
    ``t = t_cut`` на каждом слое.
    """
    if not problem.t_min < float(t_cut) < problem.t_final:
        raise ValueError("t_cut must lie strictly inside the time interval")
    if min(n_initial, n_time) < 2:
        raise ValueError("initial and time-coupling counts must be at least 2")
    t_cut = float(t_cut)
    n_early_interior, n_late_interior = allocate_count(n_interior, early_fraction)
    n_early_boundary, n_late_boundary = allocate_count(n_boundary, early_fraction)
    n_early_interface, n_late_interface = allocate_count(n_interface, early_fraction)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    early = _segment(
        problem,
        problem.t_min,
        t_cut,
        n_early_interior,
        n_early_boundary,
        n_early_interface,
        n_initial,
        generator,
        device,
        dtype,
        side="early",
        with_initial=True,
    )
    late = _segment(
        problem,
        t_cut,
        problem.t_final,
        n_late_interior,
        n_late_boundary,
        n_late_interface,
        n_initial,
        generator,
        device,
        dtype,
        side="late",
        with_initial=False,
    )
    x_time_1 = torch.linspace(problem.x_left, problem.interface, n_time, device=device, dtype=dtype).view(-1, 1)
    x_time_2 = torch.linspace(problem.interface, problem.x_right, n_time, device=device, dtype=dtype).view(-1, 1)
    t_time = torch.full((n_time, 1), t_cut, device=device, dtype=dtype, requires_grad=True)
    return DecompositionCollocation(
        early=early,
        late=late,
        x_time_1=x_time_1,
        x_time_2=x_time_2,
        t_time=t_time,
        t_cut=t_cut,
        counts={
            "early_interior": n_early_interior,
            "late_interior": n_late_interior,
            "early_boundary": n_early_boundary,
            "late_boundary": n_late_boundary,
            "early_interface": n_early_interface,
            "late_interface": n_late_interface,
            "initial": n_initial,
            "time": n_time,
            "interior_total": n_interior,
            "boundary_total": n_boundary,
            "interface_total": n_interface,
        },
    )


def _segment(
    problem: TwoLayerTransient,
    t_start: float,
    t_stop: float,
    n_interior: int,
    n_boundary: int,
    n_interface: int,
    n_initial: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    side: str,
    with_initial: bool,
) -> SegmentCollocation:
    x_interior_1 = _uniform(n_interior, problem.x_left, problem.interface, generator, device, dtype).requires_grad_(True)
    t_interior_1 = _half_open_time(n_interior, t_start, t_stop, generator, device, dtype, side=side).requires_grad_(True)
    x_interior_2 = _uniform(n_interior, problem.interface, problem.x_right, generator, device, dtype).requires_grad_(True)
    t_interior_2 = _half_open_time(n_interior, t_start, t_stop, generator, device, dtype, side=side).requires_grad_(True)
    t_left = _edge_grid(t_start, t_stop, n_boundary, device, dtype, side=side)
    t_right = _edge_grid(t_start, t_stop, n_boundary, device, dtype, side=side)
    t_interface = _edge_grid(t_start, t_stop, n_interface, device, dtype, side=side)
    x_left = torch.full((n_boundary, 1), problem.x_left, device=device, dtype=dtype)
    x_right = torch.full((n_boundary, 1), problem.x_right, device=device, dtype=dtype)
    x_interface = torch.full((n_interface, 1), problem.interface, device=device, dtype=dtype, requires_grad=True)
    initial_1 = initial_t_1 = initial_2 = initial_t_2 = None
    if with_initial:
        initial_1 = torch.linspace(problem.x_left, problem.interface, n_initial, device=device, dtype=dtype).view(-1, 1)
        initial_2 = torch.linspace(problem.interface, problem.x_right, n_initial, device=device, dtype=dtype).view(-1, 1)
        initial_t_1 = torch.full((n_initial, 1), problem.t_min, device=device, dtype=dtype)
        initial_t_2 = torch.full((n_initial, 1), problem.t_min, device=device, dtype=dtype)
    return SegmentCollocation(
        x_interior_1=x_interior_1,
        t_interior_1=t_interior_1,
        x_interior_2=x_interior_2,
        t_interior_2=t_interior_2,
        x_left=x_left,
        t_left=t_left,
        x_right=x_right,
        t_right=t_right,
        x_interface=x_interface,
        t_interface=t_interface,
        x_initial_1=initial_1,
        t_initial_1=initial_t_1,
        x_initial_2=initial_2,
        t_initial_2=initial_t_2,
    )


def _edge_grid(
    t_start: float,
    t_stop: float,
    count: int,
    device: torch.device,
    dtype: torch.dtype,
    side: str,
) -> Tensor:
    """Сетка без общей точки ``t_cut``.

    Ранний сегмент включает левый конец и не включает правый. Поздний включает
    правый конец и не включает левый.
    """
    if side == "early":
        grid = torch.linspace(t_start, t_stop, count + 1, device=device, dtype=dtype)[:-1]
    elif side == "late":
        grid = torch.linspace(t_start, t_stop, count + 1, device=device, dtype=dtype)[1:]
    else:
        raise ValueError("side must be 'early' or 'late'")
    return grid.view(-1, 1)


def _half_open_time(
    count: int,
    t_start: float,
    t_stop: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    side: str,
) -> Tensor:
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    span = float(t_stop) - float(t_start)
    start = torch.tensor(float(t_start), dtype=torch.float32)
    stop = torch.tensor(float(t_stop), dtype=torch.float32)
    if side == "early":
        ceiling = torch.nextafter(stop, start)
        values = torch.minimum(start + span * draw, ceiling)
    elif side == "late":
        floor = torch.nextafter(start, stop)
        values = torch.maximum(stop - span * draw, floor)
    else:
        raise ValueError("side must be 'early' or 'late'")
    return values.to(device=device, dtype=dtype)


def _uniform(
    count: int,
    low: float,
    high: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    values = float(low) + (float(high) - float(low)) * draw
    return values.to(device=device, dtype=dtype)
