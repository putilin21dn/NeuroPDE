"""Метрики начального слоя на той же конечной разности, что и эксперимент 4.

Глобальная относительная L2 по-прежнему считается на прореженной сетке
эксперимента 4. Здесь отдельно режется время: грубая сетка прячет переход
потока от 0 к порядку 1 за первые тысячные доли.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermal_protection.evaluation.transient_two_layer import TransientEvaluation, _extended_metrics
from thermal_protection.physics.multilayer import TwoLayerTransient

EARLY_TIMES = (
    0.0,
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
)
TIME_RANGES = (
    (0.0, 0.001, False),
    (0.001, 0.005, False),
    (0.005, 0.01, False),
    (0.01, 0.02, False),
    (0.02, 0.1, True),
)
_EDGE_TOLERANCE = 1e-10


@dataclass(frozen=True)
class TimeWindow:
    t_start: float
    t_stop: float
    right_closed: bool

    def label(self) -> str:
        bracket = "]" if self.right_closed else ")"
        return f"[{self.t_start:g}, {self.t_stop:g}{bracket}"


def diagnostic_time_indices(
    t: np.ndarray,
    early_times: tuple[float, ...] = EARLY_TIMES,
    early_limit: float = 0.02,
    early_stride: int = 4,
    late_stride: int = 40,
) -> np.ndarray:
    """Сгустить уровни FD около нуля и оставить позднюю сетку эксперимента 4.

    Шаг эталона ``2.5e-5``. ``early_stride=4`` даёт шаг ``1e-4`` на ``[0, 0.02]``.
    """
    if early_stride < 1 or late_stride < 1:
        raise ValueError("strides must be positive")
    selected: set[int] = set()
    for index, moment in enumerate(np.asarray(t, dtype=np.float64)):
        if float(moment) <= early_limit + _EDGE_TOLERANCE:
            if index % early_stride == 0:
                selected.add(index)
        elif index % late_stride == 0:
            selected.add(index)
    selected.add(int(t.size - 1))
    for target in early_times:
        index = int(np.argmin(np.abs(t - target)))
        if abs(float(t[index]) - float(target)) > 1e-8:
            raise ValueError(f"diagnostic time {target} is not on the finite-difference grid")
        selected.add(index)
    return np.asarray(sorted(selected), dtype=np.int64)


def range_mask(t: np.ndarray, start: float, stop: float, right_closed: bool) -> np.ndarray:
    """Полуинтервал ``[start, stop)`` или отрезок ``[start, stop]``."""
    times = np.asarray(t, dtype=np.float64)
    left = times >= start - _EDGE_TOLERANCE
    if right_closed:
        right = times <= stop + _EDGE_TOLERANCE
    else:
        right = times < stop - _EDGE_TOLERANCE
    return left & right


def time_range_table(evaluation: TransientEvaluation, problem: TwoLayerTransient) -> list[dict[str, float | int | str | bool]]:
    rows: list[dict[str, float | int | str | bool]] = []
    for start, stop, right_closed in TIME_RANGES:
        window = TimeWindow(start, stop, right_closed)
        row = window_metrics(evaluation, problem, window)
        rows.append(row)
    return rows


def window_metrics(evaluation: TransientEvaluation, problem: TwoLayerTransient, window: TimeWindow) -> dict[str, float | int | str | bool]:
    mask = range_mask(evaluation.t, window.t_start, window.t_stop, window.right_closed)
    count = int(np.count_nonzero(mask))
    if count == 0:
        raise RuntimeError(f"no evaluation times in {window.label()}")
    field = _extended_metrics(evaluation.pinn[mask], evaluation.reference[mask])
    jump = evaluation.interface_temperature_1[mask] - evaluation.interface_temperature_2[mask]
    gap = evaluation.interface_flux_1[mask] - evaluation.interface_flux_2[mask]
    flux_reference = evaluation.interface_flux_reference[mask]
    flux_error = np.concatenate(
        (
            evaluation.interface_flux_1[mask] - flux_reference,
            evaluation.interface_flux_2[mask] - flux_reference,
        )
    )
    scale = _flux_scale(evaluation)
    residual_1 = evaluation.residual_1[mask]
    residual_2 = evaluation.residual_2[mask]
    return {
        "label": window.label(),
        "t_start": window.t_start,
        "t_stop": window.t_stop,
        "right_closed": window.right_closed,
        "n_times": count,
        "mae": field["mae"],
        "rmse": field["rmse"],
        "max_abs": field["max_abs"],
        "relative_l2": field["relative_l2"],
        "relative_l2_uncentered": field["relative_l2_uncentered"],
        "temperature_jump_max": float(np.max(np.abs(jump))),
        "temperature_jump_rmse": float(np.sqrt(np.mean(jump**2))),
        "flux_mismatch_max": float(np.max(np.abs(gap))),
        "flux_mismatch_rmse": float(np.sqrt(np.mean(gap**2))),
        "flux_mismatch_over_scale": float(np.max(np.abs(gap)) / scale),
        "flux_rmse_vs_fd": float(np.sqrt(np.mean(flux_error**2))),
        "residual_1_rmse": float(np.sqrt(np.mean(residual_1**2))),
        "residual_1_mae": float(np.mean(np.abs(residual_1))),
        "residual_1_max": float(np.max(np.abs(residual_1))),
        "residual_2_rmse": float(np.sqrt(np.mean(residual_2**2))),
        "residual_2_mae": float(np.mean(np.abs(residual_2))),
        "residual_2_max": float(np.max(np.abs(residual_2))),
    }


def traces_at_times(
    evaluation: TransientEvaluation,
    times: tuple[float, ...] = EARLY_TIMES,
    conductivity_1: float = 1.0,
    conductivity_2: float = 5.0,
) -> list[dict[str, float]]:
    """Температура, потоки и производные на стыке в заданные моменты.

    У конечной разности хранится один поток. Односторонние производные
    восстанавливаются делением на постоянные ``k1`` и ``k2``.
    """
    rows: list[dict[str, float]] = []
    for target in times:
        index = int(np.argmin(np.abs(evaluation.t - target)))
        moment = float(evaluation.t[index])
        if abs(moment - float(target)) > 1e-8:
            raise ValueError(f"trace time {target} is not on the evaluation grid")
        q1 = float(evaluation.interface_flux_1[index])
        q2 = float(evaluation.interface_flux_2[index])
        q_fd = float(evaluation.interface_flux_reference[index])
        rows.append(
            {
                "time": moment,
                "temperature_1": float(evaluation.interface_temperature_1[index]),
                "temperature_2": float(evaluation.interface_temperature_2[index]),
                "temperature_fd": float(evaluation.interface_temperature_reference[index]),
                "flux_1": q1,
                "flux_2": q2,
                "flux_fd": q_fd,
                "flux_gap": q1 - q2,
                "slope_1": q1 / conductivity_1,
                "slope_2": q2 / conductivity_2,
                "slope_1_fd": q_fd / conductivity_1,
                "slope_2_fd": q_fd / conductivity_2,
            }
        )
    return rows


def curves_along_time(evaluation: TransientEvaluation) -> dict[str, np.ndarray]:
    error = evaluation.pinn - evaluation.reference
    return {
        "t": np.asarray(evaluation.t, dtype=np.float64),
        "rmse_t": np.sqrt(np.mean(error**2, axis=1)),
        "max_abs_t": np.max(np.abs(error), axis=1),
        "residual_1_rmse_t": np.sqrt(np.mean(evaluation.residual_1**2, axis=1)),
        "residual_2_rmse_t": np.sqrt(np.mean(evaluation.residual_2**2, axis=1)),
        "interface_temperature_1": np.asarray(evaluation.interface_temperature_1, dtype=np.float64),
        "interface_temperature_2": np.asarray(evaluation.interface_temperature_2, dtype=np.float64),
        "interface_temperature_fd": np.asarray(evaluation.interface_temperature_reference, dtype=np.float64),
        "interface_flux_1": np.asarray(evaluation.interface_flux_1, dtype=np.float64),
        "interface_flux_2": np.asarray(evaluation.interface_flux_2, dtype=np.float64),
        "interface_flux_fd": np.asarray(evaluation.interface_flux_reference, dtype=np.float64),
    }


def reference_flux_rise(t: np.ndarray, flux: np.ndarray, early_times: tuple[float, ...] = EARLY_TIMES) -> dict[str, object]:
    """Как быстро консервативная схема уводит стыковый поток от нуля."""
    times = np.asarray(t, dtype=np.float64)
    values = np.asarray(flux, dtype=np.float64)
    if times.shape != values.shape or times.size < 2:
        raise ValueError("flux rise expects matching time series")
    max_abs = float(np.max(np.abs(values)))
    levels: dict[str, float | None] = {}
    for level in (0.1, 0.5, 1.0, 0.5 * max_abs):
        hits = np.flatnonzero(np.abs(values) >= level)
        levels[f"{level:.6g}"] = None if hits.size == 0 else float(times[int(hits[0])])
    dt = float(times[1] - times[0])
    samples = []
    for target in early_times:
        index = int(np.argmin(np.abs(times - target)))
        samples.append({"time": float(times[index]), "flux": float(values[index])})
    return {
        "flux_at_0": float(values[0]),
        "max_abs": max_abs,
        "dt": dt,
        "initial_backward_difference": float((values[1] - values[0]) / dt),
        "first_time_abs_flux_reaches": levels,
        "samples": samples,
    }


def _flux_scale(evaluation: TransientEvaluation) -> float:
    return max(
        float(np.max(np.abs(evaluation.interface_flux_reference))),
        float(np.max(np.abs(evaluation.interface_flux_1))),
        float(np.max(np.abs(evaluation.interface_flux_2))),
        1e-12,
    )
