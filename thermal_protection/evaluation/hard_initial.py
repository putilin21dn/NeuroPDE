"""Диагностика начального слоя для эксперимента 4.3.

Полевые метрики на сетке эксперимента 4 и оконные метрики на плотной
сетке считаются теми же функциями, что в экспериментах 4.1 и 4.2.
Профили потока восстанавливаются из сохранённой температуры конечной
разности формулой грани эксперимента 4. Решатель не вызывается заново
и не изменяется.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation.early_time import TimeWindow, range_mask, time_range_table, window_metrics
from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerFiniteDifferenceResult,
    harmonic_face_conductivity,
)

PROBE_X = (0.25, 0.49, 0.5, 0.5, 0.51, 0.75)
PROBE_SIDES = ("layer_1", "layer_1", "layer_1", "layer_2", "layer_2", "layer_2")
FLUX_PROFILE_TIMES = (0.0, 1.0e-5, 1.0e-4, 5.0e-4, 1.0e-3, 5.0e-3, 1.0e-2)
TEMPERATURE_WINDOWS = (
    (0.0, 0.001, False),
    (0.001, 0.005, False),
    (0.005, 0.01, False),
    (0.01, 0.02, False),
    (0.02, 0.1, True),
)
FLUX_WINDOWS = (
    (0.0, 0.001, True),
    (0.0, 0.01, True),
    (0.01, 0.1, True),
)


def compatibility_numbers(problem: TwoLayerTransient, reference: TwoLayerFiniteDifferenceResult) -> dict[str, float]:
    """Совместимость синуса со стыком и первый шаг эталона.

    Односторонние ``T_t = k_i T_xx`` — локальное следствие уравнения при
    начальной кривизне синуса, а не значение, хранимое конечной разностью.
    Первый шаг эталона — разность неявного Эйлера, не точечная производная.
    """
    xi = float(problem.interface)
    slope = math.pi * math.cos(math.pi * xi)
    curvature = -(math.pi**2) * math.sin(math.pi * xi)
    tt_1 = problem.conductivity_1 / problem.volumetric_heat_capacity_1 * curvature
    tt_2 = problem.conductivity_2 / problem.volumetric_heat_capacity_2 * curvature
    dt = float(reference.dt)
    temperature_step = (float(reference.interface_temperature[1]) - float(reference.interface_temperature[0])) / dt
    flux_step = (float(reference.interface_flux[1]) - float(reference.interface_flux[0])) / dt
    return {
        "interface": xi,
        "initial_slope": slope,
        "initial_curvature": curvature,
        "local_time_derivative_layer_1": tt_1,
        "local_time_derivative_layer_2": tt_2,
        "time_derivative_ratio": tt_2 / tt_1,
        "fd_interface_flux_at_0": float(reference.interface_flux[0]),
        "fd_interface_temperature_at_0": float(reference.interface_temperature[0]),
        "fd_first_step_dt": dt,
        "fd_first_step_interface_temperature_rate": temperature_step,
        "fd_first_step_interface_flux_rate": flux_step,
        "fd_interface_flux_at_first_step": float(reference.interface_flux[1]),
    }


def score_view(headline: TransientEvaluation, dense: TransientEvaluation, problem: TwoLayerTransient) -> dict[str, float]:
    """Числа отбора. Поле — сетка эксперимента 4, окна потока — плотная сетка."""
    field = headline.metrics["field"]
    assert isinstance(field, dict)
    flux_0001 = window_metrics(dense, problem, TimeWindow(0.0, 0.001, True))
    flux_001 = window_metrics(dense, problem, TimeWindow(0.0, 0.01, True))
    flux_late = window_metrics(dense, problem, TimeWindow(0.01, 0.1, True))
    late = window_metrics(dense, problem, TimeWindow(0.02, float(problem.t_final), True))
    q1 = float(dense.interface_flux_1[0])
    q2 = float(dense.interface_flux_2[0])
    q_fd = float(dense.interface_flux_reference[0])
    if abs(float(dense.t[0])) > 1e-8:
        raise RuntimeError("dense evaluation must start at t = 0")
    residual_1 = float(np.sqrt(np.mean(dense.residual_1**2)))
    residual_2 = float(np.sqrt(np.mean(dense.residual_2**2)))
    return {
        "relative_l2": float(field["relative_l2"]),
        "relative_l2_uncentered": float(field["relative_l2_uncentered"]),
        "mae": float(field["mae"]),
        "rmse": float(field["rmse"]),
        "max_abs": float(field["max_abs"]),
        "initial_flux_error": max(abs(q1 - q_fd), abs(q2 - q_fd)),
        "flux_1_at_0": q1,
        "flux_2_at_0": q2,
        "flux_fd_at_0": q_fd,
        "flux_rmse_0_001": float(flux_0001["flux_rmse_vs_fd"]),
        "flux_rmse_0_01": float(flux_001["flux_rmse_vs_fd"]),
        "flux_rmse_0_01_to_0_1": float(flux_late["flux_rmse_vs_fd"]),
        "late_relative_l2": float(late["relative_l2"]),
        "mean_residual_rmse": 0.5 * (residual_1 + residual_2),
        "residual_1_rmse_dense": residual_1,
        "residual_2_rmse_dense": residual_2,
        "residual_1_mae_dense": float(np.mean(np.abs(dense.residual_1))),
        "residual_2_mae_dense": float(np.mean(np.abs(dense.residual_2))),
        "residual_1_max_dense": float(np.max(np.abs(dense.residual_1))),
        "residual_2_max_dense": float(np.max(np.abs(dense.residual_2))),
        "flux_mismatch_max": float(headline.metrics["flux_mismatch_max"]),
        "flux_mismatch_rmse": float(headline.metrics["flux_mismatch_rmse"]),
        "flux_mismatch_over_scale": float(headline.metrics["flux_mismatch_over_scale"]),
        "temperature_jump_max": float(headline.metrics["temperature_jump_max"]),
        "temperature_jump_rmse": float(headline.metrics["temperature_jump_rmse"]),
        "residual_1_rmse": float(headline.metrics["residual_1_rmse"]),
        "residual_2_rmse": float(headline.metrics["residual_2_rmse"]),
        "residual_1_max": float(headline.metrics["residual_1_max"]),
        "residual_2_max": float(headline.metrics["residual_2_max"]),
        "initial_condition_mae": float(headline.metrics["initial_condition_mae"]),
        "initial_condition_max": float(headline.metrics["initial_condition_max"]),
    }


def collect_metrics(headline: TransientEvaluation, dense: TransientEvaluation, problem: TwoLayerTransient) -> dict[str, object]:
    view = score_view(headline, dense, problem)
    ranges = time_range_table(dense, problem)
    _check_temperature_windows(ranges)
    return {
        "field": headline.metrics["field"],
        "score_inputs": view,
        "time_ranges": ranges,
        "flux_windows": [
            window_metrics(dense, problem, TimeWindow(start, stop, closed)) for start, stop, closed in FLUX_WINDOWS
        ],
        "interface_dense": {
            "temperature_jump_max": _max_abs(dense.interface_temperature_1 - dense.interface_temperature_2),
            "temperature_jump_rmse": _rmse(dense.interface_temperature_1 - dense.interface_temperature_2),
            "flux_jump_max": _max_abs(dense.interface_flux_1 - dense.interface_flux_2),
            "flux_jump_rmse": _rmse(dense.interface_flux_1 - dense.interface_flux_2),
        },
        "residuals_dense": {
            "layer_1_rmse": view["residual_1_rmse_dense"],
            "layer_2_rmse": view["residual_2_rmse_dense"],
            "layer_1_mae": view["residual_1_mae_dense"],
            "layer_2_mae": view["residual_2_mae_dense"],
            "layer_1_max": view["residual_1_max_dense"],
            "layer_2_max": view["residual_2_max_dense"],
        },
        "residuals_headline": {
            "layer_1_rmse": view["residual_1_rmse"],
            "layer_2_rmse": view["residual_2_rmse"],
            "layer_1_mae": float(np.mean(np.abs(headline.residual_1))),
            "layer_2_mae": float(np.mean(np.abs(headline.residual_2))),
            "layer_1_max": view["residual_1_max"],
            "layer_2_max": view["residual_2_max"],
        },
    }


def _probe_cell(
    reference: TwoLayerFiniteDifferenceResult,
    problem: TwoLayerTransient,
    x_value: float,
    side: str,
) -> int:
    if abs(x_value - problem.interface) < 1e-12:
        return reference.n_left - 1 if side == "layer_1" else reference.n_left
    return int(np.argmin(np.abs(reference.x - x_value)))


def initial_probe(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    device: torch.device,
) -> list[dict[str, float]]:
    """``T``, ``T_x``, ``T_t`` и поток в нуле в заданных точках.

    ``0.5-`` — сеть первого слоя, ``0.5+`` — сеть второго. Конечная разность
    в этих точках берётся из ближайшего центра ячейки, а на самом стыке —
    из сохранённой интерфейсной температуры.
    """
    rows: list[dict[str, float]] = []
    dt = float(reference.dt)
    for x_value, side in zip(PROBE_X, PROBE_SIDES, strict=True):
        model = model_layer_1 if side == "layer_1" else model_layer_2
        conductivity = problem.conductivity_1 if side == "layer_1" else problem.conductivity_2
        capacity = problem.volumetric_heat_capacity_1 if side == "layer_1" else problem.volumetric_heat_capacity_2
        values = _point_state(model, x_value, 0.0, device)
        analytic_temperature = float(problem.initial_numpy(x_value))
        analytic_slope = math.pi * math.cos(math.pi * x_value)
        analytic_curvature = -(math.pi**2) * math.sin(math.pi * x_value)
        local_tt = conductivity / capacity * analytic_curvature
        cell = _probe_cell(reference, problem, x_value, side)
        fd_temperature = float(reference.temperature[0, cell])
        fd_tt = float(reference.temperature[1, cell] - reference.temperature[0, cell]) / dt
        label = f"{x_value:g}"
        if abs(x_value - problem.interface) < 1e-12:
            label = "0.5-" if side == "layer_1" else "0.5+"
        rows.append(
            {
                "x": float(x_value),
                "label": label,
                "side": side,
                "temperature": values["temperature"],
                "temperature_x": values["temperature_x"],
                "temperature_t": values["temperature_t"],
                "temperature_xx": values["temperature_xx"],
                "flux": conductivity * values["temperature_x"],
                "analytic_temperature": analytic_temperature,
                "analytic_temperature_x": analytic_slope,
                "analytic_temperature_xx": analytic_curvature,
                "local_pde_temperature_t": local_tt,
                "fd_x": float(reference.x[cell]),
                "fd_temperature": fd_temperature,
                "fd_first_step_temperature_t": fd_tt,
            }
        )
    return rows


def flux_profiles(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    device: torch.device,
    times: Iterable[float] = FLUX_PROFILE_TIMES,
) -> dict[str, np.ndarray | list[dict[str, float]]]:
    """Поток на гранях схемы и поток сетей в тех же координатах."""
    faces = _faces(reference, problem)
    stored_gap = _stored_interface_gap(reference, problem, faces)
    snapshots: list[dict[str, float]] = []
    pinn_1 = []
    pinn_2 = []
    fd_rows = []
    used_times = []
    sources = []
    for moment in times:
        temperature, source, fd_time = _temperature_snapshot(reference, float(moment))
        fd_flux = _face_flux(temperature, reference, problem)
        if source == "node" and abs(float(fd_flux[faces["interface_index"]]) - float(reference.interface_flux[int(np.argmin(np.abs(reference.t - fd_time)))])) > 1e-8:
            raise RuntimeError("reconstructed interface flux does not match the stored FD flux")
        left = _network_flux(model_layer_1, faces["x"], float(moment), problem.conductivity_1, device)
        right = _network_flux(model_layer_2, faces["x"], float(moment), problem.conductivity_2, device)
        pinn_1.append(left)
        pinn_2.append(right)
        fd_rows.append(fd_flux)
        used_times.append(float(moment))
        sources.append(source)
        left_mask = faces["layer"] == 1
        right_mask = faces["layer"] == 2
        snapshots.append(
            {
                "time": float(moment),
                "fd_time": float(fd_time),
                "fd_source": source,
                "rmse_layer_1": _rmse(left[left_mask] - fd_flux[left_mask]),
                "rmse_layer_2": _rmse(right[right_mask] - fd_flux[right_mask]),
                "max_abs_layer_1": _max_abs(left[left_mask] - fd_flux[left_mask]),
                "max_abs_layer_2": _max_abs(right[right_mask] - fd_flux[right_mask]),
                "interface_flux_1": float(left[faces["interface_index"]]),
                "interface_flux_2": float(right[faces["interface_index"]]),
                "interface_flux_fd": float(fd_flux[faces["interface_index"]]),
            }
        )
    return {
        "x_face": faces["x"],
        "layer": faces["layer"],
        "time": np.asarray(used_times, dtype=np.float64),
        "fd_source": np.asarray(sources),
        "flux_fd": np.vstack(fd_rows),
        "flux_1": np.vstack(pinn_1),
        "flux_2": np.vstack(pinn_2),
        "snapshots": snapshots,
        "stored_interface_gap": stored_gap,
    }


def interface_series(evaluation: TransientEvaluation) -> dict[str, np.ndarray]:
    return {
        "t": np.asarray(evaluation.t, dtype=np.float64),
        "temperature_1": np.asarray(evaluation.interface_temperature_1, dtype=np.float64),
        "temperature_2": np.asarray(evaluation.interface_temperature_2, dtype=np.float64),
        "temperature_fd": np.asarray(evaluation.interface_temperature_reference, dtype=np.float64),
        "flux_1": np.asarray(evaluation.interface_flux_1, dtype=np.float64),
        "flux_2": np.asarray(evaluation.interface_flux_2, dtype=np.float64),
        "flux_fd": np.asarray(evaluation.interface_flux_reference, dtype=np.float64),
    }


def _point_state(model: nn.Module, x_value: float, t_value: float, device: torch.device) -> dict[str, float]:
    model.eval()
    x = torch.tensor([[x_value]], dtype=torch.float32, device=device, requires_grad=True)
    t = torch.tensor([[t_value]], dtype=torch.float32, device=device, requires_grad=True)
    temperature = model(x, t)
    slope = partial(temperature, x)
    curvature = partial(slope, x)
    rate = partial(temperature, t)
    return {
        "temperature": float(temperature.detach().item()),
        "temperature_x": float(slope.detach().item()),
        "temperature_xx": float(curvature.detach().item()),
        "temperature_t": float(rate.detach().item()),
    }


def _network_flux(model: nn.Module, x_values: np.ndarray, t_value: float, conductivity: float, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.tensor(np.asarray(x_values, dtype=np.float64).reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)
    t = torch.full_like(x, float(t_value))
    temperature = model(x, t)
    slope = partial(temperature, x)
    flux = conductivity * slope
    return flux.detach().cpu().numpy().reshape(-1).astype(np.float64)


def _faces(reference: TwoLayerFiniteDifferenceResult, problem: TwoLayerTransient) -> dict[str, np.ndarray | int]:
    x_face = reference.x[:-1] + 0.5 * reference.dx
    layer = np.where(x_face < problem.interface - 1e-12, 1, np.where(x_face > problem.interface + 1e-12, 2, 0))
    interface_index = int(np.argmin(np.abs(x_face - problem.interface)))
    if abs(float(x_face[interface_index]) - problem.interface) > 1e-8:
        raise RuntimeError("interface is not a stored face of the reference grid")
    layer[interface_index] = 0
    return {"x": x_face.astype(np.float64), "layer": layer.astype(np.int64), "interface_index": interface_index}


def _face_flux(temperature: np.ndarray, reference: TwoLayerFiniteDifferenceResult, problem: TwoLayerTransient) -> np.ndarray:
    conductivity = np.empty(temperature.size, dtype=np.float64)
    conductivity[: reference.n_left] = problem.conductivity_1
    conductivity[reference.n_left :] = problem.conductivity_2
    half = 0.5 * reference.dx
    face = np.asarray(harmonic_face_conductivity(conductivity[:-1], conductivity[1:], half, half), dtype=np.float64)
    return face * (temperature[1:] - temperature[:-1]) / reference.dx


def _temperature_snapshot(reference: TwoLayerFiniteDifferenceResult, moment: float) -> tuple[np.ndarray, str, float]:
    index = int(np.argmin(np.abs(reference.t - moment)))
    if abs(float(reference.t[index]) - moment) <= 1e-8:
        return reference.temperature[index].copy(), "node", float(reference.t[index])
    right = int(np.searchsorted(reference.t, moment))
    left = right - 1
    if left < 0 or right >= reference.t.size:
        raise ValueError(f"time {moment} is outside the finite-difference grid")
    t_left = float(reference.t[left])
    t_right = float(reference.t[right])
    weight = (moment - t_left) / (t_right - t_left)
    temperature = (1.0 - weight) * reference.temperature[left] + weight * reference.temperature[right]
    return temperature, "interpolated", moment


def _stored_interface_gap(
    reference: TwoLayerFiniteDifferenceResult,
    problem: TwoLayerTransient,
    faces: dict[str, np.ndarray | int],
) -> float:
    reconstructed = _face_flux(reference.temperature[0], reference, problem)
    return abs(float(reconstructed[int(faces["interface_index"])]) - float(reference.interface_flux[0]))


def _check_temperature_windows(ranges: list[dict[str, object]]) -> None:
    labels = [str(row["label"]) for row in ranges]
    expected = [TimeWindow(start, stop, closed).label() for start, stop, closed in TEMPERATURE_WINDOWS]
    if labels != expected:
        raise RuntimeError(f"temperature windows changed: {labels}")


def _rmse(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array**2)))


def _max_abs(values: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(values, dtype=np.float64))))


def window_mask_count(t: np.ndarray, start: float, stop: float, right_closed: bool) -> int:
    return int(np.count_nonzero(range_mask(t, start, stop, right_closed)))
