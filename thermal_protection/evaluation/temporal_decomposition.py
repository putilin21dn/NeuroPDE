"""Метрики PINN с двумя временными сегментами против той же конечной разности.

Поле на сетке сравнения собирается так: при ``t < t_cut`` отвечает ранняя сеть
своего слоя, при ``t >= t_cut`` — поздняя. Скачок на разрезе считается отдельно,
по обеим сетям в один и тот же момент. Значения конечной разности в обучение
не входят.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation import predict_field
from thermal_protection.evaluation.early_time import TimeWindow, time_range_table, traces_at_times, window_metrics
from thermal_protection.evaluation.transient_two_layer import (
    TransientEvaluation,
    _interface_traces,
    _metrics,
    _residual_field,
)
from thermal_protection.losses.temporal_decomposition import temperature_and_flux
from thermal_protection.models.temporal import TemporalDecomposition
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import TwoLayerFiniteDifferenceResult

_CUT_TOLERANCE = 1e-12


@dataclass
class TimeCutDiagnostics:
    """Согласование раннего и позднего решений в момент ``t_cut``."""

    x: np.ndarray
    temperature_early: np.ndarray
    temperature_late: np.ndarray
    temperature_fd: np.ndarray
    derivative_early: np.ndarray
    derivative_late: np.ndarray
    derivative_fd: np.ndarray
    temperature_jump_max: float
    temperature_jump_rmse: float
    derivative_jump_max: float
    derivative_jump_rmse: float
    derivative_relative: float
    derivative_rmse_early_vs_fd: float
    derivative_rmse_late_vs_fd: float
    flux_early_1: float
    flux_late_1: float
    flux_early_2: float
    flux_late_2: float
    flux_fd: float
    flux_jump_1: float
    flux_jump_2: float
    flux_jump_over_scale: float
    layer_1: dict[str, float]
    layer_2: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "temperature_jump_max": self.temperature_jump_max,
            "temperature_jump_rmse": self.temperature_jump_rmse,
            "derivative_jump_max": self.derivative_jump_max,
            "derivative_jump_rmse": self.derivative_jump_rmse,
            "derivative_relative": self.derivative_relative,
            "derivative_rmse_early_vs_fd": self.derivative_rmse_early_vs_fd,
            "derivative_rmse_late_vs_fd": self.derivative_rmse_late_vs_fd,
            "flux_early_1": self.flux_early_1,
            "flux_late_1": self.flux_late_1,
            "flux_early_2": self.flux_early_2,
            "flux_late_2": self.flux_late_2,
            "flux_fd": self.flux_fd,
            "flux_jump_1": self.flux_jump_1,
            "flux_jump_2": self.flux_jump_2,
            "flux_jump_over_scale": self.flux_jump_over_scale,
            "layer_1": self.layer_1,
            "layer_2": self.layer_2,
        }


def evaluate_decomposition(
    model: TemporalDecomposition,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    time_indices: np.ndarray,
    snapshot_times: np.ndarray,
    device: torch.device,
    flux_scale: float | None = None,
) -> tuple[TransientEvaluation, TimeCutDiagnostics]:
    """Снять поле маршрутизацией по времени и отдельно скачок на ``t_cut``."""
    evaluation = _evaluate_routed(
        model.early_layer_1,
        model.early_layer_2,
        model.late_layer_1,
        model.late_layer_2,
        model.t_cut,
        problem,
        reference,
        time_indices,
        snapshot_times,
        device,
    )
    scale = float(evaluation.metrics["flux_scale"]) if flux_scale is None else float(flux_scale)
    diagnostics = time_cut_diagnostics(
        model.early_layer_1,
        model.early_layer_2,
        model.late_layer_1,
        model.late_layer_2,
        model.t_cut,
        problem,
        reference,
        device,
        scale,
    )
    return evaluation, diagnostics


def time_cut_diagnostics(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    t_cut: float,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    device: torch.device,
    flux_scale: float,
) -> TimeCutDiagnostics:
    index = _cut_index(reference.t, t_cut)
    temperature_fd = reference.temperature[index]
    derivative_fd = _fd_time_derivative(reference, index)
    temperature_early, derivative_early = _state_on_grid(
        early_layer_1, early_layer_2, problem, reference.x, t_cut, device
    )
    temperature_late, derivative_late = _state_on_grid(
        late_layer_1, late_layer_2, problem, reference.x, t_cut, device
    )
    flux_early_1, flux_early_2 = _interface_flux(early_layer_1, early_layer_2, problem, t_cut, device)
    flux_late_1, flux_late_2 = _interface_flux(late_layer_1, late_layer_2, problem, t_cut, device)
    flux_fd = float(reference.interface_flux[index])
    left = reference.x < problem.interface
    layer_1 = _layer_jump(temperature_early[left], temperature_late[left], derivative_early[left], derivative_late[left], derivative_fd[left])
    layer_2 = _layer_jump(
        temperature_early[~left], temperature_late[~left], derivative_early[~left], derivative_late[~left], derivative_fd[~left]
    )
    temperature_jump = temperature_early - temperature_late
    derivative_jump = derivative_early - derivative_late
    derivative_scale = float(np.sqrt(np.mean(derivative_early**2)))
    derivative_rmse = float(np.sqrt(np.mean(derivative_jump**2)))
    scale = max(float(flux_scale), 1e-12)
    return TimeCutDiagnostics(
        x=np.asarray(reference.x, dtype=np.float64),
        temperature_early=temperature_early,
        temperature_late=temperature_late,
        temperature_fd=np.asarray(temperature_fd, dtype=np.float64),
        derivative_early=derivative_early,
        derivative_late=derivative_late,
        derivative_fd=derivative_fd,
        temperature_jump_max=float(np.max(np.abs(temperature_jump))),
        temperature_jump_rmse=float(np.sqrt(np.mean(temperature_jump**2))),
        derivative_jump_max=float(np.max(np.abs(derivative_jump))),
        derivative_jump_rmse=derivative_rmse,
        derivative_relative=derivative_rmse / max(derivative_scale, 1e-12),
        derivative_rmse_early_vs_fd=float(np.sqrt(np.mean((derivative_early - derivative_fd) ** 2))),
        derivative_rmse_late_vs_fd=float(np.sqrt(np.mean((derivative_late - derivative_fd) ** 2))),
        flux_early_1=flux_early_1,
        flux_late_1=flux_late_1,
        flux_early_2=flux_early_2,
        flux_late_2=flux_late_2,
        flux_fd=flux_fd,
        flux_jump_1=float(flux_early_1 - flux_late_1),
        flux_jump_2=float(flux_early_2 - flux_late_2),
        flux_jump_over_scale=float(max(abs(flux_early_1 - flux_late_1), abs(flux_early_2 - flux_late_2)) / scale),
        layer_1=layer_1,
        layer_2=layer_2,
    )


def single_network_time_cut(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    t_cut: float,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    device: torch.device,
    flux_scale: float,
) -> TimeCutDiagnostics:
    """У одной сети на весь интервал скачка сегментов нет.

    Профиль и производная записываются в оба массива одинаковыми, а скачки
    ставятся нулём, а не разностью двух прогонов.
    """
    diagnostics = time_cut_diagnostics(
        model_layer_1,
        model_layer_2,
        model_layer_1,
        model_layer_2,
        t_cut,
        problem,
        reference,
        device,
        flux_scale,
    )
    diagnostics.temperature_jump_max = 0.0
    diagnostics.temperature_jump_rmse = 0.0
    diagnostics.derivative_jump_max = 0.0
    diagnostics.derivative_jump_rmse = 0.0
    diagnostics.derivative_relative = 0.0
    diagnostics.flux_jump_1 = 0.0
    diagnostics.flux_jump_2 = 0.0
    diagnostics.flux_jump_over_scale = 0.0
    diagnostics.temperature_late = diagnostics.temperature_early.copy()
    diagnostics.derivative_late = diagnostics.derivative_early.copy()
    diagnostics.flux_late_1 = diagnostics.flux_early_1
    diagnostics.flux_late_2 = diagnostics.flux_early_2
    for layer in (diagnostics.layer_1, diagnostics.layer_2):
        layer["temperature_jump_max"] = 0.0
        layer["temperature_jump_rmse"] = 0.0
        layer["derivative_jump_max"] = 0.0
        layer["derivative_jump_rmse"] = 0.0
        layer["derivative_relative"] = 0.0
    return diagnostics


def collect_run_metrics(
    headline: TransientEvaluation,
    dense: TransientEvaluation,
    problem: TwoLayerTransient,
    time_cut: TimeCutDiagnostics,
    t_cut: float,
) -> dict[str, object]:
    """Собрать поле, окна, невязки и оба интерфейса в один словарь."""
    if abs(float(dense.t[0])) > 1e-8:
        raise RuntimeError("diagnostic grid must include t = 0")
    ranges = time_range_table(dense, problem)
    early_window = window_metrics(dense, problem, TimeWindow(0.0, 0.01, True))
    late_window = window_metrics(headline, problem, TimeWindow(0.02, float(headline.t[-1]), True))
    segment_early = window_metrics(dense, problem, TimeWindow(0.0, t_cut, False))
    segment_late = window_metrics(dense, problem, TimeWindow(t_cut, float(problem.t_final), True))
    metrics = dict(headline.metrics)
    metrics["residual_1_mae"] = float(np.mean(np.abs(headline.residual_1)))
    metrics["residual_2_mae"] = float(np.mean(np.abs(headline.residual_2)))
    metrics["time_ranges"] = ranges
    metrics["early_window"] = early_window
    metrics["late_window"] = late_window
    metrics["segment_early"] = segment_early
    metrics["segment_late"] = segment_late
    metrics["time_cut"] = time_cut.as_dict()
    metrics["traces"] = traces_at_times(dense, conductivity_1=problem.conductivity_1, conductivity_2=problem.conductivity_2)
    metrics["score_inputs"] = score_inputs(headline, dense, problem, time_cut)
    return metrics


def score_inputs(
    headline: TransientEvaluation,
    dense: TransientEvaluation,
    problem: TwoLayerTransient,
    time_cut: TimeCutDiagnostics,
) -> dict[str, float]:
    """Числа для отбора. Окна совпадают с экспериментом 4.1, чтобы опорные значения читались так же."""
    early = window_metrics(dense, problem, TimeWindow(0.0, 0.01, True))
    late = window_metrics(headline, problem, TimeWindow(0.02, float(headline.t[-1]), True))
    field = headline.metrics["field"]
    assert isinstance(field, dict)
    q1 = float(dense.interface_flux_1[0])
    q2 = float(dense.interface_flux_2[0])
    q_fd = float(dense.interface_flux_reference[0])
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
        "flux_mismatch_max": float(headline.metrics["flux_mismatch_max"]),
        "flux_mismatch_rmse": float(headline.metrics["flux_mismatch_rmse"]),
        "flux_mismatch_over_scale": float(headline.metrics["flux_mismatch_over_scale"]),
        "temperature_jump_max": float(headline.metrics["temperature_jump_max"]),
        "temperature_jump_rmse": float(headline.metrics["temperature_jump_rmse"]),
        "residual_1_rmse": float(headline.metrics["residual_1_rmse"]),
        "residual_2_rmse": float(headline.metrics["residual_2_rmse"]),
        "residual_1_mae": float(np.mean(np.abs(headline.residual_1))),
        "residual_2_mae": float(np.mean(np.abs(headline.residual_2))),
        "residual_1_max": float(headline.metrics["residual_1_max"]),
        "residual_2_max": float(headline.metrics["residual_2_max"]),
        "mean_residual_rmse": 0.5
        * (float(headline.metrics["residual_1_rmse"]) + float(headline.metrics["residual_2_rmse"])),
        "early_flux_rmse": float(early["flux_rmse_vs_fd"]),
        "early_relative_l2": float(early["relative_l2"]),
        "late_relative_l2": float(late["relative_l2"]),
        "time_temperature_jump_max": float(time_cut.temperature_jump_max),
        "time_temperature_jump_rmse": float(time_cut.temperature_jump_rmse),
        "time_derivative_jump_max": float(time_cut.derivative_jump_max),
        "time_derivative_jump_rmse": float(time_cut.derivative_jump_rmse),
        "time_derivative_relative": float(time_cut.derivative_relative),
        "time_flux_jump_1": float(time_cut.flux_jump_1),
        "time_flux_jump_2": float(time_cut.flux_jump_2),
        "time_flux_jump_over_scale": float(time_cut.flux_jump_over_scale),
    }


def _evaluate_routed(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    t_cut: float,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    time_indices: np.ndarray,
    snapshot_times: np.ndarray,
    device: torch.device,
) -> TransientEvaluation:
    if time_indices.size < 2:
        raise ValueError("at least two time levels are required")
    x = reference.x
    t = reference.t[time_indices]
    fd_field = reference.temperature[time_indices]
    left = x < problem.interface
    if not np.any(left) or not np.any(~left):
        raise ValueError("evaluation grid must contain both layers")
    early_rows = np.flatnonzero(t < float(t_cut) - _CUT_TOLERANCE)
    late_rows = np.flatnonzero(t >= float(t_cut) - _CUT_TOLERANCE)
    if early_rows.size == 0 or late_rows.size == 0:
        raise ValueError("evaluation times must cover both sides of t_cut")
    pinn = np.empty_like(fd_field)
    _assign_field(pinn, early_rows, left, early_layer_1, early_layer_2, x, t, device)
    _assign_field(pinn, late_rows, left, late_layer_1, late_layer_2, x, t, device)
    boundary_left = _boundary_series(early_layer_1, late_layer_1, problem.x_left, t, early_rows, late_rows, device)
    boundary_right = _boundary_series(early_layer_2, late_layer_2, problem.x_right, t, early_rows, late_rows, device)
    interface = _routed_interface(
        early_layer_1,
        early_layer_2,
        late_layer_1,
        late_layer_2,
        problem,
        t,
        early_rows,
        late_rows,
        device,
    )
    material_1 = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1")
    material_2 = ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2")
    residual_1 = _routed_residual(early_layer_1, late_layer_1, material_1, x[left], t, early_rows, late_rows, device)
    residual_2 = _routed_residual(early_layer_2, late_layer_2, material_2, x[~left], t, early_rows, late_rows, device)
    snapshot_times = np.asarray(snapshot_times, dtype=np.float64)
    metrics = _metrics(
        problem,
        x,
        t,
        pinn,
        fd_field,
        boundary_left,
        boundary_right,
        interface,
        reference.interface_temperature[time_indices],
        reference.interface_flux[time_indices],
        residual_1,
        residual_2,
        reference.energy_balance_error,
        reference.energy,
        snapshot_times,
    )
    return TransientEvaluation(
        x=x,
        t=t,
        pinn=pinn,
        reference=fd_field,
        snapshot_times=snapshot_times,
        boundary_left=boundary_left,
        boundary_right=boundary_right,
        interface_temperature_1=interface["temperature_1"],
        interface_temperature_2=interface["temperature_2"],
        interface_flux_1=interface["flux_1"],
        interface_flux_2=interface["flux_2"],
        interface_temperature_reference=reference.interface_temperature[time_indices],
        interface_flux_reference=reference.interface_flux[time_indices],
        residual_1=residual_1,
        residual_2=residual_2,
        x_1=x[left],
        x_2=x[~left],
        fd_t=reference.t,
        energy=reference.energy,
        energy_from_flux=reference.energy_from_flux,
        energy_balance_error=reference.energy_balance_error,
        metrics=metrics,
    )


def _assign_field(
    destination: np.ndarray,
    rows: np.ndarray,
    left: np.ndarray,
    model_1: nn.Module,
    model_2: nn.Module,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device,
) -> None:
    destination[np.ix_(rows, np.flatnonzero(left))] = predict_field(model_1, x[left], t[rows], device)
    destination[np.ix_(rows, np.flatnonzero(~left))] = predict_field(model_2, x[~left], t[rows], device)


def _boundary_series(
    early: nn.Module,
    late: nn.Module,
    x_value: float,
    t: np.ndarray,
    early_rows: np.ndarray,
    late_rows: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    values = np.empty(t.size, dtype=np.float64)
    coordinate = np.asarray([x_value], dtype=np.float64)
    if early_rows.size:
        values[early_rows] = predict_field(early, coordinate, t[early_rows], device).reshape(-1)
    if late_rows.size:
        values[late_rows] = predict_field(late, coordinate, t[late_rows], device).reshape(-1)
    return values


def _routed_interface(
    early_layer_1: nn.Module,
    early_layer_2: nn.Module,
    late_layer_1: nn.Module,
    late_layer_2: nn.Module,
    problem: TwoLayerTransient,
    t: np.ndarray,
    early_rows: np.ndarray,
    late_rows: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    assembled = {
        key: np.empty(t.size, dtype=np.float64)
        for key in ("temperature_1", "temperature_2", "flux_1", "flux_2")
    }
    if early_rows.size:
        early = _interface_traces(early_layer_1, early_layer_2, problem, t[early_rows], device)
        for key, values in early.items():
            assembled[key][early_rows] = values
    if late_rows.size:
        late = _interface_traces(late_layer_1, late_layer_2, problem, t[late_rows], device)
        for key, values in late.items():
            assembled[key][late_rows] = values
    return assembled


def _routed_residual(
    early: nn.Module,
    late: nn.Module,
    material: ConstantMaterial,
    x: np.ndarray,
    t: np.ndarray,
    early_rows: np.ndarray,
    late_rows: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    residual = np.empty((t.size, x.size), dtype=np.float64)
    if early_rows.size:
        residual[early_rows] = _residual_field(early, material, x, t[early_rows], device)
    if late_rows.size:
        residual[late_rows] = _residual_field(late, material, x, t[late_rows], device)
    return residual


def _state_on_grid(
    model_1: nn.Module,
    model_2: nn.Module,
    problem: TwoLayerTransient,
    x: np.ndarray,
    t_cut: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    left = x < problem.interface
    moment = np.asarray([t_cut], dtype=np.float64)
    temperature = np.empty(x.size, dtype=np.float64)
    temperature[left] = predict_field(model_1, x[left], moment, device).reshape(-1)
    temperature[~left] = predict_field(model_2, x[~left], moment, device).reshape(-1)
    derivative = np.empty(x.size, dtype=np.float64)
    derivative[left] = _time_derivative(model_1, x[left], t_cut, device)
    derivative[~left] = _time_derivative(model_2, x[~left], t_cut, device)
    return temperature, derivative


def _time_derivative(model: nn.Module, x: np.ndarray, t_cut: float, device: torch.device) -> np.ndarray:
    model.eval()
    x_tensor = torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1, 1), dtype=torch.float32, device=device)
    t_tensor = torch.full((x_tensor.shape[0], 1), float(t_cut), dtype=torch.float32, device=device, requires_grad=True)
    values = partial(model(x_tensor, t_tensor), t_tensor)
    return values.detach().cpu().numpy().reshape(-1)


def _interface_flux(
    model_1: nn.Module,
    model_2: nn.Module,
    problem: TwoLayerTransient,
    t_cut: float,
    device: torch.device,
) -> tuple[float, float]:
    model_1.eval()
    model_2.eval()
    material_1 = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1")
    material_2 = ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2")
    x = torch.full((1, 1), problem.interface, dtype=torch.float32, device=device, requires_grad=True)
    t = torch.full((1, 1), float(t_cut), dtype=torch.float32, device=device)
    _temperature_1, flux_1 = temperature_and_flux(model_1, x, t, material_1)
    _temperature_2, flux_2 = temperature_and_flux(model_2, x, t, material_2)
    return float(flux_1.detach()), float(flux_2.detach())


def _fd_time_derivative(reference: TwoLayerFiniteDifferenceResult, index: int) -> np.ndarray:
    if index <= 0 or index >= reference.t.size - 1:
        raise ValueError("t_cut must have neighbouring finite-difference levels")
    step = float(reference.t[index + 1] - reference.t[index - 1])
    if step <= 0.0:
        raise ValueError("finite-difference times must increase")
    return (reference.temperature[index + 1] - reference.temperature[index - 1]) / step


def _cut_index(t: np.ndarray, t_cut: float) -> int:
    index = int(np.argmin(np.abs(np.asarray(t, dtype=np.float64) - float(t_cut))))
    if abs(float(t[index]) - float(t_cut)) > 1e-8:
        raise ValueError(f"t_cut {t_cut} is not on the finite-difference grid")
    return index


def _layer_jump(
    temperature_early: np.ndarray,
    temperature_late: np.ndarray,
    derivative_early: np.ndarray,
    derivative_late: np.ndarray,
    derivative_fd: np.ndarray,
) -> dict[str, float]:
    temperature_jump = temperature_early - temperature_late
    derivative_jump = derivative_early - derivative_late
    scale = float(np.sqrt(np.mean(np.square(derivative_early))))
    rmse = float(np.sqrt(np.mean(np.square(derivative_jump))))
    return {
        "temperature_jump_max": float(np.max(np.abs(temperature_jump))),
        "temperature_jump_rmse": float(np.sqrt(np.mean(np.square(temperature_jump)))),
        "derivative_jump_max": float(np.max(np.abs(derivative_jump))),
        "derivative_jump_rmse": rmse,
        "derivative_relative": rmse / max(scale, 1e-12),
        "derivative_rmse_vs_fd": float(np.sqrt(np.mean(np.square(0.5 * (derivative_early + derivative_late) - derivative_fd)))),
    }
