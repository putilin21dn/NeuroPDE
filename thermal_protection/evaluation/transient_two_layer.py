"""Сравнение PINN и консервативной конечной разности на одной сетке."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation import FieldMetrics, field_metrics, predict_field
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import TwoLayerFiniteDifferenceResult

_FLUX_SCALE_FRACTION = 0.01


@dataclass
class TransientEvaluation:
    x: np.ndarray
    t: np.ndarray
    pinn: np.ndarray
    reference: np.ndarray
    snapshot_times: np.ndarray
    boundary_left: np.ndarray
    boundary_right: np.ndarray
    interface_temperature_1: np.ndarray
    interface_temperature_2: np.ndarray
    interface_flux_1: np.ndarray
    interface_flux_2: np.ndarray
    interface_temperature_reference: np.ndarray
    interface_flux_reference: np.ndarray
    residual_1: np.ndarray
    residual_2: np.ndarray
    x_1: np.ndarray
    x_2: np.ndarray
    fd_t: np.ndarray
    energy: np.ndarray
    energy_from_flux: np.ndarray
    energy_balance_error: np.ndarray
    metrics: dict[str, object]


def evaluate_transient(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    reference: TwoLayerFiniteDifferenceResult,
    time_indices: np.ndarray,
    snapshot_times: np.ndarray,
    device: torch.device,
) -> TransientEvaluation:
    """Снять поле PINN в узлах конечной разности.

    ``time_indices`` выбирают строки решения FD. Это не коллокационный набор:
    узлы — центры ячеек, время — уровни неявного Эйлера.
    """
    if time_indices.size < 2:
        raise ValueError("at least two time levels are required")
    x = reference.x
    t = reference.t[time_indices]
    fd_field = reference.temperature[time_indices]
    left_mask = x < problem.interface
    if not np.any(left_mask) or not np.any(~left_mask):
        raise ValueError("evaluation grid must contain both layers")
    pinn = np.empty_like(fd_field)
    pinn[:, left_mask] = predict_field(model_layer_1, x[left_mask], t, device)
    pinn[:, ~left_mask] = predict_field(model_layer_2, x[~left_mask], t, device)

    boundary_left = predict_field(model_layer_1, np.asarray([problem.x_left]), t, device).reshape(-1)
    boundary_right = predict_field(model_layer_2, np.asarray([problem.x_right]), t, device).reshape(-1)
    interface = _interface_traces(model_layer_1, model_layer_2, problem, t, device)
    residual_1 = _residual_field(
        model_layer_1,
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        x[left_mask],
        t,
        device,
    )
    residual_2 = _residual_field(
        model_layer_2,
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
        x[~left_mask],
        t,
        device,
    )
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
        x_1=x[left_mask],
        x_2=x[~left_mask],
        fd_t=reference.t,
        energy=reference.energy,
        energy_from_flux=reference.energy_from_flux,
        energy_balance_error=reference.energy_balance_error,
        metrics=metrics,
    )


def select_time_indices(t: np.ndarray, stride: int, snapshot_times: np.ndarray) -> np.ndarray:
    """Взять каждый ``stride``-й уровень и обязательно добавить контрольные моменты."""
    if stride < 1:
        raise ValueError("stride must be positive")
    selected = set(range(0, t.size, stride))
    selected.add(t.size - 1)
    for target in np.asarray(snapshot_times, dtype=np.float64):
        index = int(np.argmin(np.abs(t - target)))
        if abs(float(t[index]) - float(target)) > 1e-8:
            raise ValueError(f"snapshot time {target} is not on the finite-difference grid")
        selected.add(index)
    return np.asarray(sorted(selected), dtype=np.int64)


def _metrics(
    problem: TwoLayerTransient,
    x: np.ndarray,
    t: np.ndarray,
    pinn: np.ndarray,
    reference: np.ndarray,
    boundary_left: np.ndarray,
    boundary_right: np.ndarray,
    interface: dict[str, np.ndarray],
    interface_temperature_reference: np.ndarray,
    interface_flux_reference: np.ndarray,
    residual_1: np.ndarray,
    residual_2: np.ndarray,
    energy_balance_error: np.ndarray,
    energy: np.ndarray,
    snapshot_times: np.ndarray,
) -> dict[str, object]:
    initial_target = problem.initial_numpy(x)
    initial_error = np.abs(pinn[0] - initial_target)
    return {
        "field": _extended_metrics(pinn, reference),
        "initial_time": _extended_metrics(pinn[0], reference[0]),
        "final_time": _extended_metrics(pinn[-1], reference[-1]),
        "snapshots": _snapshots(t, pinn, reference, snapshot_times),
        "boundary_left_mae": float(np.mean(np.abs(boundary_left - problem.temperature_left))),
        "boundary_left_max": float(np.max(np.abs(boundary_left - problem.temperature_left))),
        "boundary_right_mae": float(np.mean(np.abs(boundary_right - problem.temperature_right))),
        "boundary_right_max": float(np.max(np.abs(boundary_right - problem.temperature_right))),
        "initial_condition_mae": float(np.mean(initial_error)),
        "initial_condition_max": float(np.max(initial_error)),
        **_interface_metrics(problem, interface, interface_temperature_reference, interface_flux_reference),
        "residual_1_rmse": float(np.sqrt(np.mean(residual_1**2))),
        "residual_1_max": float(np.max(np.abs(residual_1))),
        "residual_2_rmse": float(np.sqrt(np.mean(residual_2**2))),
        "residual_2_max": float(np.max(np.abs(residual_2))),
        "fd_energy_balance_max_abs": float(np.max(np.abs(energy_balance_error))),
        "fd_energy_balance_max_rel": float(
            np.max(np.abs(energy_balance_error)) / max(float(np.max(np.abs(energy))), 1e-12)
        ),
        "reference_interface_temperature_final": float(interface_temperature_reference[-1]),
        "reference_interface_flux_max_abs": float(np.max(np.abs(interface_flux_reference))),
    }


def _snapshots(
    t: np.ndarray,
    pinn: np.ndarray,
    reference: np.ndarray,
    snapshot_times: np.ndarray,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for target in snapshot_times:
        index = int(np.argmin(np.abs(t - target)))
        if abs(float(t[index]) - float(target)) > 1e-8:
            raise ValueError(f"snapshot time {target} is not on the evaluation grid")
        metrics = _extended_metrics(pinn[index], reference[index])
        metrics["time"] = float(t[index])
        rows.append(metrics)
    return rows


def _interface_metrics(
    problem: TwoLayerTransient,
    interface: dict[str, np.ndarray],
    interface_temperature_reference: np.ndarray,
    interface_flux_reference: np.ndarray,
) -> dict[str, float]:
    jump = interface["temperature_1"] - interface["temperature_2"]
    flux_gap = interface["flux_1"] - interface["flux_2"]
    amplitude = max(abs(problem.initial_amplitude), 1e-12)
    flux_scale = max(
        float(np.max(np.abs(interface_flux_reference))),
        float(np.max(np.abs(interface["flux_1"]))),
        float(np.max(np.abs(interface["flux_2"]))),
        1e-12,
    )
    active = np.maximum(np.abs(interface_flux_reference), flux_scale * _FLUX_SCALE_FRACTION)
    return {
        "temperature_jump_max": float(np.max(np.abs(jump))),
        "temperature_jump_rmse": float(np.sqrt(np.mean(jump**2))),
        "temperature_jump_over_amplitude": float(np.max(np.abs(jump)) / amplitude),
        "flux_mismatch_max": float(np.max(np.abs(flux_gap))),
        "flux_mismatch_rmse": float(np.sqrt(np.mean(flux_gap**2))),
        "flux_mismatch_over_scale": float(np.max(np.abs(flux_gap)) / flux_scale),
        "flux_scale": flux_scale,
        "mean_relative_flux_mismatch_where_flux_is_not_small": float(np.mean(np.abs(flux_gap) / active)),
        "interface_temperature_rmse_vs_fd": float(
            np.sqrt(
                np.mean(
                    (
                        0.5 * (interface["temperature_1"] + interface["temperature_2"])
                        - interface_temperature_reference
                    )
                    ** 2
                )
            )
        ),
        "interface_flux_rmse_vs_fd": float(
            np.sqrt(np.mean((0.5 * (interface["flux_1"] + interface["flux_2"]) - interface_flux_reference) ** 2))
        ),
    }


def _extended_metrics(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    base: FieldMetrics = field_metrics(predicted, reference)
    predicted_flat = np.asarray(predicted, dtype=np.float64).ravel()
    reference_flat = np.asarray(reference, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(reference_flat))
    uncentered = float(np.linalg.norm(predicted_flat - reference_flat) / denominator) if denominator > 0.0 else float("inf")
    values = base.as_dict()
    values["relative_l2_uncentered"] = uncentered
    return values


def _interface_traces(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    t: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    x = torch.full((t.size, 1), problem.interface, dtype=torch.float32, device=device, requires_grad=True)
    time = torch.tensor(np.asarray(t, dtype=np.float64).reshape(-1, 1), dtype=torch.float32, device=device)
    model_layer_1.eval()
    model_layer_2.eval()
    material_1 = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1")
    material_2 = ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2")
    temperature_1 = model_layer_1(x, time)
    temperature_2 = model_layer_2(x, time)
    flux_1 = material_1.thermal_conductivity(temperature_1) * partial(temperature_1, x)
    flux_2 = material_2.thermal_conductivity(temperature_2) * partial(temperature_2, x)
    return {
        "temperature_1": temperature_1.detach().cpu().numpy().reshape(-1),
        "temperature_2": temperature_2.detach().cpu().numpy().reshape(-1),
        "flux_1": flux_1.detach().cpu().numpy().reshape(-1),
        "flux_2": flux_2.detach().cpu().numpy().reshape(-1),
    }


def _residual_field(
    model: nn.Module,
    material: ConstantMaterial,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    time_grid, space_grid = np.meshgrid(t, x, indexing="ij")
    flat_x = space_grid.reshape(-1)
    flat_t = time_grid.reshape(-1)
    residual = np.empty(flat_x.size, dtype=np.float64)
    for start in range(0, flat_x.size, batch_size):
        stop = min(start + batch_size, flat_x.size)
        x_tensor = torch.tensor(flat_x[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
        t_tensor = torch.tensor(flat_t[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
        values = layer_residual(model, x_tensor, t_tensor, material)
        residual[start:stop] = values.detach().cpu().numpy().reshape(-1)
        del values, x_tensor, t_tensor
    return residual.reshape(time_grid.shape)
