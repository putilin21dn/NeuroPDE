"""Где сидит физическая невязка, без выбрасывания окрестности стыка.

Зоны и окна заданы до прогонов. Исключение одной ячейки угла — только
дополнительная диагностика: основная метрика считается по всей области.
Точка ``(ξ, 0)`` на сетке конечных разностей не лежит в центре ячейки.
Ближайшая к стыку ячейка при ``t = 0`` — прокси этой точки. Отдельное
значение в точном ``(ξ, 0)`` считается автодифференцированием сети.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation.early_time import range_mask
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient

DISTANCE_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 0.01, "|x-ξ| < 0.01"),
    (0.01, 0.02, "0.01 ≤ |x-ξ| < 0.02"),
    (0.02, 0.05, "0.02 ≤ |x-ξ| < 0.05"),
    (0.05, math.inf, "|x-ξ| ≥ 0.05"),
)
TIME_WINDOWS: tuple[tuple[float, float, bool, str], ...] = (
    (0.0, 0.001, False, "[0, 0.001)"),
    (0.001, 0.005, False, "[0.001, 0.005)"),
    (0.005, 0.01, False, "[0.005, 0.01)"),
    (0.01, 0.02, False, "[0.01, 0.02)"),
    (0.02, 0.1, True, "[0.02, 0.1]"),
)
CORNER_DISTANCE = 0.05
CORNER_TIME = 0.01
PROFILE_TIMES = (0.0, 1.0e-4, 5.0e-4, 1.0e-3, 5.0e-3, 1.0e-2, 0.1)
PROFILE_X = (0.25, 0.45, 0.49, 0.51, 0.55, 0.75)
INTERFACE_PROBE_TIMES = (0.0, 1.0e-5, 1.0e-4, 5.0e-4, 1.0e-3, 5.0e-3, 1.0e-2, 0.1)


def diagnose_residual_fields(
    x_1: np.ndarray,
    x_2: np.ndarray,
    t: np.ndarray,
    residual_1: np.ndarray,
    residual_2: np.ndarray,
    interface: float,
) -> dict[str, object]:
    """Сводка невязки по расстоянию, времени и углу ``(ξ, 0)``."""
    space_1 = np.asarray(x_1, dtype=np.float64).reshape(-1)
    space_2 = np.asarray(x_2, dtype=np.float64).reshape(-1)
    times = np.asarray(t, dtype=np.float64).reshape(-1)
    field_1 = np.asarray(residual_1, dtype=np.float64)
    field_2 = np.asarray(residual_2, dtype=np.float64)
    if field_1.shape != (times.size, space_1.size) or field_2.shape != (times.size, space_2.size):
        raise ValueError("residual fields must have shape (time, x)")
    if abs(float(times[0])) > 1e-12:
        raise ValueError("residual diagnostic expects the first time level to be t = 0")
    distance_1 = np.abs(space_1 - interface)
    distance_2 = np.abs(space_2 - interface)
    sse_1 = float(np.sum(field_1**2))
    sse_2 = float(np.sum(field_2**2))
    layers = {
        "layer_1": _layer_report(field_1, space_1, distance_1, times, sse_1, interface),
        "layer_2": _layer_report(field_2, space_2, distance_2, times, sse_2, interface),
    }
    neighborhood = _neighborhood(field_1, field_2, distance_1, distance_2, times)
    excluded = _excluded_pair(layers)
    return {
        "layers": layers,
        "distance_bins": [_pair_bin(layers, "distance", index) for index in range(len(DISTANCE_BINS))],
        "time_windows": [_pair_bin(layers, "time", index) for index in range(len(TIME_WINDOWS))],
        "cross": {
            "layer_1": layers["layer_1"]["cross"],
            "layer_2": layers["layer_2"]["cross"],
        },
        "corner": {
            "neighborhood_distance": CORNER_DISTANCE,
            "neighborhood_time": CORNER_TIME,
            "neighborhood_rmse": neighborhood["rmse"],
            "neighborhood_mae": neighborhood["mae"],
            "neighborhood_max": neighborhood["max_abs"],
            "neighborhood_count": neighborhood["count"],
            "neighborhood_sse_share": neighborhood["sse_share"],
            "rmse_full": excluded["rmse_full"],
            "rmse_without_corner_cell": excluded["rmse_without_corner_cell"],
            "corner_cell_layer_1": layers["layer_1"]["corner_cell"],
            "corner_cell_layer_2": layers["layer_2"]["corner_cell"],
        },
        "profiles": {
            "times": _profiles_at_times(field_1, field_2, space_1, space_2, times),
            "coordinates": _profiles_at_coordinates(field_1, field_2, space_1, space_2, times, interface),
        },
    }


def corner_residual_rmse(diagnostics: dict[str, object]) -> float:
    corner = diagnostics["corner"]
    assert isinstance(corner, dict)
    return float(corner["neighborhood_rmse"])


def compact_diagnostics(diagnostics: dict[str, object]) -> dict[str, object]:
    """Убрать профили-массивы из того, что пишется в ``metrics.json``."""
    layers = {}
    source = diagnostics["layers"]
    assert isinstance(source, dict)
    for name, layer in source.items():
        assert isinstance(layer, dict)
        layers[name] = {
            "rmse": layer["rmse"],
            "mae": layer["mae"],
            "max_abs": layer["max_abs"],
            "count": layer["count"],
            "corner_cell": layer["corner_cell"],
            "max_location": layer["max_location"],
            "distance": layer["distance"],
            "time": layer["time"],
        }
    return {
        "layers": layers,
        "distance_bins": diagnostics["distance_bins"],
        "time_windows": diagnostics["time_windows"],
        "cross": diagnostics["cross"],
        "corner": diagnostics["corner"],
    }


def exact_corner_residual(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    device: torch.device,
) -> dict[str, float]:
    """Невязка ровно в ``(ξ, 0)``, не в центре ближайшей ячейки."""
    material_1 = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1")
    material_2 = ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2")
    left = _point_residual(model_layer_1, problem.interface, problem.t_min, material_1, device)
    right = _point_residual(model_layer_2, problem.interface, problem.t_min, material_2, device)
    return {"layer_1": left, "layer_2": right, "x": float(problem.interface), "t": float(problem.t_min)}


def interface_probe(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    reference_t: np.ndarray,
    reference_temperature: np.ndarray,
    reference_flux: np.ndarray,
    device: torch.device,
    times: tuple[float, ...] = INTERFACE_PROBE_TIMES,
) -> list[dict[str, float | str]]:
    """``ΔT`` и ``Δq`` в заданные моменты. Вне узлов FD значение эталона интерполируется."""
    material_1 = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1")
    material_2 = ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2")
    rows: list[dict[str, float | str]] = []
    model_layer_1.eval()
    model_layer_2.eval()
    for moment in times:
        x = torch.full((1, 1), problem.interface, dtype=torch.float32, device=device, requires_grad=True)
        t = torch.full((1, 1), float(moment), dtype=torch.float32, device=device)
        temperature_1 = model_layer_1(x, t)
        temperature_2 = model_layer_2(x, t)
        flux_1 = material_1.thermal_conductivity(temperature_1) * partial(temperature_1, x)
        flux_2 = material_2.thermal_conductivity(temperature_2) * partial(temperature_2, x)
        fd_temperature, fd_flux, source = _reference_interface(reference_t, reference_temperature, reference_flux, float(moment))
        q1 = float(flux_1.detach())
        q2 = float(flux_2.detach())
        rows.append(
            {
                "time": float(moment),
                "fd_source": source,
                "temperature_1": float(temperature_1.detach()),
                "temperature_2": float(temperature_2.detach()),
                "temperature_fd": fd_temperature,
                "delta_temperature": float(temperature_1.detach()) - float(temperature_2.detach()),
                "flux_1": q1,
                "flux_2": q2,
                "flux_fd": fd_flux,
                "delta_flux": q1 - q2,
            }
        )
    return rows


def _layer_report(
    field: np.ndarray,
    x: np.ndarray,
    distance: np.ndarray,
    times: np.ndarray,
    sse: float,
    interface: float,
) -> dict[str, object]:
    distance_rows = []
    for low, high, label in DISTANCE_BINS:
        mask = _distance_mask(distance, low, high)
        distance_rows.append(_stats(field[:, mask], sse, label))
    time_rows = []
    for start, stop, closed, label in TIME_WINDOWS:
        mask = range_mask(times, start, stop, closed)
        time_rows.append(_stats(field[mask, :], sse, label))
    cross = []
    for start, stop, closed, time_label in TIME_WINDOWS:
        time_mask = range_mask(times, start, stop, closed)
        for low, high, distance_label in DISTANCE_BINS:
            space_mask = _distance_mask(distance, low, high)
            values = field[np.ix_(time_mask, space_mask)]
            row = _stats(values, sse, f"{time_label}; {distance_label}")
            row["time"] = time_label
            row["distance"] = distance_label
            cross.append(row)
    corner_index = int(np.argmin(np.abs(x - interface)))
    kept = field.copy()
    dropped = float(field[0, corner_index])
    kept[0, corner_index] = np.nan
    finite = kept[np.isfinite(kept)]
    max_flat = int(np.argmax(np.abs(field)))
    max_t, max_x = np.unravel_index(max_flat, field.shape)
    return {
        "rmse": _rmse(field),
        "mae": float(np.mean(np.abs(field))),
        "max_abs": float(np.max(np.abs(field))),
        "sse": sse,
        "count": int(field.size),
        "distance": distance_rows,
        "time": time_rows,
        "cross": cross,
        "corner_cell": {
            "x": float(x[corner_index]),
            "t": float(times[0]),
            "distance": float(abs(x[corner_index] - interface)),
            "residual": dropped,
            "rmse_without_this_cell": _rmse(finite),
        },
        "max_location": {
            "x": float(x[max_x]),
            "t": float(times[max_t]),
            "residual": float(field[max_t, max_x]),
            "distance": float(abs(x[max_x] - interface)),
        },
    }


def _neighborhood(
    field_1: np.ndarray,
    field_2: np.ndarray,
    distance_1: np.ndarray,
    distance_2: np.ndarray,
    times: np.ndarray,
) -> dict[str, float]:
    time_mask = range_mask(times, 0.0, CORNER_TIME, False)
    values_1 = field_1[np.ix_(time_mask, distance_1 < CORNER_DISTANCE)]
    values_2 = field_2[np.ix_(time_mask, distance_2 < CORNER_DISTANCE)]
    if values_1.size == 0 or values_2.size == 0:
        raise ValueError("corner neighborhood contains no residual samples")
    pooled = np.concatenate((values_1.reshape(-1), values_2.reshape(-1)))
    total_sse = float(np.sum(field_1**2) + np.sum(field_2**2))
    sse = float(np.sum(pooled**2))
    return {
        "rmse": _rmse(pooled),
        "mae": float(np.mean(np.abs(pooled))),
        "max_abs": float(np.max(np.abs(pooled))),
        "count": int(pooled.size),
        "sse_share": sse / total_sse if total_sse > 0.0 else 0.0,
    }


def _excluded_pair(layers: dict[str, dict[str, object]]) -> dict[str, float]:
    full_sse = 0.0
    full_count = 0
    kept_sse = 0.0
    kept_count = 0
    for layer in layers.values():
        sse = float(layer["sse"])
        count = int(layer["count"])
        cell = layer["corner_cell"]
        assert isinstance(cell, dict)
        dropped = float(cell["residual"])
        full_sse += sse
        full_count += count
        kept_sse += sse - dropped**2
        kept_count += count - 1
    return {
        "rmse_full": math.sqrt(full_sse / full_count),
        "rmse_without_corner_cell": math.sqrt(kept_sse / kept_count),
    }


def _pair_bin(layers: dict[str, dict[str, object]], key: str, index: int) -> dict[str, object]:
    left = layers["layer_1"][key][index]
    right = layers["layer_2"][key][index]
    assert isinstance(left, dict) and isinstance(right, dict)
    sse = float(left["sse"]) + float(right["sse"])
    count = int(left["count"]) + int(right["count"])
    total = float(layers["layer_1"]["sse"]) + float(layers["layer_2"]["sse"])
    return {
        "label": left["label"],
        "rmse": math.sqrt(sse / count) if count else math.nan,
        "mae": _pooled_mae(left, right),
        "max_abs": max(float(left["max_abs"]), float(right["max_abs"])),
        "count": count,
        "sse_share": sse / total if total > 0.0 else 0.0,
        "layer_1_rmse": float(left["rmse"]),
        "layer_2_rmse": float(right["rmse"]),
        "layer_1_sse_share": float(left["sse_share"]),
        "layer_2_sse_share": float(right["sse_share"]),
    }


def _pooled_mae(left: dict[str, object], right: dict[str, object]) -> float:
    count_left = int(left["count"])
    count_right = int(right["count"])
    total = count_left + count_right
    if total == 0:
        return math.nan
    return (float(left["mae"]) * count_left + float(right["mae"]) * count_right) / total


def _profiles_at_times(
    field_1: np.ndarray,
    field_2: np.ndarray,
    x_1: np.ndarray,
    x_2: np.ndarray,
    times: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for target in PROFILE_TIMES:
        index = int(np.argmin(np.abs(times - target)))
        if abs(float(times[index]) - target) > 1e-8:
            raise ValueError(f"profile time {target} is not on the residual grid")
        rows.append(
            {
                "time": float(times[index]),
                "x_1": x_1.astype(np.float64),
                "residual_1": field_1[index].astype(np.float64),
                "x_2": x_2.astype(np.float64),
                "residual_2": field_2[index].astype(np.float64),
            }
        )
    return rows


def _profiles_at_coordinates(
    field_1: np.ndarray,
    field_2: np.ndarray,
    x_1: np.ndarray,
    x_2: np.ndarray,
    times: np.ndarray,
    interface: float,
) -> list[dict[str, object]]:
    rows = []
    for target in PROFILE_X:
        if target < interface:
            index = int(np.argmin(np.abs(x_1 - target)))
            actual = float(x_1[index])
            values = field_1[:, index]
            side = "layer_1"
        else:
            index = int(np.argmin(np.abs(x_2 - target)))
            actual = float(x_2[index])
            values = field_2[:, index]
            side = "layer_2"
        rows.append(
            {
                "target_x": float(target),
                "x": actual,
                "side": side,
                "distance": abs(actual - interface),
                "t": times.astype(np.float64),
                "residual": values.astype(np.float64),
            }
        )
    return rows


def _stats(values: np.ndarray, total_sse: float, label: str) -> dict[str, float | str | int]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return {
            "label": label,
            "rmse": math.nan,
            "mae": math.nan,
            "max_abs": math.nan,
            "count": 0,
            "sse": 0.0,
            "sse_share": 0.0,
        }
    sse = float(np.sum(flat**2))
    return {
        "label": label,
        "rmse": _rmse(flat),
        "mae": float(np.mean(np.abs(flat))),
        "max_abs": float(np.max(np.abs(flat))),
        "count": int(flat.size),
        "sse": sse,
        "sse_share": sse / total_sse if total_sse > 0.0 else 0.0,
    }


def _distance_mask(distance: np.ndarray, low: float, high: float) -> np.ndarray:
    if math.isinf(high):
        return distance >= low
    return (distance >= low) & (distance < high)


def _rmse(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    return float(np.sqrt(np.mean(flat**2)))


def _point_residual(model: nn.Module, x_value: float, t_value: float, material: ConstantMaterial, device: torch.device) -> float:
    model.eval()
    x = torch.tensor([[x_value]], dtype=torch.float32, device=device, requires_grad=True)
    t = torch.tensor([[t_value]], dtype=torch.float32, device=device, requires_grad=True)
    residual = layer_residual(model, x, t, material)
    return float(residual.detach())


def _reference_interface(
    times: np.ndarray,
    temperature: np.ndarray,
    flux: np.ndarray,
    moment: float,
) -> tuple[float, float, str]:
    grid = np.asarray(times, dtype=np.float64)
    index = int(np.argmin(np.abs(grid - moment)))
    if abs(float(grid[index]) - moment) <= 1e-8:
        return float(temperature[index]), float(flux[index]), "node"
    right = int(np.searchsorted(grid, moment))
    left = right - 1
    if left < 0 or right >= grid.size:
        raise ValueError(f"time {moment} is outside the finite-difference grid")
    weight = (moment - float(grid[left])) / (float(grid[right]) - float(grid[left]))
    temperature_value = (1.0 - weight) * float(temperature[left]) + weight * float(temperature[right])
    flux_value = (1.0 - weight) * float(flux[left]) + weight * float(flux[right])
    return temperature_value, flux_value, "interpolated"
