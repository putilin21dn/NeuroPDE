"""Диагностика интегрального баланса после обучения.

Узлы конечной разности сюда не входят как цели. Сетка эксперимента 4
используется только при сравнении уже обученного поля. Удельный
интегральный остаток и точечная невязка считаются на одной и той же
заранее заданной решётке контрольных объёмов.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.control_volumes import ControlVolumes, sample_evaluation_volumes
from thermal_protection.evaluation.local_residual import DISTANCE_BINS
from thermal_protection.losses.conservative import (
    global_energy_statement,
    material_for_layer,
    quadrature_rule,
    strong_residual_values,
    weak_balance,
)
from thermal_protection.numerics.quadrature import map_interval
from thermal_protection.physics.multilayer import TwoLayerTransient

ENERGY_INTERVALS = (
    (0.0, 0.0001),
    (0.0, 0.0005),
    (0.0, 0.001),
    (0.0, 0.005),
    (0.0, 0.01),
    (0.0, 0.1),
    (0.001, 0.005),
    (0.01, 0.1),
    (0.05, 0.1),
)
INTERFACE_PROBE_TIMES = (0.0, 1.0e-5, 1.0e-4, 5.0e-4, 1.0e-3, 5.0e-3, 1.0e-2, 0.1)


def evaluate_conservation(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    *,
    quadrature_order: int,
    device: torch.device,
    volumes: ControlVolumes | None = None,
) -> dict[str, object]:
    """Снять weak-form, энергию и интерфейс на фиксированных интервалах."""
    model_layer_1.eval()
    model_layer_2.eval()
    grid = volumes if volumes is not None else sample_evaluation_volumes(problem, device=device, dtype=torch.float32)
    grid = grid.to(device)
    nodes, weights = quadrature_rule(quadrature_order, device, grid.x_a.dtype)
    weak = _weak_table(model_layer_1, model_layer_2, problem, grid, nodes, weights)
    energy = _energy_table(model_layer_1, model_layer_2, problem, nodes, weights)
    probe = interface_probe(model_layer_1, model_layer_2, problem, INTERFACE_PROBE_TIMES, device)
    summary = summarize_conservation(weak, energy)
    return {"volumes": weak, "energy": energy, "interface_probe": probe, "summary": summary}


def quadrature_model_study(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    orders: tuple[int, ...],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Как меняется удельный остаток замороженной модели при росте порядка."""
    volumes = sample_evaluation_volumes(problem, device=device, dtype=torch.float32)
    report: dict[str, dict[str, float]] = {}
    reference_specific: torch.Tensor | None = None
    for order in orders:
        nodes, weights = quadrature_rule(order, device, volumes.x_a.dtype)
        specific = _specific_column(model_layer_1, model_layer_2, problem, volumes, nodes, weights)
        absolute = specific.abs()
        entry = {
            "mean_abs": float(absolute.mean()),
            "rmse": float(torch.sqrt(torch.mean(specific.square()))),
            "max_abs": float(absolute.max()),
        }
        if reference_specific is not None:
            gap = (specific - reference_specific).abs()
            entry["mean_abs_gap_from_previous"] = float(gap.mean())
            entry["max_abs_gap_from_previous"] = float(gap.max())
        reference_specific = specific.detach()
        report[str(order)] = entry
    return report


def interface_probe(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    times: tuple[float, ...],
    device: torch.device,
) -> list[dict[str, float]]:
    """Температура и поток стыка в заданные моменты, включая угол ``(ξ, 0)``."""
    rows: list[dict[str, float]] = []
    for moment in times:
        x = torch.full((1, 1), problem.interface, device=device, dtype=torch.float32, requires_grad=True)
        t = torch.full((1, 1), float(moment), device=device, dtype=torch.float32)
        temperature_1, flux_1, temperature_2, flux_2 = _interface_values(
            model_layer_1,
            model_layer_2,
            problem,
            x,
            t,
        )
        jump = temperature_1 - temperature_2
        gap = flux_1 - flux_2
        rows.append(
            {
                "time": float(moment),
                "temperature_1": temperature_1,
                "temperature_2": temperature_2,
                "temperature_jump": jump,
                "temperature_jump_square": jump * jump,
                "flux_1": flux_1,
                "flux_2": flux_2,
                "flux_gap": gap,
                "flux_gap_square": gap * gap,
            }
        )
    return rows


def summarize_conservation(weak: dict[str, np.ndarray], energy: list[dict[str, float]]) -> dict[str, object]:
    specific = np.asarray(weak["specific"], dtype=np.float64)
    raw = np.asarray(weak["raw"], dtype=np.float64)
    strong = np.asarray(weak["strong_rmse"], dtype=np.float64)
    summary = {
        "weak_rmse": _rmse(specific),
        "weak_mae": float(np.mean(np.abs(specific))),
        "weak_max": float(np.max(np.abs(specific))),
        "raw_rmse": _rmse(raw),
        "raw_mae": float(np.mean(np.abs(raw))),
        "raw_max": float(np.max(np.abs(raw))),
        "strong_inside_rmse": _rmse(strong),
        "masking_ratio_rmse": _rmse(strong) / max(_rmse(specific), 1e-12),
        "volumes_where_strong_exceeds_weak_by_10": float(np.mean(strong > 10.0 * np.abs(specific))),
        "by_layer": {
            "layer_1": _masked_stats(specific, raw, strong, weak["layer_index"] == 0),
            "layer_2": _masked_stats(specific, raw, strong, weak["layer_index"] == 1),
        },
        "by_dx": [_group_stats(weak, specific, strong, np.isclose(weak["dx"], dx), f"{dx:g}") for dx in sorted(set(weak["dx"].tolist()))],
        "by_dt": [_group_stats(weak, specific, strong, np.isclose(weak["dt"], dt), f"{dt:g}") for dt in sorted(set(weak["dt"].tolist()))],
        "by_distance": [_group_stats(weak, specific, strong, _distance_mask(weak["distance"], low, high), label) for low, high, label in DISTANCE_BINS],
        "by_temporal_class": [
            _group_stats(weak, specific, strong, weak["temporal_class"] == name, name)
            for name in sorted(set(weak["temporal_class"].tolist()))
        ],
        "global_energy_error": float(max(abs(row["global_raw"]) for row in energy)),
        "layer_1_energy_error": float(max(abs(row["layer_1_raw"]) for row in energy)),
        "layer_2_energy_error": float(max(abs(row["layer_2_raw"]) for row in energy)),
        "interface_energy_contribution": float(max(abs(row["interface_flux_integral"]) for row in energy)),
    }
    return summary


def _weak_table(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    volumes: ControlVolumes,
    nodes: torch.Tensor,
    weights: torch.Tensor,
) -> dict[str, np.ndarray]:
    columns: list[dict[str, np.ndarray]] = []
    for layer_index, model in ((0, model_layer_1), (1, model_layer_2)):
        subset = volumes.layer(layer_index)
        raw, specific = weak_balance(model, subset, material_for_layer(problem, layer_index), nodes, weights)
        strong = _strong_rmse_inside(model, subset, material_for_layer(problem, layer_index), nodes)
        columns.append(
            {
                "raw": raw.detach().cpu().numpy().reshape(-1),
                "specific": specific.detach().cpu().numpy().reshape(-1),
                "strong_rmse": strong.detach().cpu().numpy().reshape(-1),
                "dx": subset.dx.detach().cpu().numpy().reshape(-1),
                "dt": subset.dt.detach().cpu().numpy().reshape(-1),
                "distance": subset.distance_to_interface.detach().cpu().numpy().reshape(-1),
                "layer_index": subset.layer_index.detach().cpu().numpy().reshape(-1),
                "spatial_class": np.asarray(subset.spatial_class),
                "temporal_class": np.asarray(subset.temporal_class),
            }
        )
    return {key: np.concatenate([column[key] for column in columns]) for key in columns[0]}


def _specific_column(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    volumes: ControlVolumes,
    nodes: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    parts = []
    for layer_index, model in ((0, model_layer_1), (1, model_layer_2)):
        subset = volumes.layer(layer_index)
        _raw, specific = weak_balance(model, subset, material_for_layer(problem, layer_index), nodes, weights)
        parts.append(specific.detach().reshape(-1))
    return torch.cat(parts)


def _strong_rmse_inside(
    model: nn.Module,
    volumes: ControlVolumes,
    material,
    nodes: torch.Tensor,
    chunk: int = 8,
) -> torch.Tensor:
    outputs = []
    count = len(volumes)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        mask = torch.zeros(count, dtype=torch.bool, device=volumes.x_a.device)
        mask[start:stop] = True
        part = volumes.subset(mask)
        x_quad = map_interval(part.x_a, part.x_b, nodes)
        t_quad = map_interval(part.t_a, part.t_b, nodes)
        number, order = x_quad.shape
        x_grid = x_quad[:, :, None].expand(number, order, order).reshape(-1, 1)
        t_grid = t_quad[:, None, :].expand(number, order, order).reshape(-1, 1)
        residual = strong_residual_values(model, x_grid, t_grid, material).reshape(number, order * order)
        outputs.append(torch.sqrt(torch.mean(residual.square(), dim=1)))
    return torch.cat(outputs)


def _energy_table(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    nodes: torch.Tensor,
    weights: torch.Tensor,
) -> list[dict[str, float]]:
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
                "interface_flux_integral": float(statement["interface_flux_integral"].detach()),
                "layer_1_storage": float(statement["layer_1_storage"].detach()),
                "layer_2_storage": float(statement["layer_2_storage"].detach()),
            }
        )
    return rows


def _interface_values(model_layer_1, model_layer_2, problem, x, t) -> tuple[float, float, float, float]:
    from thermal_protection.losses.transient_two_layer import _temperature_and_flux

    temperature_1, flux_1 = _temperature_and_flux(model_layer_1, x, t, material_for_layer(problem, 0))
    temperature_2, flux_2 = _temperature_and_flux(model_layer_2, x, t, material_for_layer(problem, 1))
    return (
        float(temperature_1.detach()),
        float(flux_1.detach()),
        float(temperature_2.detach()),
        float(flux_2.detach()),
    )


def _masked_stats(specific: np.ndarray, raw: np.ndarray, strong: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if not np.any(mask):
        return {"count": 0, "weak_rmse": math.nan, "weak_mae": math.nan, "weak_max": math.nan, "strong_rmse": math.nan}
    return {
        "count": int(np.sum(mask)),
        "weak_rmse": _rmse(specific[mask]),
        "weak_mae": float(np.mean(np.abs(specific[mask]))),
        "weak_max": float(np.max(np.abs(specific[mask]))),
        "raw_rmse": _rmse(raw[mask]),
        "strong_rmse": _rmse(strong[mask]),
    }


def _group_stats(
    weak: dict[str, np.ndarray],
    specific: np.ndarray,
    strong: np.ndarray,
    mask: np.ndarray,
    label: str,
) -> dict[str, float | str]:
    stats = _masked_stats(specific, weak["raw"], strong, mask)
    stats["label"] = label
    return stats


def _distance_mask(distance: np.ndarray, low: float, high: float) -> np.ndarray:
    above = distance >= low
    if math.isinf(high):
        return above
    return above & (distance < high)


def _rmse(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return math.nan
    return float(np.sqrt(np.mean(array**2)))
