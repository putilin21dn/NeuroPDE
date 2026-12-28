"""Локализация strong-form невязки без изменения постановки.

Невязка — та же ``ρ c T_t − ∂_x(k T_x)``, что в обучении. Сводка по слоям
повторяет определение эксперимента 4.8: strong-form RMSE есть среднее
RMSE двух слоёв, а не RMSE объединённой выборки. Поток ``q = k T_x``
направлен в сторону роста ``x`` и на стыке не меняет знак.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor, nn

from thermal_protection.losses.conservative import energy_statement, global_energy_statement, material_for_layer
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.numerics.quadrature import gauss_legendre
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient

RATIO_FLOOR = 1e-8
TIME_EDGES = (1e-4, 1e-3, 5e-3, 1e-2, 2e-2)
DISTANCE_EDGES = (5e-3, 1e-2, 2e-2, 5e-2)
TIME_LABELS = (
    "[0, 0.0001)",
    "[0.0001, 0.001)",
    "[0.001, 0.005)",
    "[0.005, 0.01)",
    "[0.01, 0.02)",
    "[0.02, 0.1]",
)
DISTANCE_LABELS = (
    "|x-ξ| < 0.005",
    "0.005 ≤ |x-ξ| < 0.01",
    "0.01 ≤ |x-ξ| < 0.02",
    "0.02 ≤ |x-ξ| < 0.05",
    "|x-ξ| ≥ 0.05",
)
ENERGY_INTERVALS = (
    (0.0, 0.001),
    (0.001, 0.01),
    (0.01, 0.1),
    (0.0, 0.1),
)


def mean_layer_rmse(rmse_layer_1: float, rmse_layer_2: float) -> float:
    """Strong-form RMSE эксперимента 4.8: полусумма RMSE слоёв."""
    return 0.5 * (float(rmse_layer_1) + float(rmse_layer_2))


def protected_ratio(numerator: np.ndarray, denominator: np.ndarray, floor: float = RATIO_FLOOR) -> np.ndarray:
    """``|числитель| / max(|знаменатель|, floor)``. Ноль в знаменателе не проходит."""
    if floor <= 0.0 or not math.isfinite(floor):
        raise ValueError("ratio floor must be finite and positive")
    base = np.abs(np.asarray(denominator, dtype=np.float64))
    return np.abs(np.asarray(numerator, dtype=np.float64)) / np.maximum(base, float(floor))


def time_bin_index(time: np.ndarray) -> np.ndarray:
    """Индекс окна времени. Последнее окно замкнуто справа на ``t = 0.1``."""
    values = np.asarray(time, dtype=np.float64)
    if np.any(values < -1e-12) or np.any(values > 0.1 + 1e-12):
        raise ValueError("time binning expects t in [0, 0.1]")
    return np.digitize(values, TIME_EDGES, right=False).astype(np.int64)


def distance_bin_index(distance: np.ndarray) -> np.ndarray:
    values = np.asarray(distance, dtype=np.float64)
    if np.any(values < -1e-12):
        raise ValueError("distance to the interface cannot be negative")
    return np.digitize(values, DISTANCE_EDGES, right=False).astype(np.int64)


def uniform_cell_centers(n_cells: int, x_left: float = 0.0, x_right: float = 1.0) -> np.ndarray:
    if n_cells < 2:
        raise ValueError("n_cells must be at least 2")
    dx = (x_right - x_left) / n_cells
    return x_left + (np.arange(n_cells, dtype=np.float64) + 0.5) * dx


def uniform_times(n_times: int, t_min: float = 0.0, t_final: float = 0.1) -> np.ndarray:
    if n_times < 2:
        raise ValueError("n_times must be at least 2")
    return np.linspace(t_min, t_final, n_times)


def interface_refined_axes(problem: TwoLayerTransient) -> tuple[np.ndarray, np.ndarray]:
    """Сетка 1600 центров плюс шаг ``dx/8`` в полосе ``|x-ξ| < 0.02``.

    Время гуще на ``[0, 0.01]``: 4001 узел до 0.01 и 2000 узлов после.
    Точка стыка в внутреннюю невязку не входит: там отдельно считаются следы.
    """
    base = uniform_cell_centers(1600, problem.x_left, problem.x_right)
    dx = (problem.x_right - problem.x_left) / 1600
    fine_dx = dx / 8.0
    left = problem.interface - 0.02
    right = problem.interface + 0.02
    band = np.arange(left, right + 0.5 * fine_dx, fine_dx, dtype=np.float64)
    x = np.unique(np.concatenate((base, band)))
    x = x[(x > problem.x_left) & (x < problem.x_right)]
    x = x[np.abs(x - problem.interface) > 1e-12]
    early = np.linspace(problem.t_min, 0.01, 4001)
    late = np.linspace(0.01, problem.t_final, 2001)[1:]
    time = np.unique(np.concatenate((early, late)))
    return x, time


def plot_axes(problem: TwoLayerTransient) -> tuple[np.ndarray, np.ndarray]:
    """Координаты карт: стык разрежен плотнее, раннее время тоже."""
    dx = 1.0 / 800.0
    outer_left = np.linspace(problem.x_left + 0.5 * dx, problem.interface - 0.02, 80, endpoint=False)
    outer_right = np.linspace(problem.interface + 0.02, problem.x_right - 0.5 * dx, 80)
    band = np.linspace(problem.interface - 0.02, problem.interface + 0.02, 81)
    band = band[np.abs(band - problem.interface) > 1e-12]
    x = np.unique(np.concatenate((outer_left, band, outer_right)))
    early = np.linspace(0.0, 0.001, 41)
    middle = np.linspace(0.001, 0.01, 41)[1:]
    late = np.linspace(0.01, 0.1, 81)[1:]
    time = np.unique(np.concatenate((early, middle, late)))
    return x, time


@dataclass
class LayerMoments:
    count: int = 0
    sum_abs: float = 0.0
    sum_sq: float = 0.0
    max_abs: float = 0.0
    samples: list[np.ndarray] = field(default_factory=list)

    def add(self, residual: np.ndarray, *, store_samples: bool = True) -> None:
        values = np.asarray(residual, dtype=np.float64).ravel()
        if values.size == 0:
            return
        if not np.isfinite(values).all():
            raise RuntimeError("strong-form residual is not finite")
        absolute = np.abs(values)
        self.count += int(values.size)
        self.sum_abs += float(absolute.sum())
        self.sum_sq += float(np.dot(values, values))
        self.max_abs = max(self.max_abs, float(absolute.max()))
        if store_samples:
            self.samples.append(absolute.astype(np.float32, copy=False))

    def consume(self) -> dict[str, float]:
        summary = moment_summary(self.count, self.sum_abs, self.sum_sq, self.max_abs, self.samples)
        self.samples.clear()
        return summary


def moment_summary(
    count: int,
    sum_abs: float,
    sum_sq: float,
    max_abs: float,
    samples: list[np.ndarray] | None,
) -> dict[str, float]:
    if count <= 0:
        return {"count": 0.0, "rmse": math.nan, "mae": math.nan, "max_abs": math.nan, "p95": math.nan, "p99": math.nan}
    rmse = math.sqrt(sum_sq / count)
    mae = sum_abs / count
    p95 = math.nan
    p99 = math.nan
    if samples:
        absolute = np.concatenate(samples) if len(samples) > 1 else samples[0]
        if absolute.size != count:
            raise RuntimeError("percentile sample count does not match the accumulator")
        p95 = float(np.percentile(absolute, 95))
        p99 = float(np.percentile(absolute, 99))
    return {
        "count": float(count),
        "rmse": float(rmse),
        "mae": float(mae),
        "max_abs": float(max_abs),
        "p95": p95,
        "p99": p99,
    }


@dataclass
class ResidualScan:
    """Потоковая сводка. Полное поле не хранится, перцентили считаются по ``|r|``."""

    interface: float
    layer_names: tuple[str, str] = ("layer_1", "layer_2")
    moments: list[LayerMoments] = field(default_factory=lambda: [LayerMoments(), LayerMoments()])
    t0: list[LayerMoments] = field(default_factory=lambda: [LayerMoments(), LayerMoments()])
    positive: list[LayerMoments] = field(default_factory=lambda: [LayerMoments(), LayerMoments()])
    bin_count: np.ndarray = field(default_factory=lambda: np.zeros((2, len(TIME_LABELS), len(DISTANCE_LABELS)), dtype=np.int64))
    bin_sum_sq: np.ndarray = field(default_factory=lambda: np.zeros((2, len(TIME_LABELS), len(DISTANCE_LABELS)), dtype=np.float64))
    bin_sum_abs: np.ndarray = field(default_factory=lambda: np.zeros((2, len(TIME_LABELS), len(DISTANCE_LABELS)), dtype=np.float64))
    bin_max: np.ndarray = field(default_factory=lambda: np.zeros((2, len(TIME_LABELS), len(DISTANCE_LABELS)), dtype=np.float64))

    def add_layer(self, layer_index: int, residual: np.ndarray, x: np.ndarray, time: np.ndarray) -> None:
        if layer_index not in (0, 1):
            raise ValueError("layer_index must be 0 or 1")
        values = np.asarray(residual, dtype=np.float64)
        x_axis = np.asarray(x, dtype=np.float64).reshape(-1)
        t_axis = np.asarray(time, dtype=np.float64).reshape(-1)
        if values.shape != (t_axis.size, x_axis.size):
            raise ValueError(f"residual shape {values.shape} does not match {(t_axis.size, x_axis.size)}")
        self.moments[layer_index].add(values, store_samples=True)
        zero = np.abs(t_axis) <= 1e-12
        if np.any(zero):
            self.t0[layer_index].add(values[zero], store_samples=False)
        if np.any(~zero):
            self.positive[layer_index].add(values[~zero], store_samples=False)
        t_index = time_bin_index(t_axis)
        d_index = distance_bin_index(np.abs(x_axis - self.interface))
        squared = values * values
        absolute = np.abs(values)
        counts = self.bin_count[layer_index]
        sums = self.bin_sum_sq[layer_index]
        abs_sums = self.bin_sum_abs[layer_index]
        maxima = self.bin_max[layer_index]
        for time_id in range(len(TIME_LABELS)):
            time_mask = t_index == time_id
            if not np.any(time_mask):
                continue
            block_sq = squared[time_mask]
            block_abs = absolute[time_mask]
            for distance_id in range(len(DISTANCE_LABELS)):
                distance_mask = d_index == distance_id
                if not np.any(distance_mask):
                    continue
                chunk_sq = block_sq[:, distance_mask]
                chunk_abs = block_abs[:, distance_mask]
                counts[time_id, distance_id] += int(chunk_sq.size)
                sums[time_id, distance_id] += float(chunk_sq.sum())
                abs_sums[time_id, distance_id] += float(chunk_abs.sum())
                maxima[time_id, distance_id] = max(maxima[time_id, distance_id], float(chunk_abs.max()))

    def tables(self) -> dict[str, object]:
        pooled_p95, pooled_p99 = _percentile_pair([*self.moments[0].samples, *self.moments[1].samples])
        layers = [self.moments[index].consume() for index in (0, 1)]
        t0 = [self.t0[index].consume() for index in (0, 1)]
        positive = [self.positive[index].consume() for index in (0, 1)]
        cells = []
        for time_id, time_label in enumerate(TIME_LABELS):
            for distance_id, distance_label in enumerate(DISTANCE_LABELS):
                count = int(self.bin_count[:, time_id, distance_id].sum())
                sum_sq = float(self.bin_sum_sq[:, time_id, distance_id].sum())
                sum_abs = float(self.bin_sum_abs[:, time_id, distance_id].sum())
                max_abs = float(self.bin_max[:, time_id, distance_id].max()) if count else math.nan
                layer_rows = {}
                for layer_id, name in enumerate(self.layer_names):
                    layer_count = int(self.bin_count[layer_id, time_id, distance_id])
                    layer_rows[name] = _cell_stats(
                        layer_count,
                        float(self.bin_sum_sq[layer_id, time_id, distance_id]),
                        float(self.bin_sum_abs[layer_id, time_id, distance_id]),
                        float(self.bin_max[layer_id, time_id, distance_id]) if layer_count else math.nan,
                    )
                cells.append(
                    {
                        "time": time_label,
                        "distance": distance_label,
                        "time_index": time_id,
                        "distance_index": distance_id,
                        **_cell_stats(count, sum_sq, sum_abs, max_abs),
                        "layers": layer_rows,
                    }
                )
        return {
            "strong_form_rmse": mean_layer_rmse(layers[0]["rmse"], layers[1]["rmse"]),
            "pooled_rmse": _pooled_rmse(layers),
            "mae": _pooled_mae(layers),
            "max_abs": max(layers[0]["max_abs"], layers[1]["max_abs"]),
            "p95": pooled_p95,
            "p99": pooled_p99,
            "layer_1": layers[0],
            "layer_2": layers[1],
            "t0": {
                "strong_form_rmse": mean_layer_rmse(t0[0]["rmse"], t0[1]["rmse"]),
                "layer_1": t0[0],
                "layer_2": t0[1],
            },
            "excluding_t0": {
                "strong_form_rmse": mean_layer_rmse(positive[0]["rmse"], positive[1]["rmse"]),
                "layer_1": positive[0],
                "layer_2": positive[1],
            },
            "time_bins": _marginal(self, axis="time"),
            "distance_bins": _marginal(self, axis="distance"),
            "cells": cells,
        }


def _cell_stats(count: int, sum_sq: float, sum_abs: float, max_abs: float) -> dict[str, float]:
    if count <= 0:
        return {"count": 0.0, "rmse": math.nan, "mae": math.nan, "max_abs": math.nan, "sum_sq": 0.0}
    return {
        "count": float(count),
        "rmse": float(math.sqrt(sum_sq / count)),
        "mae": float(sum_abs / count),
        "max_abs": float(max_abs),
        "sum_sq": float(sum_sq),
    }


def _pooled_rmse(layers: list[dict[str, float]]) -> float:
    count = layers[0]["count"] + layers[1]["count"]
    if count <= 0:
        return math.nan
    sum_sq = (layers[0]["rmse"] ** 2) * layers[0]["count"] + (layers[1]["rmse"] ** 2) * layers[1]["count"]
    return float(math.sqrt(sum_sq / count))


def _pooled_mae(layers: list[dict[str, float]]) -> float:
    count = layers[0]["count"] + layers[1]["count"]
    if count <= 0:
        return math.nan
    return float((layers[0]["mae"] * layers[0]["count"] + layers[1]["mae"] * layers[1]["count"]) / count)


def _percentile_pair(samples: list[np.ndarray]) -> tuple[float, float]:
    if not samples:
        return math.nan, math.nan
    absolute = np.concatenate(samples) if len(samples) > 1 else samples[0]
    if absolute.size == 0:
        return math.nan, math.nan
    return float(np.percentile(absolute, 95)), float(np.percentile(absolute, 99))


def _marginal(scan: ResidualScan, axis: str) -> list[dict[str, float | str]]:
    rows = []
    labels = TIME_LABELS if axis == "time" else DISTANCE_LABELS
    for index, label in enumerate(labels):
        if axis == "time":
            count = int(scan.bin_count[:, index, :].sum())
            sum_sq = float(scan.bin_sum_sq[:, index, :].sum())
            sum_abs = float(scan.bin_sum_abs[:, index, :].sum())
            max_abs = float(scan.bin_max[:, index, :].max()) if count else math.nan
        else:
            count = int(scan.bin_count[:, :, index].sum())
            sum_sq = float(scan.bin_sum_sq[:, :, index].sum())
            sum_abs = float(scan.bin_sum_abs[:, :, index].sum())
            max_abs = float(scan.bin_max[:, :, index].max()) if count else math.nan
        rows.append({"label": label, **_cell_stats(count, sum_sq, sum_abs, max_abs)})
    return rows


def compare_cells(reference_cells: list[dict[str, object]], candidate_cells: list[dict[str, object]]) -> list[dict[str, object]]:
    """Сравнить RMSE по одним и тем же окнам и отнести вклад в сумму квадратов."""
    if len(reference_cells) != len(candidate_cells):
        raise ValueError("cell tables must have the same length")
    rows = []
    excess_total = 0.0
    for reference, candidate in zip(reference_cells, candidate_cells, strict=True):
        if reference["time"] != candidate["time"] or reference["distance"] != candidate["distance"]:
            raise ValueError("cell tables are not aligned")
        ref_sq = float(reference["sum_sq"])
        new_sq = float(candidate["sum_sq"])
        excess = new_sq - ref_sq
        excess_total += excess
        ref_rmse = float(reference["rmse"])
        new_rmse = float(candidate["rmse"])
        ratio = new_rmse / ref_rmse if ref_rmse > 0.0 and math.isfinite(ref_rmse) and math.isfinite(new_rmse) else math.nan
        if not math.isfinite(ratio):
            verdict = "нет точек"
        elif ratio < 0.95:
            verdict = "лучше"
        elif ratio > 1.05:
            verdict = "хуже"
        else:
            verdict = "сопоставимо"
        rows.append(
            {
                "time": reference["time"],
                "distance": reference["distance"],
                "time_index": int(reference["time_index"]),
                "distance_index": int(reference["distance_index"]),
                "rmse_reference": ref_rmse,
                "rmse_candidate": new_rmse,
                "ratio": ratio,
                "sum_sq_reference": ref_sq,
                "sum_sq_candidate": new_sq,
                "excess_sum_sq": excess,
                "verdict": verdict,
            }
        )
    positive = sum(max(float(row["excess_sum_sq"]), 0.0) for row in rows)
    for row in rows:
        excess = float(row["excess_sum_sq"])
        row["share_of_positive_excess"] = excess / positive if excess > 0.0 and positive > 0.0 else 0.0
        row["excess_total"] = excess_total
    return rows


def scan_models(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    x: np.ndarray,
    time: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
) -> dict[str, object]:
    """Посчитать невязку обеих сетей на общих координатах, не держа всё поле."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    x_axis = np.asarray(x, dtype=np.float64).reshape(-1)
    t_axis = np.asarray(time, dtype=np.float64).reshape(-1)
    left = x_axis < problem.interface
    right = x_axis > problem.interface
    if not np.any(left) or not np.any(right):
        raise ValueError("diagnostic grid must contain both layers")
    if np.any(np.abs(x_axis - problem.interface) <= 1e-12):
        raise ValueError("interior residual grid must not include the interface point")
    scan = ResidualScan(interface=float(problem.interface))
    materials = (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )
    pairs = (
        (0, model_layer_1, materials[0], x_axis[left]),
        (1, model_layer_2, materials[1], x_axis[right]),
    )
    for layer_index, model, material, coordinates in pairs:
        model.eval()
        width = int(coordinates.size)
        row_count = max(1, batch_size // max(width, 1))
        for start in range(0, t_axis.size, row_count):
            stop = min(start + row_count, t_axis.size)
            block_t = t_axis[start:stop]
            residual = _residual_block(model, material, coordinates, block_t, device, batch_size)
            scan.add_layer(layer_index, residual, coordinates, block_t)
    summary = scan.tables()
    summary["n_x"] = float(x_axis.size)
    summary["n_t"] = float(t_axis.size)
    summary["n_x_layer_1"] = float(np.count_nonzero(left))
    summary["n_x_layer_2"] = float(np.count_nonzero(right))
    return summary


def residual_field(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    x: np.ndarray,
    time: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Подписанная невязка на сетке карт. Возвращает ``(x, residual_1, residual_2)``."""
    x_axis = np.asarray(x, dtype=np.float64).reshape(-1)
    t_axis = np.asarray(time, dtype=np.float64).reshape(-1)
    left = x_axis < problem.interface
    right = x_axis > problem.interface
    material_1 = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1")
    material_2 = ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2")
    residual_1 = _residual_block(model_layer_1, material_1, x_axis[left], t_axis, device, batch_size)
    residual_2 = _residual_block(model_layer_2, material_2, x_axis[right], t_axis, device, batch_size)
    return x_axis, residual_1, residual_2


def _residual_block(
    model: nn.Module,
    material: ConstantMaterial,
    x: np.ndarray,
    time: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    time_grid, space_grid = np.meshgrid(time, x, indexing="ij")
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


def layer_balance_rows(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    device: torch.device,
    order: int = 8,
) -> list[dict[str, float]]:
    """Локальный и глобальный баланс на заданных интервалах.

    ``storage`` — ``E(t_b) - E(t_a)``. ``flow`` слоя 1 — ``∫[q(ξ) - q(0)] dt``,
    слоя 2 — ``∫[q(1) - q(ξ)] dt``, оба потока взяты у сети своего слоя.
    Глобальный поток — ``∫[q_2(1) - q_1(0)] dt``. Сырой дисбаланс равен
    запасу минус этот интеграл. При разрыве потока на стыке

    ``global_raw = layer_1_raw + layer_2_raw + ∫[q_1(ξ) - q_2(ξ)] dt``.
    """
    nodes, weights = gauss_legendre(order, dtype=torch.float32, device=device)
    rows = []
    for t_a, t_b in ENERGY_INTERVALS:
        statement = global_energy_statement(model_layer_1, model_layer_2, problem, t_a, t_b, nodes, weights)
        layer_1 = _segment_statement(model_layer_1, problem, 0, t_a, t_b, nodes, weights, device)
        layer_2 = _segment_statement(model_layer_2, problem, 1, t_a, t_b, nodes, weights, device)
        interface_gap = float(statement["interface_flux_integral"].detach())
        global_raw = float(statement["raw"].detach())
        summed = float(layer_1["raw"] + layer_2["raw"] + interface_gap)
        rows.append(
            {
                "t_a": t_a,
                "t_b": t_b,
                "quadrature_order": float(order),
                "global_storage": float(statement["storage"].detach()),
                "global_boundary_flow": float(statement["boundary_flow"].detach()),
                "global_raw": global_raw,
                "layer_1_storage": layer_1["storage"],
                "layer_1_flow": layer_1["flow"],
                "layer_1_raw": layer_1["raw"],
                "layer_2_storage": layer_2["storage"],
                "layer_2_flow": layer_2["flow"],
                "layer_2_raw": layer_2["raw"],
                "interface_flux_integral": interface_gap,
                "identity_gap": global_raw - summed,
                "flux_sign": 1.0,
            }
        )
    return rows


def _segment_statement(
    model: nn.Module,
    problem: TwoLayerTransient,
    layer_index: int,
    t_a: float,
    t_b: float,
    nodes: Tensor,
    weights: Tensor,
    device: torch.device,
) -> dict[str, float]:
    dtype = nodes.dtype
    if layer_index == 0:
        x_a = problem.x_left
        x_b = problem.interface
    else:
        x_a = problem.interface
        x_b = problem.x_right
    statement = energy_statement(
        model,
        torch.full((1, 1), x_a, device=device, dtype=dtype),
        torch.full((1, 1), x_b, device=device, dtype=dtype),
        torch.full((1, 1), t_a, device=device, dtype=dtype),
        torch.full((1, 1), t_b, device=device, dtype=dtype),
        material_for_layer(problem, layer_index),
        nodes,
        weights,
    )
    return {
        "storage": float(statement["storage"].detach()),
        "flow": float(statement["flow"].detach()),
        "raw": float(statement["raw"].detach()),
    }


def interface_coupling(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    time: np.ndarray,
    device: torch.device,
) -> dict[str, object]:
    """Скачки температуры и потока в координате стыка, без относительной нормы потока."""
    t_axis = np.asarray(time, dtype=np.float64).reshape(-1)
    x = torch.full((t_axis.size, 1), problem.interface, dtype=torch.float32, device=device, requires_grad=True)
    t = torch.tensor(t_axis.reshape(-1, 1), dtype=torch.float32, device=device)
    model_layer_1.eval()
    model_layer_2.eval()
    temperature_1 = model_layer_1(x, t)
    temperature_2 = model_layer_2(x, t)
    flux_1 = problem.conductivity_1 * partial(temperature_1, x)
    flux_2 = problem.conductivity_2 * partial(temperature_2, x)
    series = {
        "t": t_axis,
        "temperature_1": temperature_1.detach().cpu().numpy().reshape(-1),
        "temperature_2": temperature_2.detach().cpu().numpy().reshape(-1),
        "flux_1": flux_1.detach().cpu().numpy().reshape(-1),
        "flux_2": flux_2.detach().cpu().numpy().reshape(-1),
    }
    jump_t = series["temperature_1"] - series["temperature_2"]
    jump_q = series["flux_1"] - series["flux_2"]
    scale = max(float(np.max(np.abs(series["flux_1"]))), float(np.max(np.abs(series["flux_2"]))), 1e-12)
    summary = {
        "n_t": float(t_axis.size),
        "temperature_jump_max": _max_abs(jump_t),
        "temperature_jump_rmse": _rmse(jump_t),
        "temperature_jump_mean_abs": _mean_abs(jump_t),
        "flux_mismatch_max": _max_abs(jump_q),
        "flux_mismatch_rmse": _rmse(jump_q),
        "flux_mismatch_mean_abs": _mean_abs(jump_q),
        "flux_scale": scale,
        "early": _window_coupling(t_axis, jump_t, jump_q, 0.0, 0.01, False),
        "very_early": _window_coupling(t_axis, jump_t, jump_q, 0.0, 0.001, True),
        "late": _window_coupling(t_axis, jump_t, jump_q, 0.02, 0.1, True),
    }
    return {"summary": summary, "series": series}


def _window_coupling(
    time: np.ndarray,
    temperature_jump: np.ndarray,
    flux_jump: np.ndarray,
    start: float,
    stop: float,
    right_closed: bool,
) -> dict[str, float]:
    if right_closed:
        mask = (time >= start) & (time <= stop)
    else:
        mask = (time >= start) & (time < stop)
    return {
        "count": float(np.count_nonzero(mask)),
        "temperature_jump_max": _max_abs(temperature_jump[mask]),
        "temperature_jump_rmse": _rmse(temperature_jump[mask]),
        "temperature_jump_mean_abs": _mean_abs(temperature_jump[mask]),
        "flux_mismatch_max": _max_abs(flux_jump[mask]),
        "flux_mismatch_rmse": _rmse(flux_jump[mask]),
        "flux_mismatch_mean_abs": _mean_abs(flux_jump[mask]),
    }


def channel_output_gradients(
    layer: nn.Module,
    x_min: float,
    x_max: float,
    problem: TwoLayerTransient,
    device: torch.device,
) -> dict[str, float]:
    """``∂T/∂τ`` при независимых каналах и ``∂N/∂τ = (∂T/∂τ) / t`` при ``t > 0``.

    Множитель жёсткого условия обнуляет ``∂T/∂τ`` при ``t = 0``, даже если
    сеть от канала зависит. Поэтому рядом приводится градиент самой сети.
    """
    if not hasattr(layer, "forward_channels"):
        raise TypeError("channel gradients require a multichannel layer")
    x_axis = torch.linspace(x_min, x_max, 18, device=device)[1:-1]
    early = torch.logspace(-6, -2, 12, device=device)
    late = torch.tensor([0.02, 0.05, problem.t_final], device=device, dtype=early.dtype)
    time_axis = torch.unique(torch.cat((torch.zeros(1, device=device), early, late))).sort().values
    time_grid, space_grid = torch.meshgrid(time_axis, x_axis, indexing="ij")
    x = space_grid.reshape(-1, 1)
    t = time_grid.reshape(-1, 1)
    tau_linear = layer.linear_map.tau(t).detach().requires_grad_(True)
    tau_log = layer.log_map.tau(t).detach().requires_grad_(True)
    temperature = layer.forward_channels(x.detach(), t.detach(), tau_linear, tau_log)
    grad_linear = partial(temperature, tau_linear).detach().reshape(time_axis.numel(), -1)
    grad_log = partial(temperature, tau_log).detach().reshape(time_axis.numel(), -1)
    t_rows = time_axis.detach().reshape(-1, 1)
    positive = (t_rows > 0).reshape(-1)
    scale = t_rows[positive].reshape(-1, 1)
    network_linear = grad_linear[positive] / scale
    network_log = grad_log[positive] / scale
    zero = torch.abs(t_rows).reshape(-1) <= 1e-12
    return {
        "mean_abs_dT_d_tau_linear": float(grad_linear.abs().mean()),
        "mean_abs_dT_d_tau_log": float(grad_log.abs().mean()),
        "max_abs_dT_d_tau_linear": float(grad_linear.abs().max()),
        "max_abs_dT_d_tau_log": float(grad_log.abs().max()),
        "mean_abs_dT_d_tau_linear_at_0": float(grad_linear[zero.reshape(-1)].abs().mean()) if bool(zero.any()) else math.nan,
        "mean_abs_dT_d_tau_log_at_0": float(grad_log[zero.reshape(-1)].abs().mean()) if bool(zero.any()) else math.nan,
        "mean_abs_dN_d_tau_linear": float(network_linear.abs().mean()),
        "mean_abs_dN_d_tau_log": float(network_log.abs().mean()),
        "max_abs_dN_d_tau_linear": float(network_linear.abs().max()),
        "max_abs_dN_d_tau_log": float(network_log.abs().max()),
    }


def parameter_gradient_norms(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    loss: Tensor,
) -> dict[str, float]:
    """Один обратный проход. Шага оптимизатора нет."""
    parameters = [parameter for parameter in list(model_layer_1.parameters()) + list(model_layer_2.parameters()) if parameter.requires_grad]
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad = None
    loss.backward()
    layer_1 = _parameter_norm(model_layer_1)
    layer_2 = _parameter_norm(model_layer_2)
    total = math.sqrt(layer_1 * layer_1 + layer_2 * layer_2)
    finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in parameters)
    for parameter in parameters:
        parameter.grad = None
    return {
        "total": total,
        "layer_1": layer_1,
        "layer_2": layer_2,
        "finite": float(finite),
    }


def _parameter_norm(model: nn.Module) -> float:
    square = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        square += float(parameter.grad.detach().square().sum())
    return math.sqrt(square)


def history_gradient_report(path_arrays: dict[str, np.ndarray]) -> dict[str, object]:
    """Динамика уже записанного обучения. Новых шагов оптимизатора нет."""
    norms = np.asarray(path_arrays["parameter_grad_norm"], dtype=np.float64)
    stages = np.asarray(path_arrays["stage"]).astype(str)
    if norms.shape[0] != stages.shape[0]:
        raise RuntimeError("gradient history and stage history have different lengths")
    adam = stages == "adam"
    report: dict[str, object] = {
        "steps": float(norms.size),
        "max_grad_norm": float(np.max(norms)),
        "median_grad_norm": float(np.median(norms)),
        "fraction_above_clip": float(np.mean(norms > 1.0)),
        "adam_steps": float(np.count_nonzero(adam)),
        "adam_fraction_above_clip": float(np.mean(norms[adam] > 1.0)) if np.any(adam) else math.nan,
        "adam_max_grad_norm": float(np.max(norms[adam])) if np.any(adam) else math.nan,
        "lbfgs_steps": float(np.count_nonzero(~adam)),
        "loss_start": float(path_arrays["total"][0]),
        "loss_end": float(path_arrays["total"][-1]),
        "loss_min": float(np.min(path_arrays["total"])),
        "physics_1_end": float(path_arrays["physics_1"][-1]),
        "physics_2_end": float(path_arrays["physics_2"][-1]),
    }
    for name in ("physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux"):
        key = f"grad_norm_{name}"
        if key in path_arrays:
            values = np.asarray(path_arrays[key], dtype=np.float64)
            report[f"{key}_max"] = float(np.max(values))
            report[f"{key}_median"] = float(np.median(values))
    return report


def _rmse(values: np.ndarray) -> float:
    if values.size == 0 or not np.isfinite(values).all():
        return math.nan
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))


def _max_abs(values: np.ndarray) -> float:
    if values.size == 0 or not np.isfinite(values).all():
        return math.nan
    return float(np.max(np.abs(values)))


def _mean_abs(values: np.ndarray) -> float:
    if values.size == 0 or not np.isfinite(values).all():
        return math.nan
    return float(np.mean(np.abs(values)))
