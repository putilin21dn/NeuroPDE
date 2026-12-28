"""Метрики и правила эксперимента 4.10.

Сетка конечных разностей сюда не передаётся: полевой счёт остаётся в
скрипте эксперимента. Локальная strong-form RMSE — полусумма RMSE слоёв,
как в E4.8 и E4.9.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.local_band import CONTROL_BAND, TARGET_BAND, LocalBand
from thermal_protection.evaluation.residual_localization import (
    DISTANCE_LABELS,
    TIME_LABELS,
    mean_layer_rmse,
    scan_models,
)
from thermal_protection.physics.multilayer import TwoLayerTransient

TARGET_CELL = (TIME_LABELS[1], DISTANCE_LABELS[0])
CONTROL_CELL = (TIME_LABELS[4], DISTANCE_LABELS[0])
L2_TOLERANCE = 1.05
LATE_TOLERANCE = 1.05
INTERFACE_TOLERANCE = 1.05
EARLY_FLUX_TOLERANCE = 1.01


def held_out_axes(
    problem: TwoLayerTransient,
    band: LocalBand,
    n_space: int = 32,
    n_time: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Сетка оценки внутри области. Она не совпадает с обучающей выборкой."""
    if n_space < 2 or n_time < 2:
        raise ValueError("held-out grid needs at least 2 points along each axis")
    gap = 1e-6
    xi = float(problem.interface)
    distance = float(band.distance)
    left = np.linspace(xi - distance * (1.0 - gap), xi - distance * gap, n_space)
    right = np.linspace(xi + distance * gap, xi + distance * (1.0 - gap), n_space)
    if np.any(left >= xi) or np.any(right <= xi):
        raise RuntimeError("held-out grid crossed the interface")
    time = np.linspace(band.t_start, band.t_stop, n_time, endpoint=False)
    if np.any(time < band.t_start) or np.any(time >= band.t_stop):
        raise RuntimeError("held-out time left the half-open window")
    return np.concatenate((left, right)), time


def held_out_strong_form(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    band: LocalBand,
    device: torch.device,
) -> float:
    """Полусумма RMSE слоёв на отдельной сетке этой области."""
    x_axis, time_axis = held_out_axes(problem, band)
    summary = scan_models(model_layer_1, model_layer_2, problem, x_axis, time_axis, device)
    value = float(summary["strong_form_rmse"])
    if not math.isfinite(value):
        raise RuntimeError(f"held-out strong-form RMSE is not finite for {band.name}")
    return value


def region_stats(summary: dict[str, object], time_label: str, distance_label: str) -> dict[str, float]:
    """Окно E4.9: pooled RMSE и strong-form как полусумма слоёв."""
    cells = summary["cells"]
    if not isinstance(cells, list):
        raise TypeError("residual summary has no cell table")
    for cell in cells:
        if cell["time"] == time_label and cell["distance"] == distance_label:
            layer_1 = float(cell["layers"]["layer_1"]["rmse"])
            layer_2 = float(cell["layers"]["layer_2"]["rmse"])
            return {
                "pooled_rmse": float(cell["rmse"]),
                "strong_form_rmse": mean_layer_rmse(layer_1, layer_2),
                "layer_1_rmse": layer_1,
                "layer_2_rmse": layer_2,
                "count": float(cell["count"]),
                "sum_sq": float(cell["sum_sq"]),
            }
    raise KeyError(f"cell {time_label} / {distance_label} is missing")


def is_promising(
    local_before: float,
    local_after: float,
    relative_l2_before: float,
    relative_l2_after: float,
    finite: bool,
) -> bool:
    """Короткий прогон перспективен, если локальная невязка упала, а L2 не выросла больше чем на 5%."""
    values = (local_before, local_after, relative_l2_before, relative_l2_after)
    if not finite or not all(math.isfinite(value) for value in values):
        return False
    if local_before <= 0.0 or relative_l2_before <= 0.0:
        raise ValueError("baseline metrics must be positive")
    return bool(local_after < local_before and relative_l2_after <= relative_l2_before * L2_TOLERANCE)


def choose_diagnostic(rows: list[dict[str, object]]) -> dict[str, object]:
    """Выбрать коэффициент. Полный бюджет только если есть перспективный короткий прогон."""
    if not rows:
        raise ValueError("diagnostic rows are empty")
    finite = [row for row in rows if bool(row["finite"])]
    if not finite:
        raise RuntimeError("every diagnostic run failed the finite check")
    promising = [row for row in finite if bool(row["promising"])]
    pool = promising if promising else finite
    selected = sorted(pool, key=lambda row: (float(row["target_rmse_after"]), float(row["alpha"])))[0]
    return {
        "alpha": float(selected["alpha"]),
        "lambda_local": float(selected["lambda_local"]),
        "full_budget": bool(promising),
        "reason": "promising" if promising else "not_promising",
        "target_rmse_after": float(selected["target_rmse_after"]),
    }


def assess_outcome(
    baseline_local: float,
    trained_local: float,
    control_local: float,
    baseline_l2: float,
    trained_l2: float,
    baseline_flux: float,
    trained_flux: float,
    baseline_late: float,
    trained_late: float,
    baseline_jump: float,
    trained_jump: float,
    baseline_mismatch: float,
    trained_mismatch: float,
) -> dict[str, object]:
    """Критерии успеха B против A и отличие целевой области от контрольной."""
    values = (
        baseline_local,
        trained_local,
        control_local,
        baseline_l2,
        trained_l2,
        baseline_flux,
        trained_flux,
        baseline_late,
        trained_late,
        baseline_jump,
        trained_jump,
        baseline_mismatch,
        trained_mismatch,
    )
    if not all(math.isfinite(value) for value in values):
        return {"success": False, "recommendation": "non_finite", "specificity": "non_finite"}
    if baseline_local <= 0.0 or baseline_l2 <= 0.0:
        raise ValueError("baseline local RMSE and relative L2 must be positive")
    local_decreased = trained_local < baseline_local
    l2_ratio = trained_l2 / baseline_l2
    flux_ratio = trained_flux / baseline_flux if baseline_flux > 0.0 else math.inf
    late_ratio = trained_late / baseline_late if baseline_late > 0.0 else math.inf
    jump_ratio = trained_jump / baseline_jump if baseline_jump > 0.0 else math.inf
    mismatch_ratio = trained_mismatch / baseline_mismatch if baseline_mismatch > 0.0 else math.inf
    l2_ok = l2_ratio <= L2_TOLERANCE
    flux_ok = flux_ratio <= EARLY_FLUX_TOLERANCE
    late_ok = late_ratio <= LATE_TOLERANCE
    jump_ok = jump_ratio <= INTERFACE_TOLERANCE
    mismatch_ok = mismatch_ratio <= INTERFACE_TOLERANCE
    success = bool(local_decreased and l2_ok and flux_ok and late_ok and jump_ok and mismatch_ok)
    specificity = _specificity(baseline_local, trained_local, control_local)
    if success and specificity == "target_stronger":
        recommendation = "success_specific"
    elif success:
        recommendation = "success_not_specific"
    elif local_decreased and not (l2_ok and flux_ok and late_ok and jump_ok and mismatch_ok):
        recommendation = "conflict"
    else:
        recommendation = "no_gain"
    return {
        "local_decreased": local_decreased,
        "relative_l2_ratio": l2_ratio,
        "relative_l2_within_5pct": l2_ok,
        "early_flux_ratio": flux_ratio,
        "early_flux_ok": flux_ok,
        "late_l2_ratio": late_ratio,
        "late_l2_ok": late_ok,
        "temperature_jump_ratio": jump_ratio,
        "temperature_jump_ok": jump_ok,
        "flux_mismatch_ratio": mismatch_ratio,
        "flux_mismatch_ok": mismatch_ok,
        "target_relative_drop": (baseline_local - trained_local) / baseline_local,
        "control_relative_drop": (baseline_local - control_local) / baseline_local,
        "specificity": specificity,
        "success": success,
        "recommendation": recommendation,
    }


def _specificity(baseline_local: float, trained_local: float, control_local: float) -> str:
    drop_target = (baseline_local - trained_local) / baseline_local
    drop_control = (baseline_local - control_local) / baseline_local
    if drop_target > 0.02 and drop_control > 0.02:
        scale = max(drop_target, drop_control)
        if abs(drop_target - drop_control) <= 0.5 * scale:
            return "both_similar"
    if drop_target > drop_control + 0.02:
        return "target_stronger"
    if drop_control > drop_target + 0.02:
        return "control_stronger"
    return "neither_moves"


def default_bands() -> tuple[LocalBand, LocalBand]:
    return TARGET_BAND, CONTROL_BAND
