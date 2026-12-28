"""Отбор эксперимента 4.5, зафиксированный до просмотра полных прогонов.

Короткий отбор сравнивает интегральную постановку и три гибрида между
собой на одном бюджете. Опора отношений — полная оценка checkpoint
эксперимента 4.3 B, который в этом эксперименте не переобучается.
Пороги короткого отбора шире полного сравнения: в эксперименте 4.3
короткий прогон той же архитектуры отставал от полного примерно в 15 раз
по относительной L2 и примерно в 4 раза по невязке. Эти множители взяты
отсюда и здесь не подстраиваются.

Счёт не включает интегральный остаток. Малый weak-form residual сам по
себе не является основанием выбрать вариант.
"""

from __future__ import annotations

import math

SCORE_KEYS = (
    "relative_l2",
    "flux_rmse_0_01",
    "mean_residual_rmse",
    "late_relative_l2",
    "flux_mismatch_over_scale",
    "temperature_jump_max",
    "global_energy_error",
)

REFERENCE_FLOOR = 1e-8
SCREEN_L2_FACTOR = 20.0
SCREEN_LATE_FACTOR = 20.0
SCREEN_RESIDUAL_FACTOR = 5.0
SCREEN_FLUX_FACTOR = 8.0
SCREEN_INTERFACE_FACTOR = 20.0
SCREEN_ENERGY_FACTOR = 20.0
SCREEN_INITIAL_MAX = 1e-4

FULL_L2_FACTOR = 1.5
FULL_LATE_FACTOR = 1.5
FULL_FLUX_FACTOR = 1.0
FULL_RESIDUAL_FACTOR = 1.0
FULL_INTERFACE_FACTOR = 1.5
FULL_ENERGY_FACTOR = 1.0
FULL_INITIAL_MAX = 1e-5

QUADRATURE_ORDERS = (4, 8, 16)
QUADRATURE_MEAN_TOLERANCE = 1e-2
QUADRATURE_MAX_TOLERANCE = 2e-2
ANALYTIC_QUADRATURE_TOLERANCE = 1e-4


def choose_quadrature_order(study: dict[str, object]) -> int:
    """Наименьший порядок, который на замороженной модели близок к порядку 16.

    Близость проверяется по среднему и по максимальному удельному остатку,
    плюс по аналитической ошибке квадратуры. Если ни 4, ни 8 не проходят,
    остаётся 16. Порядок не снижается ради скорости после этой проверки.
    """
    model = study["model"]
    analytic = study["analytic"]
    if not isinstance(model, dict) or not isinstance(analytic, dict):
        raise ValueError("quadrature study must contain model and analytic sections")
    reference = model["16"]
    if not isinstance(reference, dict):
        raise ValueError("order 16 is required")
    reference_mean = float(reference["mean_abs"])
    reference_max = float(reference["max_abs"])
    for order in QUADRATURE_ORDERS:
        observed = model[str(order)]
        analytic_order = analytic[str(order)]
        if not isinstance(observed, dict) or not isinstance(analytic_order, dict):
            raise ValueError(f"quadrature study is missing order {order}")
        mean_gap = _relative_gap(float(observed["mean_abs"]), reference_mean)
        max_gap = _relative_gap(float(observed["max_abs"]), reference_max)
        analytic_error = float(analytic_order["max_abs_error"])
        if (
            mean_gap <= QUADRATURE_MEAN_TOLERANCE
            and max_gap <= QUADRATURE_MAX_TOLERANCE
            and analytic_error <= ANALYTIC_QUADRATURE_TOLERANCE
        ):
            return int(order)
    return 16


def composite_score(row: dict[str, float], reference: dict[str, float]) -> float:
    return sum(_ratio(row[key], reference[key]) for key in SCORE_KEYS)


def passes_screen_gates(row: dict[str, float], reference: dict[str, float]) -> bool:
    if not _finite_nonnegative(row):
        return False
    if float(row["initial_condition_max"]) > SCREEN_INITIAL_MAX:
        return False
    checks = (
        ("relative_l2", SCREEN_L2_FACTOR),
        ("late_relative_l2", SCREEN_LATE_FACTOR),
        ("mean_residual_rmse", SCREEN_RESIDUAL_FACTOR),
        ("flux_rmse_0_01", SCREEN_FLUX_FACTOR),
        ("temperature_jump_max", SCREEN_INTERFACE_FACTOR),
        ("flux_mismatch_over_scale", SCREEN_INTERFACE_FACTOR),
        ("global_energy_error", SCREEN_ENERGY_FACTOR),
    )
    for key, factor in checks:
        if float(row[key]) > factor * max(float(reference[key]), REFERENCE_FLOOR):
            return False
    return True


def acceptance_flags(row: dict[str, float], baseline: dict[str, float]) -> dict[str, bool]:
    """Полный прогон против checkpoint 4.3 B, а не против короткого отбора."""
    flags = {
        "initial_condition_held": float(row["initial_condition_max"]) <= FULL_INITIAL_MAX,
        "temperature_not_worse_than_1_5x": float(row["relative_l2"])
        <= FULL_L2_FACTOR * float(baseline["relative_l2"]),
        "late_not_worse_than_1_5x": float(row["late_relative_l2"])
        <= FULL_LATE_FACTOR * float(baseline["late_relative_l2"]),
        "early_flux_not_worse": float(row["flux_rmse_0_01"])
        <= FULL_FLUX_FACTOR * float(baseline["flux_rmse_0_01"]),
        "strong_residual_not_worse": float(row["mean_residual_rmse"])
        <= FULL_RESIDUAL_FACTOR * float(baseline["mean_residual_rmse"]),
        "temperature_jump_not_worse_than_1_5x": float(row["temperature_jump_max"])
        <= FULL_INTERFACE_FACTOR * float(baseline["temperature_jump_max"]),
        "flux_mismatch_not_worse_than_1_5x": float(row["flux_mismatch_over_scale"])
        <= FULL_INTERFACE_FACTOR * float(baseline["flux_mismatch_over_scale"]),
        "global_energy_not_worse": float(row["global_energy_error"])
        <= FULL_ENERGY_FACTOR * max(float(baseline["global_energy_error"]), REFERENCE_FLOOR),
        "strong_residual_improved": float(row["mean_residual_rmse"]) < float(baseline["mean_residual_rmse"]),
        "early_flux_improved": float(row["flux_rmse_0_01"]) < float(baseline["flux_rmse_0_01"]),
        "global_energy_improved": float(row["global_energy_error"]) < float(baseline["global_energy_error"]),
    }
    flags["physical_improvement_without_field_damage"] = bool(
        flags["strong_residual_improved"]
        and flags["temperature_not_worse_than_1_5x"]
        and flags["late_not_worse_than_1_5x"]
        and flags["temperature_jump_not_worse_than_1_5x"]
        and flags["flux_mismatch_not_worse_than_1_5x"]
        and flags["initial_condition_held"]
    )
    return flags


def score_screen(rows: list[dict[str, object]], reference: dict[str, float]) -> list[dict[str, object]]:
    scored: list[dict[str, object]] = []
    for row in rows:
        metrics = _metric_view(row)
        item = dict(row)
        finite = _finite_nonnegative(metrics) and math.isfinite(float(row["initial_condition_max"]))
        item["finite"] = finite
        if finite:
            item["score"] = composite_score(metrics, reference)
            gate_row = dict(metrics)
            gate_row["initial_condition_max"] = float(row["initial_condition_max"])
            item["passes_gates"] = passes_screen_gates(gate_row, reference)
        else:
            item["score"] = None
            item["passes_gates"] = False
        scored.append(item)
    return scored


def select_full_runs(scored: list[dict[str, object]]) -> list[dict[str, object]]:
    """Не больше двух вариантов.

    Если пороги кого-то пропускают, вторая конфигурация по возможности
    берётся из другой семьи среди прошедших. Если не проходит никто,
    берутся два меньших счёта и это помечается как запасной выбор.
    """
    candidates = [row for row in scored if bool(row.get("finite", False)) and row.get("score") is not None]
    passing = [row for row in candidates if row["passes_gates"]]
    used_fallback = not bool(passing)
    pool = candidates if used_fallback else passing
    ordered = sorted(pool, key=lambda row: (float(row["score"]), str(row["name"])))
    if not ordered:
        return []
    if used_fallback:
        chosen = ordered[:2]
    else:
        chosen = [ordered[0]]
        if len(ordered) > 1:
            other_family = [row for row in ordered[1:] if row["family"] != ordered[0]["family"]]
            chosen.append(other_family[0] if other_family else ordered[1])
    selected = []
    for row in chosen:
        item = dict(row)
        item["used_fallback_without_gates"] = used_fallback
        selected.append(item)
    if len(selected) > 2:
        raise RuntimeError("full selection produced more than two runs")
    return selected


def _metric_view(row: dict[str, object]) -> dict[str, float]:
    return {key: float(row[key]) for key in SCORE_KEYS}


def _finite_nonnegative(row: dict[str, float]) -> bool:
    for key in SCORE_KEYS:
        value = float(row[key])
        if not math.isfinite(value) or value < 0.0:
            return False
    return True


def _ratio(value: float, reference: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("metric must be non-negative and finite")
    if not math.isfinite(reference) or reference < 0.0:
        raise ValueError("reference metric must be non-negative and finite")
    return float(value) / max(float(reference), REFERENCE_FLOOR)


def _relative_gap(value: float, reference: float) -> float:
    if not math.isfinite(value) or not math.isfinite(reference):
        raise ValueError("quadrature statistics must be finite")
    return abs(value - reference) / max(abs(reference), REFERENCE_FLOOR)
