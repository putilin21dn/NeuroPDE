"""Отбор эксперимента 4.3, зафиксированный до прогонов.

Короткий отбор сравнивает архитектуры с коротким вариантом A на том же числе
шагов. Семь отношений к A: поток на ``[0, 0.001]``, поток на ``[0, 0.01]``,
полевая относительная L2, средняя невязка, поздняя L2, рассогласование
потоков и ошибка начального потока. Меньшая сумма лучше.

Порог начального потока 0.05 взят из эксперимента 4.2 и здесь не
подстраивается. Он проверяет, что жёсткое условие действительно удержало
поток в нуле, а не качество последующего роста: рост входит в два оконных
RMSE. В полное обучение идут не больше двух конфигураций. Вариант A туда
не попадает: его полная оценка берётся из checkpoint эксперимента 4.
"""

from __future__ import annotations

import math

SCORE_KEYS = (
    "flux_rmse_0_001",
    "flux_rmse_0_01",
    "relative_l2",
    "mean_residual_rmse",
    "late_relative_l2",
    "flux_mismatch_over_scale",
    "initial_flux_error",
)

ACCEPT_INITIAL_FLUX = 5e-2
GATE_RELATIVE_L2_FACTOR = 2.0
GATE_RESIDUAL_FACTOR = 2.0
GATE_LATE_FACTOR = 1.5
GATE_FLUX_MISMATCH_FACTOR = 1.5

FULL_RELATIVE_L2 = 1e-2
FULL_FLUX_MISMATCH = 1e-2
FULL_TEMPERATURE_JUMP = 1e-2
FULL_LATE_FACTOR = 1.5
FULL_RESIDUAL_FACTOR = 1.0


def composite_score(row: dict[str, float], reference: dict[str, float]) -> float:
    return sum(_ratio(row[key], reference[key], key) for key in SCORE_KEYS)


def passes_screen_gates(row: dict[str, float], reference: dict[str, float]) -> bool:
    if not _finite_nonnegative(row):
        return False
    if float(row["relative_l2"]) > GATE_RELATIVE_L2_FACTOR * float(reference["relative_l2"]):
        return False
    if float(row["mean_residual_rmse"]) > GATE_RESIDUAL_FACTOR * float(reference["mean_residual_rmse"]):
        return False
    if float(row["late_relative_l2"]) > GATE_LATE_FACTOR * float(reference["late_relative_l2"]):
        return False
    if float(row["flux_mismatch_over_scale"]) > GATE_FLUX_MISMATCH_FACTOR * float(reference["flux_mismatch_over_scale"]):
        return False
    if float(row["initial_flux_error"]) > ACCEPT_INITIAL_FLUX:
        return False
    return True


def acceptance_flags(row: dict[str, float], baseline: dict[str, float]) -> dict[str, bool]:
    """Ориентиры полного прогона относительно checkpoint, не короткого отбора."""
    return {
        "relative_l2_below_1e-2": float(row["relative_l2"]) < FULL_RELATIVE_L2,
        "flux_mismatch_over_scale_below_1e-2": float(row["flux_mismatch_over_scale"]) < FULL_FLUX_MISMATCH,
        "temperature_jump_below_1e-2": float(row["temperature_jump_max"]) < FULL_TEMPERATURE_JUMP,
        "initial_flux_close_to_fd": float(row["initial_flux_error"]) <= ACCEPT_INITIAL_FLUX,
        "early_flux_not_worse_than_baseline": float(row["flux_rmse_0_01"]) <= float(baseline["flux_rmse_0_01"]),
        "residual_not_worse_than_baseline": float(row["mean_residual_rmse"])
        <= FULL_RESIDUAL_FACTOR * float(baseline["mean_residual_rmse"]),
        "late_not_worse_than_1_5x": float(row["late_relative_l2"])
        <= FULL_LATE_FACTOR * float(baseline["late_relative_l2"]),
    }


def score_screen(rows: list[dict[str, object]], reference: dict[str, float]) -> list[dict[str, object]]:
    scored: list[dict[str, object]] = []
    for row in rows:
        metrics = _metric_view(row)
        item = dict(row)
        finite = _finite_nonnegative(metrics)
        item["finite"] = finite
        if finite and str(row.get("family")) != "baseline":
            item["score"] = composite_score(metrics, reference)
            item["passes_gates"] = passes_screen_gates(metrics, reference)
        elif finite and str(row.get("family")) == "baseline":
            item["score"] = composite_score(metrics, reference)
            item["passes_gates"] = False
        else:
            item["score"] = None
            item["passes_gates"] = False
        scored.append(item)
    return scored


def select_full_runs(scored: list[dict[str, object]]) -> list[dict[str, object]]:
    """Не больше двух архитектур. Вторая по возможности из другого семейства.

    Если пороги никого не пропустили, берутся два меньших счёта и это
    помечается. Несошедшиеся прогоны в отбор не входят, но из таблицы
    не вычёркиваются: сюда они просто не передаются как конечные.
    """
    candidates = [
        row
        for row in scored
        if str(row.get("family")) != "baseline" and bool(row.get("finite", False)) and row.get("score") is not None
    ]
    passing = [row for row in candidates if row["passes_gates"]]
    pool = passing if passing else candidates
    ordered = sorted(pool, key=lambda row: (float(row["score"]), str(row["name"])))
    if not ordered:
        return []
    first = dict(ordered[0])
    first["used_fallback_without_gates"] = not bool(passing)
    selected = [first]
    if len(ordered) == 1:
        return selected
    other_family = [row for row in ordered[1:] if row["family"] != first["family"]]
    second_source = other_family[0] if other_family else ordered[1]
    second = dict(second_source)
    second["used_fallback_without_gates"] = not bool(passing)
    selected.append(second)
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


def _ratio(value: float, reference: float, key: str) -> float:
    if not math.isfinite(reference) or reference <= 0.0:
        raise ValueError(f"reference for {key} must be positive and finite")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"metric {key} must be non-negative and finite")
    return float(value) / float(reference)
