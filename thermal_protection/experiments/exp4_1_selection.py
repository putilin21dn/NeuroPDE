"""Правила отбора эксперимента 4.1, зафиксированные до просмотра прогонов.

Меньше — лучше. Шесть отношений к опорному прогону входят в сумму с равным
весом: ранний поток, начальный поток, поле, средняя невязка, позднее поле,
рассогласование потока на всей сетке. Улучшение одной только начальной
производной не выигрывает, если поле, невязка или поздний участок портятся
сильнее, чем позволяют пороги.
"""

from __future__ import annotations

import math

SCORE_KEYS = (
    "early_flux_rmse",
    "initial_flux_error",
    "relative_l2",
    "mean_residual_rmse",
    "late_relative_l2",
    "flux_mismatch_over_scale",
)

GUIDE_RELATIVE_L2 = 1e-2
GUIDE_FLUX_MISMATCH = 1e-2
GUIDE_TEMPERATURE_JUMP = 1e-2
GUIDE_INITIAL_FLUX_REDUCTION = 2.0
GUIDE_RESIDUAL_MAX_FACTOR = 2.0
GUIDE_LATE_MAX_FACTOR = 1.5
GATE_RELATIVE_L2_FACTOR = 2.0
GATE_RESIDUAL_FACTOR = 2.0
GATE_LATE_FACTOR = 1.5
GATE_FLUX_MISMATCH_FACTOR = 1.5

# Опубликованный максимум |q1-q2| / q_scale эксперимента 4. Не сдвигается.
PUBLISHED_FLUX_MISMATCH_OVER_SCALE = 2.0581888034939766e-2


def composite_score(row: dict[str, float], reference: dict[str, float]) -> float:
    total = 0.0
    for key in SCORE_KEYS:
        denominator = float(reference[key])
        value = float(row[key])
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError(f"reference metric {key} must be positive and finite")
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"metric {key} must be non-negative and finite")
        total += value / denominator
    return total


def passes_gates(row: dict[str, float], reference: dict[str, float]) -> bool:
    if float(row["relative_l2"]) > GATE_RELATIVE_L2_FACTOR * float(reference["relative_l2"]):
        return False
    if float(row["mean_residual_rmse"]) > GATE_RESIDUAL_FACTOR * float(reference["mean_residual_rmse"]):
        return False
    if float(row["late_relative_l2"]) > GATE_LATE_FACTOR * float(reference["late_relative_l2"]):
        return False
    if float(row["flux_mismatch_over_scale"]) > GATE_FLUX_MISMATCH_FACTOR * float(reference["flux_mismatch_over_scale"]):
        return False
    return True


def choose_candidate(rows: list[dict[str, object]], reference: dict[str, float]) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Выбрать строку с наименьшей суммой отношений.

    Сначала рассматриваются только строки, прошедшие пороги. Если таких нет,
    берётся наименьший счёт среди всех и это явно помечается. При равенстве
    счёта остаётся более ранняя строка, поэтому опорный вариант ставят первым,
    когда его допустимо сохранить.
    """
    if not rows:
        raise ValueError("candidate list is empty")
    scored: list[dict[str, object]] = []
    for row in rows:
        metrics = {key: float(row[key]) for key in SCORE_KEYS}  # type: ignore[arg-type]
        item = dict(row)
        item["score"] = composite_score(metrics, reference)
        item["passes_gates"] = passes_gates(metrics, reference)
        scored.append(item)
    eligible = [item for item in scored if item["passes_gates"]]
    pool = eligible if eligible else scored
    chosen = dict(min(pool, key=lambda item: float(item["score"])))
    chosen["used_fallback_without_gates"] = not bool(eligible)
    return chosen, scored


def success_flags(row: dict[str, float], baseline: dict[str, float]) -> dict[str, bool]:
    return {
        "relative_l2_below_1e-2": float(row["relative_l2"]) < GUIDE_RELATIVE_L2,
        "flux_mismatch_over_scale_below_1e-2": float(row["flux_mismatch_over_scale"]) < GUIDE_FLUX_MISMATCH,
        "temperature_jump_below_1e-2": float(row["temperature_jump_max"]) < GUIDE_TEMPERATURE_JUMP,
        "initial_flux_reduced_at_least_2x": float(row["initial_flux_error"])
        <= float(baseline["initial_flux_error"]) / GUIDE_INITIAL_FLUX_REDUCTION,
        "residual_not_worse_than_2x": float(row["mean_residual_rmse"])
        <= GUIDE_RESIDUAL_MAX_FACTOR * float(baseline["mean_residual_rmse"]),
        "late_not_worse_than_1_5x": float(row["late_relative_l2"])
        <= GUIDE_LATE_MAX_FACTOR * float(baseline["late_relative_l2"]),
    }
