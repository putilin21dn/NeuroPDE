"""Отбор эксперимента 4.2, зафиксированный до прогонов.

Короткий отбор сравнивает прогоны с коротким вариантом A на том же числе шагов.
Шесть отношений к A повторяют эксперимент 4.1: ранний поток, начальный поток,
поле, средняя невязка, позднее поле, рассогласование потоков. К ним добавлены
два отношения к фиксированным порогам, а не к A: у одной сети скачок сегментов
равен нулю, и делить на него нельзя.

Пороги приёмки полного прогона заданы здесь и не подменяются результатом.
«Начальный поток близок к FD» означает абсолютную ошибку не больше 0.05.
У конечной разности в этот момент поток равен нулю, а к ``t = 10^{-4}`` он уже
около −0.30; 0.05 меньше этого первого заметного шага и примерно в 16 раз
меньше ошибки 0.817 эксперимента 4. Невязка полного прогона не должна стать
хуже повторно оцененного checkpoint эксперимента 4. Поздняя относительная L2
не хуже более чем в 1.5 раза.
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

ACCEPT_RELATIVE_L2 = 1e-2
ACCEPT_FLUX_MISMATCH = 1e-2
ACCEPT_TEMPERATURE_JUMP = 1e-2
ACCEPT_INITIAL_FLUX = 5e-2
ACCEPT_TIME_TEMPERATURE_JUMP = 1e-2
ACCEPT_TIME_DERIVATIVE_RELATIVE = 0.1
ACCEPT_TIME_FLUX_JUMP = 1e-2
ACCEPT_LATE_FACTOR = 1.5
ACCEPT_RESIDUAL_FACTOR = 1.0

GATE_RELATIVE_L2_FACTOR = 2.0
GATE_RESIDUAL_FACTOR = 2.0
GATE_LATE_FACTOR = 1.5
GATE_FLUX_MISMATCH_FACTOR = 1.5
SCREEN_TIME_JUMP_MAX = 5e-2
DERIVATIVE_SCORE_FACTOR = 1.1
DERIVATIVE_FLUX_FACTOR = 0.5

_TIME_KEYS = (
    ("time_temperature_jump_max", ACCEPT_TIME_TEMPERATURE_JUMP),
    ("time_derivative_relative", ACCEPT_TIME_DERIVATIVE_RELATIVE),
    ("time_flux_jump_over_scale", ACCEPT_TIME_FLUX_JUMP),
)


def composite_score(row: dict[str, float], reference: dict[str, float]) -> float:
    total = 0.0
    for key in SCORE_KEYS:
        total += _ratio(row[key], reference[key], key)
    for key, scale in _TIME_KEYS:
        total += _ratio(row[key], scale, key)
    return total


def passes_screen_gates(row: dict[str, float], reference: dict[str, float]) -> bool:
    if float(row["relative_l2"]) > GATE_RELATIVE_L2_FACTOR * float(reference["relative_l2"]):
        return False
    if float(row["mean_residual_rmse"]) > GATE_RESIDUAL_FACTOR * float(reference["mean_residual_rmse"]):
        return False
    if float(row["late_relative_l2"]) > GATE_LATE_FACTOR * float(reference["late_relative_l2"]):
        return False
    if float(row["flux_mismatch_over_scale"]) > GATE_FLUX_MISMATCH_FACTOR * float(reference["flux_mismatch_over_scale"]):
        return False
    if float(row["time_temperature_jump_max"]) > SCREEN_TIME_JUMP_MAX:
        return False
    return True


def acceptance_flags(row: dict[str, float], baseline: dict[str, float], time_split: bool) -> dict[str, bool | None]:
    flags: dict[str, bool | None] = {
        "relative_l2_below_1e-2": float(row["relative_l2"]) < ACCEPT_RELATIVE_L2,
        "flux_mismatch_over_scale_below_1e-2": float(row["flux_mismatch_over_scale"]) < ACCEPT_FLUX_MISMATCH,
        "temperature_jump_below_1e-2": float(row["temperature_jump_max"]) < ACCEPT_TEMPERATURE_JUMP,
        "initial_flux_close_to_fd": float(row["initial_flux_error"]) <= ACCEPT_INITIAL_FLUX,
        "residual_not_worse_than_baseline": float(row["mean_residual_rmse"])
        <= ACCEPT_RESIDUAL_FACTOR * float(baseline["mean_residual_rmse"]),
        "late_not_worse_than_1_5x": float(row["late_relative_l2"])
        <= ACCEPT_LATE_FACTOR * float(baseline["late_relative_l2"]),
    }
    if time_split:
        flags["time_temperature_jump_below_1e-2"] = float(row["time_temperature_jump_max"]) <= ACCEPT_TIME_TEMPERATURE_JUMP
        flags["time_derivative_relative_below_0_1"] = float(row["time_derivative_relative"]) <= ACCEPT_TIME_DERIVATIVE_RELATIVE
        flags["time_flux_jump_below_1e-2"] = float(row["time_flux_jump_over_scale"]) <= ACCEPT_TIME_FLUX_JUMP
    else:
        flags["time_temperature_jump_below_1e-2"] = None
        flags["time_derivative_relative_below_0_1"] = None
        flags["time_flux_jump_below_1e-2"] = None
    return flags


def score_screen(rows: list[dict[str, object]], reference: dict[str, float]) -> list[dict[str, object]]:
    scored: list[dict[str, object]] = []
    for row in rows:
        metrics = _metric_view(row)
        item = dict(row)
        item["score"] = composite_score(metrics, reference)
        item["passes_gates"] = passes_screen_gates(metrics, reference)
        scored.append(item)
    return scored


def select_full_runs(scored: list[dict[str, object]]) -> list[dict[str, object]]:
    """Два обязательных семейства и производная по времени, если она не хуже.

    Совместное обучение без производной и последовательное обучение выбираются
    внутри своего семейства. Если пороги никого не пропустили, берётся лучший
    счёт и это помечается. Производная добавляется третьим прогоном только когда
    она сама прошла пороги и либо её счёт не хуже совместного более чем на 10%,
    либо начальный поток меньше вдвое.
    """
    joint = _best([row for row in scored if row["variant"] == "joint" and not row["match_time_derivative"]])
    sequential = _best([row for row in scored if row["variant"] == "sequential" and not row["match_time_derivative"]])
    derivative = _best([row for row in scored if row["variant"] == "joint" and row["match_time_derivative"]])
    selected: list[dict[str, object]] = []
    for item in (joint, sequential):
        if item is not None:
            selected.append(item)
    if derivative is not None and bool(derivative["passes_gates"]) and joint is not None:
        close_score = float(derivative["score"]) <= DERIVATIVE_SCORE_FACTOR * float(joint["score"])
        better_flux = float(derivative["initial_flux_error"]) < DERIVATIVE_FLUX_FACTOR * float(joint["initial_flux_error"])
        if close_score or better_flux:
            selected.append(derivative)
    if len(selected) > 3:
        raise RuntimeError("full selection produced more than three runs")
    return selected


def _best(rows: list[dict[str, object]]) -> dict[str, object] | None:
    if not rows:
        return None
    passing = [row for row in rows if row["passes_gates"]]
    pool = passing if passing else rows
    chosen = dict(min(pool, key=lambda row: float(row["score"])))
    chosen["used_fallback_without_gates"] = not bool(passing)
    return chosen


def _metric_view(row: dict[str, object]) -> dict[str, float]:
    keys = SCORE_KEYS + tuple(key for key, _scale in _TIME_KEYS)
    return {key: float(row[key]) for key in keys}


def _ratio(value: float, reference: float, key: str) -> float:
    if not math.isfinite(reference) or reference <= 0.0:
        raise ValueError(f"reference for {key} must be positive and finite")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"metric {key} must be non-negative and finite")
    return float(value) / float(reference)
