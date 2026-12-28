"""Правила отбора и критерий успеха эксперимента 4.7.

Пороги зафиксированы до прогонов. Отбор по γ смотрит четыре метрики сразу.
Успех относительно checkpoint E4.3 B тоже совместный: одной относительной L2
недостаточно.
"""

from __future__ import annotations

import math

SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
SCREEN_METRICS = (
    "relative_l2",
    "flux_rmse_0_01",
    "mean_residual_rmse",
    "early_relative_l2",
)
WORSE_FACTOR = 2.0
SUCCESS_LATE_FACTOR = 1.5
SUCCESS_INTERFACE_FACTOR = 1.5
JOINT_KEYS = (
    "relative_l2",
    "flux_rmse_0_01",
    "mean_residual_rmse",
    "early_relative_l2",
    "late_relative_l2",
)
POWER_GAMMAS = (0.25, 0.5, 0.75, 1.0)
MANDATORY_POWER_GAMMA = 0.5


def ratio(candidate: float, reference: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(reference):
        return math.inf
    if reference == 0.0:
        return 0.0 if candidate == 0.0 else math.inf
    return candidate / reference


def select_power_gamma(rows: list[dict[str, object]]) -> dict[str, object]:
    """Выбрать γ среди конечных строк, которые не хуже γ = 1 больше чем вдвое.

    При равенстве суммы отношений берётся большее γ: оно ближе к линейной
    карте и слабее сингулярно. γ = 0.5 и γ = 1 не порождают отдельный полный
    прогон, потому что это варианты D и B.
    """
    reference = next((row for row in rows if _gamma(row) == 1.0), None)
    if reference is None:
        raise ValueError("power screen must contain gamma = 1")
    scored: list[dict[str, object]] = []
    eligible: list[dict[str, object]] = []
    for row in rows:
        ratios = {key: ratio(_metric(row, key), _metric(reference, key)) for key in SCREEN_METRICS}
        finite = all(math.isfinite(value) for value in ratios.values())
        accepted = finite and all(value <= WORSE_FACTOR for value in ratios.values())
        item = {
            "name": row.get("name"),
            "gamma": _gamma(row),
            "ratios": ratios,
            "score": None if not finite else float(sum(ratios.values())),
            "eligible": accepted,
            "failure": row.get("failure"),
        }
        scored.append(item)
        if accepted:
            eligible.append(item)
    if not eligible:
        winner = None
    else:
        winner_row = min(eligible, key=lambda item: (float(item["score"]), -float(item["gamma"])))
        winner = float(winner_row["gamma"])
    duplicate_of = None
    if winner == MANDATORY_POWER_GAMMA:
        duplicate_of = "power_0_50"
    elif winner == 1.0:
        duplicate_of = "linear"
    return {
        "reference_gamma": 1.0,
        "worse_factor": WORSE_FACTOR,
        "metrics": list(SCREEN_METRICS),
        "tie_break": "larger gamma",
        "winner_gamma": winner,
        "duplicate_of": duplicate_of,
        "rows": scored,
    }


def success_flags(candidate: dict[str, float], baseline: dict[str, float]) -> dict[str, bool]:
    """Совместный критерий относительно checkpoint E4.3 B.

    Неконечная невязка делает прогон недопущенным, но не отменяет сравнения,
    у которых оба числа конечны.
    """
    required = (*JOINT_KEYS, "temperature_jump_max", "flux_mismatch_over_scale")
    finite = all(
        math.isfinite(_as_float(candidate, key)) and math.isfinite(_as_float(baseline, key)) for key in required
    )
    return {
        "finite": finite,
        "relative_l2_improved": _improved(candidate, baseline, "relative_l2"),
        "early_flux_improved": _improved(candidate, baseline, "flux_rmse_0_01"),
        "late_within_factor": _within(candidate, baseline, "late_relative_l2", SUCCESS_LATE_FACTOR),
        "temperature_jump_within_factor": _within(
            candidate, baseline, "temperature_jump_max", SUCCESS_INTERFACE_FACTOR
        ),
        "flux_mismatch_within_factor": _within(
            candidate, baseline, "flux_mismatch_over_scale", SUCCESS_INTERFACE_FACTOR
        ),
        "residual_not_worse": _within(candidate, baseline, "mean_residual_rmse", 1.0),
    }


def passes(candidate: dict[str, float], baseline: dict[str, float]) -> bool:
    return all(success_flags(candidate, baseline).values())


def recommend(full_runs: list[dict[str, object]], baseline: dict[str, float]) -> dict[str, object]:
    """Среди прошедших совместный критерий взять минимальную сумму отношений.

    Если не прошёл никто, дальнейшие эксперименты остаются на checkpoint E4.3 B.
    """
    passing = []
    for run in full_runs:
        if run.get("failure") is not None or not isinstance(run.get("score"), dict):
            continue
        score = run["score"]
        assert isinstance(score, dict)
        if passes(score, baseline):
            total = sum(ratio(_as_float(score, key), _as_float(baseline, key)) for key in JOINT_KEYS)
            passing.append((total, str(run["name"]), run))
    if not passing:
        return {
            "choice": "e4_3_b",
            "name": None,
            "score": None,
            "reason": "Ни одна полная параметризация не прошла совместный критерий против checkpoint E4.3 B.",
        }
    passing.sort(key=lambda item: (item[0], item[1]))
    total, name, run = passing[0]
    return {
        "choice": name,
        "name": name,
        "score": total,
        "reason": "Прогон прошёл совместный критерий и имеет наименьшую сумму отношений к checkpoint E4.3 B.",
        "run_label": run.get("label"),
    }


def _gamma(row: dict[str, object]) -> float:
    value = row.get("gamma")
    if value is None:
        raise ValueError("power row is missing gamma")
    return float(value)


def _metric(row: dict[str, object], key: str) -> float:
    score = row.get("score")
    if isinstance(score, dict) and key in score and score[key] is not None:
        return float(score[key])
    if key in row and row[key] is not None:
        return float(row[key])
    return math.nan


def _improved(candidate: dict, baseline: dict, key: str) -> bool:
    left = _as_float(candidate, key)
    right = _as_float(baseline, key)
    return math.isfinite(left) and math.isfinite(right) and left < right


def _within(candidate: dict, baseline: dict, key: str, factor: float) -> bool:
    left = _as_float(candidate, key)
    right = _as_float(baseline, key)
    return math.isfinite(left) and math.isfinite(right) and left <= factor * right


def _as_float(payload: dict, key: str) -> float:
    value = payload.get(key)
    if value is None:
        return math.nan
    return float(value)
