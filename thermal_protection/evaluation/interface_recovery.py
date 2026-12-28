"""Правила короткого отбора и итогового успеха эксперимента 4.11.

Поле конечных разностей сюда не передаётся. Функции читают уже посчитанные
числа и не меняют веса.
"""

from __future__ import annotations

import math

L2_TOLERANCE = 1.05
EARLY_FLUX_TOLERANCE = 1.01
STRONG_TOLERANCE = 1.05
DIAGNOSTIC_GUARD = 1.05
VARIANTS = ("temperature", "flux", "both")


def is_promising(row: dict[str, object]) -> bool:
    """Короткий прогон имеет смысл продолжать полным бюджетом.

    Варианты температуры и обоих членов должны уменьшить максимум скачка
    температуры. Вариант потока — RMSE скачка потока. Поле, ранний поток,
    прокси strong-form и второй скачок не должны уйти дальше допуска:
    иначе полный бюджет закреплял бы уже видимый провал.
    """
    if not bool(row["finite"]):
        return False
    variant = str(row["variant"])
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    before = _metrics(row, "before")
    after = _metrics(row, "after")
    for value in (*before.values(), *after.values()):
        if not math.isfinite(value):
            return False
    if before["relative_l2"] <= 0.0 or before["temperature_jump_max"] <= 0.0 or before["flux_mismatch_rmse"] <= 0.0:
        raise ValueError("baseline metrics must be positive")
    if before["flux_rmse_0_001"] <= 0.0 or before["mean_residual_rmse"] <= 0.0:
        raise ValueError("baseline flux and strong-form proxy must be positive")
    l2_ok = after["relative_l2"] <= before["relative_l2"] * L2_TOLERANCE
    early_ok = after["flux_rmse_0_001"] <= before["flux_rmse_0_001"] * EARLY_FLUX_TOLERANCE
    strong_ok = after["mean_residual_rmse"] <= before["mean_residual_rmse"] * STRONG_TOLERANCE
    if variant == "flux":
        improved = after["flux_mismatch_rmse"] < before["flux_mismatch_rmse"]
        other_ok = after["temperature_jump_max"] <= before["temperature_jump_max"] * DIAGNOSTIC_GUARD
    else:
        improved = after["temperature_jump_max"] < before["temperature_jump_max"]
        other_ok = after["flux_mismatch_rmse"] <= before["flux_mismatch_rmse"] * DIAGNOSTIC_GUARD
    return bool(improved and l2_ok and early_ok and strong_ok and other_ok)


def choose_variant(rows: list[dict[str, object]], variant: str) -> dict[str, object]:
    """Один коэффициент на вариант. Полный бюджет только у перспективных строк."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    group = [row for row in rows if str(row["variant"]) == variant]
    if not group:
        raise ValueError(f"diagnostic rows have no variant {variant}")
    finite = [row for row in group if bool(row["finite"])]
    if not finite:
        raise RuntimeError(f"every diagnostic run failed for {variant}")
    promising = [row for row in finite if bool(row["promising"])]
    guarded = [row for row in finite if _field_guard(row)]
    if promising:
        pool = promising
        reason = "promising"
    elif guarded:
        pool = guarded
        reason = "not_promising"
    else:
        pool = finite
        reason = "not_promising"
    selected = sorted(pool, key=lambda row: _rank(row, variant))[0]
    return {
        "variant": variant,
        "fraction": float(selected["fraction"]),
        "lambda_temperature": float(selected["lambda_temperature"]),
        "lambda_flux": float(selected["lambda_flux"]),
        "full_budget": bool(promising),
        "reason": reason,
        "temperature_jump_after": float(selected["temperature_jump_max_after"]),
        "flux_mismatch_after": float(selected["flux_mismatch_rmse_after"]),
        "relative_l2_after": float(selected["relative_l2_after"]),
    }


def assess_variant(
    baseline: dict[str, float],
    trained: dict[str, float],
    baseline_strong: float,
    trained_strong: float,
    e48_jump: float,
    e48_strong: float,
) -> dict[str, object]:
    """Итог против E4.10 B. Успех не ставится по одному скачку температуры.

    Strong-form здесь — полусумма RMSE слоёв на сетке центров 800×4001.
    ``e48_strong`` — та же величина у E4.8. Улучшение E4.10 сохранено, если
    новая невязка не выше E4.10 B более чем на 5% и остаётся ниже E4.8.
    """
    values = (
        baseline["relative_l2"],
        trained["relative_l2"],
        baseline["flux_rmse_0_001"],
        trained["flux_rmse_0_001"],
        baseline["temperature_jump_max"],
        trained["temperature_jump_max"],
        baseline["flux_mismatch_rmse"],
        trained["flux_mismatch_rmse"],
        baseline_strong,
        trained_strong,
        e48_jump,
        e48_strong,
    )
    if not all(math.isfinite(value) for value in values):
        return {"success": False, "recommendation": "non_finite"}
    if min(baseline["relative_l2"], baseline["temperature_jump_max"], baseline_strong, e48_strong, e48_jump) <= 0.0:
        raise ValueError("baseline scales must be positive")
    jump_ratio = trained["temperature_jump_max"] / baseline["temperature_jump_max"]
    l2_ratio = trained["relative_l2"] / baseline["relative_l2"]
    early_ratio = _ratio(trained["flux_rmse_0_001"], baseline["flux_rmse_0_001"])
    mismatch_ratio = _ratio(trained["flux_mismatch_rmse"], baseline["flux_mismatch_rmse"])
    strong_ratio = trained_strong / baseline_strong
    late_ratio = _ratio(trained["late_relative_l2"], baseline["late_relative_l2"])
    jump_down = trained["temperature_jump_max"] < baseline["temperature_jump_max"]
    mismatch_ok = trained["flux_mismatch_rmse"] <= baseline["flux_mismatch_rmse"] * (1.0 + 1e-5)
    mismatch_down = trained["flux_mismatch_rmse"] < baseline["flux_mismatch_rmse"]
    l2_ok = l2_ratio <= L2_TOLERANCE
    early_ok = early_ratio <= EARLY_FLUX_TOLERANCE
    strong_within = strong_ratio <= STRONG_TOLERANCE
    strong_below_e48 = trained_strong < e48_strong
    strong_ok = bool(strong_within and strong_below_e48)
    jump_not_worse_than_e48 = trained["temperature_jump_max"] <= e48_jump * (1.0 + 1e-5)
    success = bool(jump_down and mismatch_ok and l2_ok and early_ok and strong_ok)
    if success:
        recommendation = "candidate"
    elif jump_down and not mismatch_ok:
        recommendation = "temperature_flux_conflict"
    elif mismatch_down and not jump_down:
        recommendation = "flux_temperature_conflict"
    elif jump_down and not (l2_ok and early_ok and strong_ok):
        recommendation = "field_conflict"
    else:
        recommendation = "no_recovery"
    return {
        "temperature_jump_ratio": jump_ratio,
        "temperature_jump_decreased": jump_down,
        "temperature_jump_not_worse_than_e48": jump_not_worse_than_e48,
        "relative_l2_ratio": l2_ratio,
        "relative_l2_ok": l2_ok,
        "early_flux_ratio": early_ratio,
        "early_flux_ok": early_ok,
        "flux_mismatch_ratio": mismatch_ratio,
        "flux_mismatch_ok": mismatch_ok,
        "flux_mismatch_decreased": mismatch_down,
        "strong_form_ratio": strong_ratio,
        "strong_form_ok": strong_ok,
        "strong_form_below_e48": strong_below_e48,
        "late_l2_ratio": late_ratio,
        "success": success,
        "recommendation": recommendation,
    }


def select_candidate(assessments: dict[str, dict[str, object]]) -> dict[str, object]:
    """D предпочтителен, если он закрывает и температуру, и поток.

    Иначе кандидат — первый успешный из B, затем C. Без успеха кандидата нет.
    """
    for name in ("D", "B", "C"):
        if name in assessments and bool(assessments[name].get("success")):
            return {"name": name, "available": True}
    return {"name": None, "available": False}


def _metrics(row: dict[str, object], side: str) -> dict[str, float]:
    keys = ("relative_l2", "temperature_jump_max", "flux_mismatch_rmse", "flux_rmse_0_001", "mean_residual_rmse")
    found: dict[str, float] = {}
    for key in keys:
        name = f"{key}_{side}"
        if name not in row:
            raise KeyError(name)
        found[key] = float(row[name])
    return found


def _field_guard(row: dict[str, object]) -> bool:
    return (
        float(row["relative_l2_after"]) <= float(row["relative_l2_before"]) * L2_TOLERANCE
        and float(row["flux_rmse_0_001_after"]) <= float(row["flux_rmse_0_001_before"]) * EARLY_FLUX_TOLERANCE
    )


def _rank(row: dict[str, object], variant: str) -> tuple[float, float, float]:
    jump = float(row["temperature_jump_max_after"])
    mismatch = float(row["flux_mismatch_rmse_after"])
    fraction = float(row["fraction"])
    if variant == "flux":
        return (mismatch, jump, fraction)
    return (jump, mismatch, fraction)


def _ratio(trained: float, baseline: float) -> float:
    if baseline <= 0.0 or not math.isfinite(baseline) or not math.isfinite(trained):
        return math.inf
    return trained / baseline
