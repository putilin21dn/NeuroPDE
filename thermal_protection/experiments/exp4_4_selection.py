"""Отбор эксперимента 4.4, зафиксированный до прогонов.

Опора короткого отбора — короткий вариант B: жёсткое линейное начальное
условие и равномерная коллокация. Полный checkpoint B сюда не подставляется.
Счёт — сумма отношений к этой опоре. Меньшая сумма лучше.

В счёт входят средняя невязка на всей плотной сетке и невязка в окрестности
угла ``|x-ξ| < 0.05``, ``t < 0.01``. Точки около стыка из средней невязки
не выбрасываются. Пороги не подстраиваются после просмотра полных метрик.

В полное обучение идут не больше двух конфигураций. Опора туда не входит:
её полная оценка берётся из checkpoint эксперимента 4.3. Вторая конфигурация
по возможности из другого семейства. Если пороги никого не пропускают,
берутся допустимые по грубому пределу 10×; если не проходит и он, берутся
два меньших конечных счёта. Оба запасных случая помечаются.
"""

from __future__ import annotations

import math

SCORE_KEYS = (
    "mean_residual_rmse",
    "corner_residual_rmse",
    "relative_l2",
    "late_relative_l2",
    "flux_rmse_0_01",
    "flux_mismatch_over_scale",
    "initial_flux_error",
)

EPSILONS = (0.02, 0.05, 0.1)
TIME_WINDOWS = (0.001, 0.005, 0.01)
LOCAL_FRACTION = 0.5
EARLY_FRACTION = 0.5
SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
FULL_ADAM_EPOCHS = 6000
FULL_LBFGS_STEPS = 40

ACCEPT_INITIAL_FLUX = 5e-2
GATE_RESIDUAL_FACTOR = 1.0
GATE_CORNER_FACTOR = 1.0
GATE_RELATIVE_L2_FACTOR = 2.0
GATE_LATE_FACTOR = 1.5
GATE_FLUX_WINDOW_FACTOR = 1.5
GATE_FLUX_MISMATCH_FACTOR = 1.5
SANITY_FACTOR = 10.0

FULL_PRESERVE_FACTOR = 1.5


def composite_score(row: dict[str, float], reference: dict[str, float]) -> float:
    return sum(_ratio(row[key], reference[key], key) for key in SCORE_KEYS)


def passes_screen_gates(row: dict[str, float], reference: dict[str, float]) -> bool:
    if not _finite_nonnegative(row):
        return False
    if float(row["mean_residual_rmse"]) > GATE_RESIDUAL_FACTOR * float(reference["mean_residual_rmse"]):
        return False
    if float(row["corner_residual_rmse"]) > GATE_CORNER_FACTOR * float(reference["corner_residual_rmse"]):
        return False
    if float(row["relative_l2"]) > GATE_RELATIVE_L2_FACTOR * float(reference["relative_l2"]):
        return False
    if float(row["late_relative_l2"]) > GATE_LATE_FACTOR * float(reference["late_relative_l2"]):
        return False
    if float(row["flux_rmse_0_01"]) > GATE_FLUX_WINDOW_FACTOR * float(reference["flux_rmse_0_01"]):
        return False
    if float(row["flux_mismatch_over_scale"]) > GATE_FLUX_MISMATCH_FACTOR * float(reference["flux_mismatch_over_scale"]):
        return False
    if float(row["initial_flux_error"]) > ACCEPT_INITIAL_FLUX:
        return False
    return True


def passes_sanity(row: dict[str, float], reference: dict[str, float]) -> bool:
    """Отсечь развал, не подменяя им порог улучшения невязки."""
    if not _finite_nonnegative(row):
        return False
    if float(row["initial_flux_error"]) > ACCEPT_INITIAL_FLUX:
        return False
    for key in ("mean_residual_rmse", "corner_residual_rmse", "relative_l2", "late_relative_l2"):
        if float(row[key]) > SANITY_FACTOR * float(reference[key]):
            return False
    return True


def full_success(row: dict[str, float], baseline: dict[str, float]) -> dict[str, bool]:
    """Полный прогон против checkpoint B, не против короткой опоры."""
    return {
        "residual_improved": float(row["mean_residual_rmse"]) < float(baseline["mean_residual_rmse"]),
        "corner_residual_improved": float(row["corner_residual_rmse"]) < float(baseline["corner_residual_rmse"]),
        "relative_l2_preserved": float(row["relative_l2"]) <= FULL_PRESERVE_FACTOR * float(baseline["relative_l2"]),
        "late_interval_preserved": float(row["late_relative_l2"])
        <= FULL_PRESERVE_FACTOR * float(baseline["late_relative_l2"]),
        "early_flux_preserved": float(row["flux_rmse_0_01"]) <= FULL_PRESERVE_FACTOR * float(baseline["flux_rmse_0_01"]),
        "initial_flux_kept": float(row["initial_flux_error"]) <= ACCEPT_INITIAL_FLUX,
        "flux_coupling_preserved": float(row["flux_mismatch_over_scale"])
        <= FULL_PRESERVE_FACTOR * float(baseline["flux_mismatch_over_scale"]),
        "temperature_coupling_preserved": float(row["temperature_jump_max"])
        <= FULL_PRESERVE_FACTOR * float(baseline["temperature_jump_max"]),
    }


def score_screen(rows: list[dict[str, object]], reference: dict[str, float]) -> list[dict[str, object]]:
    scored: list[dict[str, object]] = []
    for row in rows:
        metrics = _metric_view(row)
        item = dict(row)
        finite = _finite_nonnegative(metrics)
        item["finite"] = finite
        if finite:
            item["score"] = composite_score(metrics, reference)
            item["passes_gates"] = passes_screen_gates(metrics, reference) and str(row.get("family")) != "control"
            item["passes_sanity"] = passes_sanity(metrics, reference) and str(row.get("family")) != "control"
        else:
            item["score"] = None
            item["passes_gates"] = False
            item["passes_sanity"] = False
        if str(row.get("family")) == "control":
            item["passes_gates"] = False
            item["passes_sanity"] = False
        scored.append(item)
    return scored


def select_full_runs(scored: list[dict[str, object]]) -> list[dict[str, object]]:
    """Не больше двух архитектур. Контрольный короткий B в список не входит."""
    candidates = [
        row
        for row in scored
        if str(row.get("family")) != "control" and bool(row.get("finite", False)) and row.get("score") is not None
    ]
    passing = [row for row in candidates if row["passes_gates"]]
    sane = [row for row in candidates if row["passes_sanity"]]
    if passing:
        pool = passing
        fallback = False
        sanity_fallback = False
    elif sane:
        pool = sane
        fallback = True
        sanity_fallback = False
    else:
        pool = candidates
        fallback = True
        sanity_fallback = True
    ordered = sorted(pool, key=lambda row: (float(row["score"]), str(row["name"])))
    if not ordered:
        return []
    selected = [_marked(ordered[0], fallback, sanity_fallback)]
    if len(ordered) == 1:
        return selected
    other_family = [row for row in ordered[1:] if row["family"] != ordered[0]["family"]]
    second_source = other_family[0] if other_family else ordered[1]
    selected.append(_marked(second_source, fallback, sanity_fallback))
    if len(selected) > 2:
        raise RuntimeError("full selection produced more than two runs")
    return selected


def screen_configurations() -> list[dict[str, object]]:
    """Сетка C, D и E. Менять её после просмотра метрик нельзя."""
    rows: list[dict[str, object]] = [
        _config("hard_linear_uniform", "B short", "control", "none", None, "uniform", "uniform", None),
    ]
    for epsilon in EPSILONS:
        rows.append(
            _config(
                f"sample_x_{_slug(epsilon)}",
                f"C x {epsilon:g}",
                "local_sampling",
                "none",
                epsilon,
                "interface",
                "uniform",
                None,
            )
        )
    for window in TIME_WINDOWS:
        rows.append(
            _config(
                f"sample_t_{_slug(window)}",
                f"C t {window:g}",
                "local_sampling",
                "none",
                None,
                "uniform",
                "early",
                window,
            )
        )
    for epsilon in EPSILONS:
        for window in TIME_WINDOWS:
            rows.append(
                _config(
                    f"sample_xt_{_slug(epsilon)}_{_slug(window)}",
                    f"C xt {epsilon:g}/{window:g}",
                    "local_sampling",
                    "none",
                    epsilon,
                    "interface",
                    "early",
                    window,
                )
            )
    for epsilon in EPSILONS:
        rows.append(
            _config(
                f"head_{_slug(epsilon)}",
                f"D {epsilon:g}",
                "local_representation",
                "head",
                epsilon,
                "uniform",
                "uniform",
                None,
            )
        )
    for epsilon in EPSILONS:
        rows.append(
            _config(
                f"network_{_slug(epsilon)}",
                f"E {epsilon:g}",
                "local_network",
                "network",
                epsilon,
                "uniform",
                "uniform",
                None,
            )
        )
    names = [str(row["name"]) for row in rows]
    if len(names) != len(set(names)):
        raise RuntimeError("screen configuration names are not unique")
    return rows


def _config(
    name: str,
    label: str,
    family: str,
    mode: str,
    epsilon: float | None,
    space: str,
    time_law: str,
    time_window: float | None,
) -> dict[str, object]:
    return {
        "name": name,
        "label": label,
        "family": family,
        "mode": mode,
        "epsilon": epsilon,
        "space": space,
        "time_law": time_law,
        "time_window": time_window,
        "local_fraction": LOCAL_FRACTION,
        "early_fraction": EARLY_FRACTION,
    }


def _marked(row: dict[str, object], fallback: bool, sanity_fallback: bool) -> dict[str, object]:
    item = dict(row)
    item["used_fallback_without_gates"] = fallback
    item["used_sanity_fallback"] = sanity_fallback
    return item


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


def _slug(value: float) -> str:
    return f"{value:g}".replace(".", "_")
