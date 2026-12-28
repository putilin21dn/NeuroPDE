"""Правила эксперимента 4.8, зафиксированные до просмотра метрик.

Короткий прогон — только проверка конечности. Качество относительно A, B и C
его не останавливает и не меняет бюджет. Успех полного прогона — совместный
критерий E4.7 плюс конечные производные. Один улучшенный показатель его не заменяет.

Дополнительный канал считается использованным, если норма его столбца в первом
слое или отклик сети на сдвиг канала не меньше 1% линейного канала. Порог
не подстраивается после обучения.
"""

from __future__ import annotations

import math

from thermal_protection.experiments.exp4_7_selection import ratio, success_flags

SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
CHANNEL_USE_RATIO = 0.01
SCREEN_RULE = (
    "Полное обучение запускается только если короткий прогон закончился без исключения "
    "и у лучшей модели конечны потеря, градиент, T, T_x, T_xx, T_t, невязка и метрики. "
    "Сравнение с A, B и C это правило не меняет."
)
SCORE_KEYS = (
    "relative_l2",
    "mae",
    "rmse",
    "max_abs",
    "initial_flux_error",
    "flux_rmse_0_001",
    "flux_rmse_0_01",
    "flux_rmse_0_01_to_0_1",
    "late_relative_l2",
    "early_relative_l2",
    "mean_residual_rmse",
    "residual_rmse_excluding_t0",
    "temperature_jump_max",
    "flux_mismatch_over_scale",
)
PROBE_FLAGS = (
    "temperature_finite",
    "temperature_x_finite",
    "temperature_xx_finite",
    "temperature_t_finite",
    "residual_finite",
)


def screen_stable(payload: dict[str, object]) -> dict[str, object]:
    """Конечность короткого прогона. Величина метрик в решение не входит."""
    if payload.get("failure"):
        return _decision(False, f"короткий прогон остановился: {payload.get('failure')}")
    if payload.get("history_finite") is False:
        return _decision(False, "в истории короткого прогона есть неконечная потеря или градиент")
    if payload.get("time_derivative_at_zero_finite") is not True:
        return _decision(False, "T_t при t = 0 не конечна")
    probe = payload.get("derivative_probe")
    if not isinstance(probe, dict) or not _probe_ok(probe):
        return _decision(False, "T, T_x, T_xx, T_t или невязка не конечны на проверочных точках")
    score = payload.get("score_inputs")
    if not isinstance(score, dict):
        return _decision(False, "нет метрик короткого прогона")
    missing = [key for key in SCORE_KEYS if not _finite(score.get(key))]
    if missing:
        return _decision(False, "неконечные метрики: " + ", ".join(missing))
    if not _residual_row_ok(score.get("residual_row_at_zero_finite")):
        return _decision(False, "строка невязки при t = 0 не конечна")
    optimizer = payload.get("optimizer")
    if isinstance(optimizer, dict) and optimizer and not _finite(optimizer.get("max_grad_norm")):
        return _decision(False, "норма градиента короткого прогона не конечна")
    return _decision(True, "короткий прогон конечен, полный бюджет запускается с тем же начальным состоянием")


def full_success(
    candidate: dict[str, float],
    baseline: dict[str, float],
    *,
    derivatives_finite: bool,
) -> dict[str, bool]:
    """Совместный критерий против E4.3 B и конечность производных."""
    flags = success_flags(candidate, baseline)
    flags["derivatives_finite"] = bool(derivatives_finite)
    return flags


def full_passes(
    candidate: dict[str, float],
    baseline: dict[str, float],
    *,
    derivatives_finite: bool,
) -> bool:
    return all(full_success(candidate, baseline, derivatives_finite=derivatives_finite).values())


def channel_verdict(summary: dict[str, float]) -> dict[str, object]:
    """Используется ли ``τ_log`` хотя бы на 1% от линейного канала."""
    weight_ratio = ratio(_number(summary, "weight_l2_tau_log"), _number(summary, "weight_l2_tau_linear"))
    response_ratio = ratio(
        _number(summary, "network_shift_rmse_tau_log"),
        _number(summary, "network_shift_rmse_tau_linear"),
    )
    early_ratio = ratio(
        _number(summary, "network_shift_rmse_tau_log_early"),
        _number(summary, "network_shift_rmse_tau_linear_early"),
    )
    late_ratio = ratio(
        _number(summary, "network_shift_rmse_tau_log_late"),
        _number(summary, "network_shift_rmse_tau_linear_late"),
    )
    comparable = math.isfinite(weight_ratio) and math.isfinite(response_ratio)
    used = comparable and (weight_ratio >= CHANNEL_USE_RATIO or response_ratio >= CHANNEL_USE_RATIO)
    linear_alive = math.isfinite(_number(summary, "weight_l2_tau_linear")) and _number(summary, "weight_l2_tau_linear") > 0.0
    return {
        "threshold": CHANNEL_USE_RATIO,
        "weight_ratio": weight_ratio,
        "response_ratio": response_ratio,
        "early_network_ratio": early_ratio,
        "late_network_ratio": late_ratio,
        "sensitivity_finite": comparable,
        "uses_log_channel": used,
        "log_channel_ignored": bool(comparable and not used),
        "uses_both_channels": bool(used and linear_alive),
    }


def _decision(stable: bool, reason: str) -> dict[str, object]:
    return {"stable": stable, "reason": reason, "rule": SCREEN_RULE}


def _probe_ok(probe: dict[str, object]) -> bool:
    for side in ("layer_1", "layer_2"):
        block = probe.get(side)
        if not isinstance(block, dict):
            return False
        for moment in ("t0", "random"):
            row = block.get(moment)
            if not isinstance(row, dict):
                return False
            if not all(row.get(flag) is True for flag in PROBE_FLAGS):
                return False
    return True


def _residual_row_ok(value: object) -> bool:
    if value is True:
        return True
    if value is False or value is None:
        return False
    try:
        return float(value) == 1.0
    except (TypeError, ValueError):
        return False


def _finite(value: object) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def _number(summary: dict[str, float], key: str) -> float:
    value = summary.get(key)
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan
