"""Отчёт эксперимента 4.8 по сохранённым метрикам."""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.experiments.exp4_8_selection import full_success
from thermal_protection.visualization.multichannel_time import save_grouped_metric
from thermal_protection.visualization.time_parameterization import save_metric_comparison

CONTROLS = ("e4_3_b", "linear", "logarithmic")
EARLY_WINDOWS = ("[0, 0.001)", "[0.001, 0.005)", "[0.005, 0.01)")


def write_report(output_dir: Path) -> None:
    output_dir = Path(output_dir)
    controls = {name: _read(output_dir / "baseline" / name / "metrics.json") for name in CONTROLS}
    screen = _read(output_dir / "screen" / "multichannel" / "metrics.json")
    decision = _read(output_dir / "screen" / "decision.json")
    full = _read(output_dir / "full" / "multichannel" / "metrics.json")
    checks = _read(output_dir / "parameterization.json")
    initial = _read(output_dir / "initialization.json")
    fine = _read(output_dir / "fd_reference_check.json")
    rows = [controls["e4_3_b"], controls["linear"], controls["logarithmic"], full]
    present = [row for row in rows if _ready(row)]
    if len(present) >= 2:
        chart_rows = [{"label": row["label"], "score": row["score_inputs"]} for row in present]
        comparison = output_dir / "comparison"
        comparison.mkdir(parents=True, exist_ok=True)
        save_metric_comparison(chart_rows, comparison / "metrics.png")
        save_metric_comparison(chart_rows, output_dir / "figures" / "metrics.png")
        save_grouped_metric(present, "time_ranges", "relative_l2", output_dir / "figures" / "temperature_windows.png", "Относительная L2 по окнам", "L2")
        save_grouped_metric(present, "flux_windows", "flux_rmse_vs_fd", output_dir / "figures" / "flux_windows.png", "Ошибка потока по окнам", "RMSE")
        save_grouped_metric(
            present,
            "temperature_by_distance",
            "rmse",
            output_dir / "figures" / "distance_error.png",
            "Ошибка температуры по расстоянию до интерфейса",
            "RMSE",
        )
    text = _document(output_dir, controls, screen, decision, full, checks, initial, fine)
    (output_dir / "README.md").write_text(text, encoding="utf-8")
    summary = {
        "baseline": {name: None if row is None else row.get("score_inputs") for name, row in controls.items()},
        "screen": None if screen is None else screen.get("score_inputs"),
        "full": None if full is None else full.get("score_inputs"),
        "decision": decision,
        "verdict": None if full is None else full.get("channel_verdict"),
        "success": None if not _ready(full) or not _ready(controls["e4_3_b"]) else full_success(
            full["score_inputs"],
            controls["e4_3_b"]["score_inputs"],
            derivatives_finite=bool(full.get("derivatives_finite")),
        ),
    }
    comparison = output_dir / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    (comparison / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8")


def _document(output_dir, controls, screen, decision, full, checks, initial, fine) -> str:
    lines = [
        "# Эксперимент 4.8. Многоканальное время",
        "",
        "Проверялась одна гипотеза: совместный вход τ_linear и τ_log улучшает ранний поток и при этом не портит позднее поле. Физика, выборка, веса потерь, ширина и глубина те же, что у E4.3 B. Множитель жёсткого начального условия — физическое время t. Производные считаются autograd по x и t.",
        "",
        "## Постановка",
        "",
        "Два слоя, ξ = 0.5, t ∈ [0, 0.1], k₁ = 1, k₂ = 5, ρ = c = 1. Начальное поле sin(πx), торцы нулевые. Непрерывность T_t на интерфейсе при t = 0 не требуется. Эталон — FD эксперимента 4, 800 ячеек и 4001 момент, без участия в обучении.",
        "",
        _fine_sentence(fine),
        "",
        "A — checkpoint E4.3 B без дообучения. B — checkpoint линейного прогона E4.7, заново оценённый на этой же диагностической сетке. C — checkpoint логарифмического прогона E4.7 без дообучения. D — новая сеть со входом [x_normalized, τ_linear, τ_log].",
        "",
        _retrain_sentence(controls.get("linear")),
        "",
        "## Архитектура и обучение",
        "",
        "Две независимые сети, ширина 64, четыре скрытых слоя, tanh. T = sin(πx) + t N(x, τ_linear, τ_log). Adam, ReduceLROnPlateau, затем LBFGS. Полный бюджет D: 6000 шагов Adam и 40 внешних шагов LBFGS. Короткий прогон: 1200 и 6. Seed 0. Обучающие точки скопированы из E4.7 вместе с порядком. Веса потерь взяты из E4.3 B и по ходу не меняются.",
        "",
        _weight_sentence(initial, controls.get("e4_3_b")),
        "",
        _init_sentence(initial),
        "",
        "## Каналы",
        "",
        "τ_linear = 2t/t_max − 1, τ_log = 2 ln(1 + 99 t/t_max) / ln(100) − 1. Обе формулы на концах дают −1 и 1. dτ_linear/dt = 2/t_max. dτ_log/dt = 2α / [t_max (1 + α t/t_max) ln(1+α)], α = 99. Обе производные конечны при t = 0.",
        "",
        _map_sentence(checks),
        "",
        "Графики: `figures/tau_of_t.png`, `figures/tau_derivative.png`, `figures/training_time.png`.",
        "",
        "## Короткий прогон",
        "",
        "Правило зафиксировано до метрик. " + _rule(decision),
        "",
        _decision_sentence(decision),
        "",
        _screen_sentence(screen, controls.get("e4_3_b")),
        "",
        "## Метрики",
        "",
        "Относительная L2 — центрированная норма эксперимента 4.3. Strong-form RMSE — среднее RMSE двух слоёв на общей диагностической сетке, включая t = 0. Рядом приведена невязка без строки t = 0.",
        "",
        _metric_table([controls.get("e4_3_b"), controls.get("linear"), controls.get("logarithmic"), full]),
        "",
        "### Окна температуры",
        "",
        _window_table([controls.get("e4_3_b"), controls.get("linear"), controls.get("logarithmic"), full], "time_ranges", "relative_l2"),
        "",
        "### Окна потока",
        "",
        _window_table([controls.get("e4_3_b"), controls.get("linear"), controls.get("logarithmic"), full], "flux_windows", "flux_rmse_vs_fd"),
        "",
        "### Расстояние до интерфейса",
        "",
        _window_table([controls.get("e4_3_b"), controls.get("linear"), controls.get("logarithmic"), full], "temperature_by_distance", "rmse"),
        "",
        "## Чувствительность каналов",
        "",
        _sensitivity_sentence(full if _ready(full) else screen),
        "",
        "## Оптимизация и autograd",
        "",
        _optimizer_sentence(full if _ready(full) else screen),
        "",
        _autograd_sentence([controls.get("e4_3_b"), controls.get("linear"), controls.get("logarithmic"), full]),
        "",
        "## Ответы",
        "",
    ]
    for index, paragraph in enumerate(_answers(controls.get("e4_3_b"), full, screen, decision), start=1):
        lines.append(f"{index}. {paragraph}")
        lines.append("")
    lines.extend(
        [
            "К Fourier features, обучаемому k(T) и новой физической постановке этот прогон не переходит.",
            "",
            f"Каталог: `{output_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _answers(baseline, full, screen, decision) -> list[str]:
    if not _ready(baseline):
        return ["Сравнение не закончено: нет повторной оценки E4.3 B."]
    if not _ready(full):
        reason = "полный прогон не записан"
        if isinstance(decision, dict) and decision.get("stable") is False:
            reason = str(decision.get("reason"))
        return [
            f"Полное сравнение с E4.3 B не сделано: {reason}.",
            "Критерий успеха относится к полному бюджету. По одному короткому прогону успех не объявляется.",
            _sensitivity_answer(screen, short=True),
        ]
    assert isinstance(baseline, dict)
    assert isinstance(full, dict)
    base = baseline["score_inputs"]
    score = full["score_inputs"]
    flags = full_success(score, base, derivatives_finite=bool(full.get("derivatives_finite")))
    passed = all(flags.values())
    return [
        _early_field(full, baseline),
        _early_flux(score, base),
        _late_field(score, base, flags),
        _residual(score, base, flags),
        _interface(score, base, flags),
        _channels_answer(full),
        _ignored_answer(full),
        _continue_answer(passed, flags, score, base),
    ]


def _early_field(full: dict, baseline: dict) -> str:
    pieces = []
    improved = []
    worse = []
    for label in EARLY_WINDOWS:
        left = _range(full, "time_ranges", label, "relative_l2")
        right = _range(baseline, "time_ranges", label, "relative_l2")
        pieces.append(f"{label} {_sci(left)} против {_sci(right)} у A ({_ratio(left, right)})")
        if _lower(left, right):
            improved.append(label)
        elif _higher(left, right):
            worse.append(label)
    if len(improved) == len(EARLY_WINDOWS):
        head = "Раннее температурное поле улучшилось относительно E4.3 B на всех трёх ранних окнах."
    elif improved and worse:
        head = "Раннее температурное поле улучшилось не на всех окнах."
    elif improved:
        head = "Раннее температурное поле улучшилось на части окон."
    else:
        head = "Раннее температурное поле относительно E4.3 B не улучшилось."
    return head + " " + "; ".join(pieces) + "."


def _early_flux(score: dict, base: dict) -> str:
    early = float(score["flux_rmse_0_01"])
    reference = float(base["flux_rmse_0_01"])
    head = "Ранний поток на [0, 0.01] улучшился." if early < reference else "Ранний поток на [0, 0.01] не улучшился."
    return (
        f"{head} RMSE [0, 0.01] {_sci(early)} против {_sci(reference)} у A ({_ratio(early, reference)}). "
        f"[0, 0.001] {_sci(score.get('flux_rmse_0_001'))} против {_sci(base.get('flux_rmse_0_001'))}. "
        f"Ошибка потока при t = 0: {_sci(score.get('initial_flux_error'))} против {_sci(base.get('initial_flux_error'))}."
    )


def _late_field(score: dict, base: dict, flags: dict[str, bool]) -> str:
    late = float(score["late_relative_l2"])
    reference = float(base["late_relative_l2"])
    if flags.get("late_within_factor"):
        head = "Точность позднего поля сохранилась в пределах фактора 1.5 относительно E4.3 B."
    else:
        head = "Точность позднего поля вышла за фактор 1.5 относительно E4.3 B."
    return f"{head} L2 на [0.02, 0.1] {_sci(late)} против {_sci(reference)} ({_ratio(late, reference)})."


def _residual(score: dict, base: dict, flags: dict[str, bool]) -> str:
    official = float(score["mean_residual_rmse"])
    reference = float(base["mean_residual_rmse"])
    if flags.get("residual_not_worse") and official < reference:
        head = "Strong-form невязка уменьшилась."
    elif flags.get("residual_not_worse"):
        head = "Strong-form невязка не стала хуже E4.3 B."
    else:
        head = "Strong-form невязка стала хуже E4.3 B."
    return (
        f"{head} RMSE {_sci(official)} против {_sci(reference)}. "
        f"Без строки t = 0: {_sci(score.get('residual_rmse_excluding_t0'))} против {_sci(base.get('residual_rmse_excluding_t0'))}."
    )


def _interface(score: dict, base: dict, flags: dict[str, bool]) -> str:
    jump = float(score["temperature_jump_max"])
    jump_ref = float(base["temperature_jump_max"])
    flux = float(score["flux_mismatch_over_scale"])
    flux_ref = float(base["flux_mismatch_over_scale"])
    within = flags.get("temperature_jump_within_factor") and flags.get("flux_mismatch_within_factor")
    better = jump < jump_ref and flux < flux_ref
    if better:
        head = "Интерфейсное сопряжение улучшилось по скачку температуры и по рассогласованию потоков."
    elif within:
        head = "Интерфейсное сопряжение осталось в пределах фактора 1.5, но не улучшилось по обоим показателям."
    else:
        head = "Интерфейсное сопряжение вышло за фактор 1.5."
    return (
        f"{head} Скачок температуры {_sci(jump)} против {_sci(jump_ref)} ({_ratio(jump, jump_ref)}). "
        f"Рассогласование потоков {_sci(flux)} против {_sci(flux_ref)} ({_ratio(flux, flux_ref)})."
    )


def _channels_answer(run: dict) -> str:
    verdict = run.get("channel_verdict") or {}
    summary = run.get("channel_sensitivity") or {}
    if not verdict:
        return "Диагностика каналов не записана."
    if verdict.get("sensitivity_finite") is not True:
        return "Диагностика каналов не конечна, поэтому использование обоих входов не подтверждено."
    if verdict.get("uses_both_channels"):
        head = "Сеть использует оба временных канала."
    else:
        head = "Сеть не использует оба временных канала в смысле заранее заданного порога 1%."
    return (
        f"{head} Отношение норм столбцов τ_log и τ_linear {_sci(verdict.get('weight_ratio'))}. "
        f"Отношение откликов сети {_sci(verdict.get('response_ratio'))}. "
        f"RMSE изменения T при сдвиге 0.05: τ_linear {_sci(summary.get('temperature_shift_rmse_tau_linear'))}, "
        f"τ_log {_sci(summary.get('temperature_shift_rmse_tau_log'))}. "
        f"Раннее окно отклика сети {_sci(verdict.get('early_network_ratio'))}, позднее {_sci(verdict.get('late_network_ratio'))}."
    )


def _ignored_answer(run: dict) -> str:
    verdict = run.get("channel_verdict") or {}
    if verdict.get("sensitivity_finite") is not True:
        return "По дополнительной координате вывод не делается: диагностика не конечна."
    if verdict.get("log_channel_ignored"):
        return (
            "Дополнительный канал сводится к почти игнорируемому признаку: и норма столбца, и отклик сети ниже 1% линейного канала. "
            f"Порог {verdict.get('threshold')}."
        )
    return (
        "Дополнительный канал не сводится к игнорируемому признаку: его столбец или отклик сети достигает заранее заданного порога 1% от линейного канала."
    )


def _continue_answer(passed: bool, flags: dict[str, bool], score: dict, base: dict) -> str:
    failed = [name for name, ok in flags.items() if not ok]
    if passed:
        return (
            "Многоканальную параметризацию стоит продолжать: совместный критерий против E4.3 B выполнен. "
            f"L2 {_sci(score.get('relative_l2'))} против {_sci(base.get('relative_l2'))}, "
            f"поток [0, 0.01] {_sci(score.get('flux_rmse_0_01'))} против {_sci(base.get('flux_rmse_0_01'))}. "
            "Это не повод автоматически переходить к Fourier features, k(T) или другой физической постановке."
        )
    return (
        "Продолжать многоканальную параметризацию по итогам этого прогона не стоит: совместный критерий не выполнен. "
        + ("Не выполнено: " + ", ".join(failed) + ". " if failed else "")
        + "Одного улучшенного показателя для успеха недостаточно. Fourier features, k(T) и новая постановка отсюда не запускаются."
    )


def _sensitivity_answer(run: dict | None, short: bool) -> str:
    if not isinstance(run, dict) or not run.get("channel_verdict"):
        suffix = " Короткий прогон тоже её не содержит." if short else ""
        return "Диагностика каналов отсутствует." + suffix
    prefix = "По короткому прогону, не по полному бюджету: " if short else ""
    return prefix + _channels_answer(run)


def _ready(row: dict | None) -> bool:
    return isinstance(row, dict) and row.get("failure") is None and isinstance(row.get("score_inputs"), dict)


def _fine_sentence(fine: dict | None) -> str:
    if fine is None:
        return "Сверка FD ещё не записана."
    grid = fine.get("fine_grid") or {}
    return (
        f"Повторное решение 800×4001 совпало с сохранённым эталоном эксперимента 4: "
        f"ΔT {_sci(fine.get('temperature_gap'))}, Δq {_sci(fine.get('flux_gap'))}. "
        f"Сетка 1600×8001 заново не считалась; в эксперименте 4.3 её RMSE относительно 800×4001 равен {_sci(grid.get('rmse'))}."
    )


def _retrain_sentence(linear: dict | None) -> str:
    if not _ready(linear):
        return "Повторная оценка линейного checkpoint ещё не записана."
    if linear.get("retraining_required"):
        return "Линейный checkpoint не воспроизвёл сохранённые метрики, поэтому для контроля сохранён отдельный прогон."
    gaps = linear.get("reload_gaps") or {}
    shown = ", ".join(f"{key} Δ={_sci(value)}" for key, value in gaps.items())
    return f"Новое обучение B не потребовалось: checkpoint E4.7 на общей сетке совпал с его сохранёнными метриками ({shown})."


def _weight_sentence(initial: dict | None, baseline: dict | None) -> str:
    weights = None
    if isinstance(initial, dict) and isinstance(initial.get("weights"), dict):
        weights = initial["weights"]
    elif _ready(baseline) and isinstance(baseline.get("weights"), dict):
        weights = baseline["weights"]
    if not isinstance(weights, dict):
        return "Веса потерь читаются из checkpoint E4.3 B."
    text = ", ".join(f"{key}={float(value):.6g}" for key, value in weights.items())
    return f"Зафиксированные веса: {text}."


def _init_sentence(initial: dict | None) -> str:
    if not isinstance(initial, dict):
        return "Описание переноса весов появится после фазы checks."
    gaps = initial.get("reproduction") or {}
    layer_1 = gaps.get("layer_1") or {}
    layer_2 = gaps.get("layer_2") or {}
    columns = initial.get("columns") or {}
    log_norm = 0.0
    for side in ("layer_1", "layer_2"):
        log_norm = max(log_norm, float((columns.get(side) or {}).get("tau_log", 0.0)))
    return (
        str(initial.get("procedure"))
        + f" Максимальное расхождение с линейной моделью при τ_log = 0: слой 1 {_sci(layer_1.get('value_at_tau_log_zero'))}, "
        f"слой 2 {_sci(layer_2.get('value_at_tau_log_zero'))}. "
        f"Норма столбца τ_log на старте {_sci(log_norm)}. "
        f"Относительный зазор стартовой потери {_sci(initial.get('opening_loss_relative_gap'))}."
    )


def _map_sentence(checks: dict | None) -> str:
    if not isinstance(checks, dict):
        return "Проверка производных каналов ещё не записана."
    return (
        f"При t = 0 карта даёт dτ_linear/dt = {_sci(checks.get('d_tau_linear_dt'))}, "
        f"dτ_log/dt = {_sci(checks.get('d_tau_log_dt_at_zero'))}. "
        f"Расхождение с замкнутой формулой {_sci(checks.get('map_gap_linear'))} и {_sci(checks.get('map_gap_log'))}."
    )


def _rule(decision: dict | None) -> str:
    if isinstance(decision, dict) and decision.get("rule"):
        return str(decision["rule"])
    return "Полный бюджет запускается только после конечного короткого прогона."


def _decision_sentence(decision: dict | None) -> str:
    if not isinstance(decision, dict):
        return "Решение короткого отбора ещё не записано."
    state = "запускается" if decision.get("stable") else "не запускается"
    reason = str(decision.get("reason") or "")
    if reason:
        reason = reason[0].upper() + reason[1:]
    return f"Полный бюджет {state}. {reason}"


def _screen_sentence(screen: dict | None, baseline: dict | None) -> str:
    if not _ready(screen) or not _ready(baseline):
        return "Короткий прогон ещё не сравнён с контролями."
    score = screen["score_inputs"]
    base = baseline["score_inputs"]
    return (
        "Короткий D на бюджете 1200/6, не на полном: "
        f"L2 {_sci(score.get('relative_l2'))} против {_sci(base.get('relative_l2'))} у A, "
        f"поток [0, 0.01] {_sci(score.get('flux_rmse_0_01'))} против {_sci(base.get('flux_rmse_0_01'))}, "
        f"поздняя L2 {_sci(score.get('late_relative_l2'))} против {_sci(base.get('late_relative_l2'))}, "
        f"strong-form {_sci(score.get('mean_residual_rmse'))} против {_sci(base.get('mean_residual_rmse'))}. "
        "Эти отношения порог отбора не двигают."
    )


def _sensitivity_sentence(run: dict | None) -> str:
    if not isinstance(run, dict) or not isinstance(run.get("channel_sensitivity"), dict):
        return "После обучения чувствительность каналов ещё не посчитана."
    summary = run["channel_sensitivity"]
    verdict = run.get("channel_verdict") or {}
    phase = run.get("phase", "full")
    return (
        f"Источник — прогон {phase}. Сдвиг канала 0.05 внутрь [-1, 1], второй канал фиксирован, множитель t не меняется. "
        f"RMSE ΔT: τ_linear {_sci(summary.get('temperature_shift_rmse_tau_linear'))}, τ_log {_sci(summary.get('temperature_shift_rmse_tau_log'))}. "
        f"RMSE ΔN: τ_linear {_sci(summary.get('network_shift_rmse_tau_linear'))}, τ_log {_sci(summary.get('network_shift_rmse_tau_log'))}. "
        f"Средний |∂N/∂τ_linear| {_sci(summary.get('mean_abs_dN_d_tau_linear'))}, |∂N/∂τ_log| {_sci(summary.get('mean_abs_dN_d_tau_log'))}. "
        f"Нормы столбцов, корень из суммы квадратов по слоям: τ_linear {_sci(summary.get('weight_l2_tau_linear'))}, τ_log {_sci(summary.get('weight_l2_tau_log'))}. "
        f"Порог использования {verdict.get('threshold')}. Оба канала: {verdict.get('uses_both_channels')}. "
        "Рисунок: `channel_sensitivity.png`."
    )


def _optimizer_sentence(run: dict | None) -> str:
    if not isinstance(run, dict) or not run.get("optimizer"):
        return "История градиента D ещё не записана. Clip нормы равен 1, как в E4.3 B."
    stats = run["optimizer"]
    return (
        "Clip нормы градиента равен 1, как в E4.3 B. До clip у D: "
        f"max |grad| {_sci(stats.get('max_grad_norm'))}, медиана {_sci(stats.get('median_grad_norm'))}, "
        f"доля шагов выше 1 {_sci(stats.get('fraction_above_clip'))}."
    )


def _autograd_sentence(runs: list[dict | None]) -> str:
    parts = []
    for run in runs:
        if not _ready(run):
            continue
        finite = "конечна" if run.get("time_derivative_at_zero_finite") else "не конечна"
        parts.append(f"{run.get('label')}: T_t(0) {finite}, производные на проверочных точках {'конечны' if run.get('derivatives_finite') else 'не все конечны'}.")
    return " ".join(parts) or "Проверка производных ещё не записана."


def _metric_table(runs: list[dict | None]) -> str:
    present = [run for run in runs if _ready(run)]
    if not present:
        return "Метрик ещё нет."
    header = "| Метрика | " + " | ".join(str(run.get("label")) for run in present) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in present) + " |"
    catalog = (
        ("relative_l2", "относительная L2"),
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("max_abs", "максимум"),
        ("early_relative_l2", "L2 [0, 0.001)"),
        ("late_relative_l2", "L2 [0.02, 0.1]"),
        ("initial_flux_error", "поток при t=0"),
        ("flux_rmse_0_001", "поток [0, 0.001]"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("flux_rmse_0_01_to_0_1", "поток [0.01, 0.1]"),
        ("flux_max_abs", "максимум ошибки потока"),
        ("mean_residual_rmse", "strong-form RMSE"),
        ("residual_rmse_excluding_t0", "strong-form без t=0"),
        ("temperature_jump_max", "скачок температуры"),
        ("flux_mismatch_over_scale", "рассогласование потоков"),
        ("layer_1_relative_l2", "L2 слоя 1"),
        ("layer_2_relative_l2", "L2 слоя 2"),
        ("global_energy", "сырой энергобаланс на [0, 0.1]"),
    )
    rows = [header, separator]
    for key, label in catalog:
        values = []
        for run in present:
            if key == "global_energy":
                values.append(_sci(_energy(run)))
            else:
                values.append(_sci(_score(run, key)))
        rows.append("| " + label + " | " + " | ".join(values) + " |")
    return "\n".join(rows)


def _window_table(runs: list[dict | None], collection: str, key: str) -> str:
    present = [run for run in runs if _ready(run)]
    labels: list[str] = []
    for run in present:
        for item in run.get(collection) or []:
            label = str(item.get("label"))
            if label not in labels:
                labels.append(label)
    if not labels:
        return "Таблицы ещё нет."
    header = "| Окно | " + " | ".join(str(run.get("label")) for run in present) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in present) + " |"
    rows = [header, separator]
    for label in labels:
        values = [_sci(_item(run, collection, label, key)) for run in present]
        rows.append(f"| {label} | " + " | ".join(values) + " |")
    return "\n".join(rows)


def _item(run: dict, collection: str, label: str, key: str) -> float | None:
    for item in run.get(collection) or []:
        if item.get("label") == label:
            return item.get(key)
    return None


def _range(run: dict, collection: str, label: str, key: str) -> float:
    value = _item(run, collection, label, key)
    if value is None:
        return float("nan")
    return float(value)


def _energy(run: dict) -> float | None:
    for row in run.get("energy") or []:
        if row.get("t_a") == 0.0 and row.get("t_b") == 0.1:
            return row.get("global_raw")
    return None


def _score(run: dict, key: str) -> float:
    score = run.get("score_inputs")
    if not isinstance(score, dict) or score.get(key) is None:
        return float("nan")
    return float(score[key])


def _lower(left: float, right: float) -> bool:
    return left == left and right == right and left < right


def _higher(left: float, right: float) -> bool:
    return left == left and right == right and left > right


def _ratio(candidate: float, baseline: float) -> str:
    if candidate != candidate or baseline != baseline or baseline == 0.0:
        return "не определено"
    return f"{candidate / baseline:.3g}×"


def _sci(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number or number in {float("inf"), float("-inf")}:
        return "—"
    return f"{number:.{digits}e}"


def _read(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, float) and value in {float("inf"), float("-inf")}:
        return None
    return value
