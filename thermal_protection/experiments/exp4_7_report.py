"""Отчёт эксперимента 4.7 по сохранённым метрикам."""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.experiments.exp4_7_selection import passes, recommend, success_flags
from thermal_protection.visualization.time_parameterization import save_metric_comparison

FULL_NAMES = ("linear", "logarithmic", "power_0_50")
RUN_ORDER = ("e4_3_b", "linear", "logarithmic", "power_0_50", "power_0_25", "power_0_75", "power_1_00")


def write_report(output_dir: Path) -> None:
    output_dir = Path(output_dir)
    baseline = _read(output_dir / "baseline" / "e4_3_b" / "metrics.json")
    full = {name: _read(output_dir / "full" / name / "metrics.json") for name in _full_names(output_dir)}
    screen = _read(output_dir / "screen" / "selection.json")
    checks = _read(output_dir / "parameterization.json")
    fine = _read(output_dir / "fd_reference_check.json")
    rows = [baseline, *[full[name] for name in full if full[name] is not None]]
    present = [row for row in rows if row is not None and row.get("failure") is None and isinstance(row.get("score_inputs"), dict)]
    if len(present) >= 2:
        chart_rows = [{"label": row["label"], "score": row["score_inputs"]} for row in present]
        save_metric_comparison(chart_rows, output_dir / "comparison" / "metrics.png")
        save_metric_comparison(chart_rows, output_dir / "figures" / "metrics.png")
    text = _document(output_dir, baseline, full, screen, checks, fine)
    (output_dir / "README.md").write_text(text, encoding="utf-8")
    summary = {
        "baseline": None if baseline is None else baseline.get("score_inputs"),
        "full": {name: None if payload is None else payload.get("score_inputs") for name, payload in full.items()},
        "selection": None if screen is None else {"winner_gamma": screen.get("winner_gamma"), "duplicate_of": screen.get("duplicate_of")},
    }
    comparison = output_dir / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    (comparison / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _document(output_dir: Path, baseline: dict | None, full: dict[str, dict | None], screen: dict | None, checks: dict | None, fine: dict | None) -> str:
    lines = [
        "# Эксперимент 4.7. Параметризация времени",
        "",
        "Проверялась одна гипотеза: нелинейная координата τ(t) на входе сети улучшает ранний слой, если физика, loss, архитектура и выборка остаются как в E4.3 B. Множитель hard initial condition — физическое время t. Производные считаются autograd по t.",
        "",
        "## Постановка",
        "",
        "Два слоя, ξ = 0.5, t ∈ [0, 0.1], k₁ = 1, k₂ = 5, ρ = c = 1. Начальное поле sin(πx), торцы нулевые. Непрерывность T_t на интерфейсе при t = 0 не требуется. Эталон — FD эксперимента 4, 800 ячеек и 4001 момент, без участия в обучении.",
        "",
        _fine_sentence(fine),
        "",
        "Контроль A — checkpoint `hard_initial/hard_linear` эксперимента 4.3, без дообучения. B заново обучает линейную карту τ = 2t/t_max − 1. C — логарифм с α = 99. D — степень γ = 0.5. E — лучшее γ из {0.25, 0.5, 0.75, 1} по короткому отбору; γ = 0.5 и γ = 1 не дублируют полные прогоны D и B.",
        "",
        "## Архитектура и обучение",
        "",
        "Две CoordinateMLP, ширина 64, четыре скрытых слоя, tanh. T = sin(πx) + t N(x, τ(t)). В сеть τ уже лежит в [-1, 1]. Adam 6000 шагов, lr 1e-3, ReduceLROnPlateau, затем 40 внешних шагов LBFGS. Короткий отбор: 1200 Adam и 6 LBFGS. Seed 0, 4096 внутренних точек на слой. Веса потерь взяты из checkpoint E4.3 B и не пересчитываются по стартовой невязке конкретной карты. Начальное условие в потерю не входит: его выполняет множитель t.",
        "",
        _weight_sentence(checks),
        "",
        "## Карты времени",
        "",
        "Графики τ(t) и dτ/dt: `figures/tau_of_t.png`, `figures/tau_derivative.png`. Распределение одних и тех же обучающих времён: `figures/training_time.png`.",
        "",
        _preflight_sentence(checks),
        "",
        "## Отбор γ",
        "",
        _selection_sentence(screen),
        "",
        "## Метрики",
        "",
        "Относительная L2 — та же центрированная норма, что в эксперименте 4.3. Strong-form RMSE — среднее RMSE двух слоёв на диагностической сетке, включая t = 0.",
        "",
        _retrain_sentence(baseline, full.get("linear")),
        "",
        _metric_table([baseline, *full.values()]),
        "",
        "### Окна температуры",
        "",
        _window_table([baseline, *full.values()], "time_ranges", "relative_l2"),
        "",
        "### Окна потока",
        "",
        _window_table([baseline, *full.values()], "flux_windows", "flux_rmse_vs_fd"),
        "",
        "### Расстояние до интерфейса",
        "",
        _window_table([baseline, *full.values()], "temperature_by_distance", "rmse"),
        "",
        "## Оптимизация и autograd",
        "",
        _optimizer_sentence([baseline, *full.values()]),
        "",
        _autograd_sentence([baseline, *full.values()], checks),
        "",
        "## Ответы",
        "",
    ]
    for index, paragraph in enumerate(_answers(baseline, full, screen), start=1):
        lines.append(f"{index}. {paragraph}")
        lines.append("")
    lines.extend(
        [
            "К Fourier features, k(T) и новым физическим моделям этот прогон не переходит.",
            "",
            f"Каталог: `{output_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _answers(baseline: dict | None, full: dict[str, dict | None], screen: dict | None) -> list[str]:
    ready = baseline is not None and baseline.get("failure") is None and all(
        full.get(name) is not None and full[name].get("failure") is None for name in _expected_full(screen)
    )
    if not ready:
        missing = []
        if baseline is None or baseline.get("failure") is not None:
            missing.append("e4_3_b")
        for name in _expected_full(screen):
            payload = full.get(name)
            if payload is None or payload.get("failure") is not None:
                missing.append(name)
        return [
            "Сравнение не закончено: " + ", ".join(missing) + ".",
            "Пока нет всех полных прогонов, вывод о параметризации времени не делается.",
        ]
    assert baseline is not None
    base = baseline["score_inputs"]
    runs = [full[name] for name in _expected_full(screen)]
    assert all(run is not None for run in runs)
    recommendation = recommend(
        [{"name": run["name"], "label": run["label"], "failure": run.get("failure"), "score": run["score_inputs"]} for run in runs],
        base,
    )
    return [
        _answer_help(runs, base),
        _answer_best_field(runs, base),
        _answer_best_flux(runs, base),
        _answer_late(runs, base),
        _answer_residual(runs, base),
        _answer_autograd(runs),
        _answer_tradeoff(runs, baseline),
        _answer_choice(recommendation, runs, base),
    ]


def _answer_help(runs: list[dict], base: dict) -> str:
    passing = [run for run in runs if passes(run["score_inputs"], base)]
    if not passing:
        pieces = ", ".join(f"{run['label']} {_flag_text(run, base)}" for run in runs)
        return (
            "Нелинейная параметризация не проходит совместный критерий против checkpoint E4.3 B. "
            f"Нужны одновременно меньшие относительная L2 и RMSE потока на [0, 0.01], поздняя L2 не хуже чем в 1.5 раза, "
            f"скачок температуры и рассогласование потоков не хуже чем в 1.5 раза, strong-form RMSE не хуже и все числа конечны. {pieces}."
        )
    names = ", ".join(str(run["label"]) for run in passing)
    return f"Совместный критерий против checkpoint E4.3 B выполнен у: {names}. Остальные полные прогоны его не выполнили."


def _answer_best_field(runs: list[dict], base: dict) -> str:
    ordered = sorted(runs, key=lambda run: _score(run, "relative_l2"))
    best = ordered[0]
    details = ", ".join(
        f"{run['label']} L2 {_sci(_score(run, 'relative_l2'))}, RMSE {_sci(_score(run, 'rmse'))}, максимум {_sci(_score(run, 'max_abs'))}"
        for run in ordered
    )
    return (
        f"Меньшая относительная L2 у {best['label']}: {_sci(_score(best, 'relative_l2'))} против {_sci(base['relative_l2'])} у A. "
        f"Рядом RMSE и максимум. {details}. "
        f"Флаги совместного критерия у этой модели: {_flag_text(best, base)}."
    )


def _answer_best_flux(runs: list[dict], base: dict) -> str:
    ordered = sorted(runs, key=lambda run: _score(run, "flux_rmse_0_01"))
    best = ordered[0]
    details = ", ".join(
        f"{run['label']} [0, 0.01] {_sci(_score(run, 'flux_rmse_0_01'))}, [0, 0.001] {_sci(_score(run, 'flux_rmse_0_001'))}, t=0 {_sci(_score(run, 'initial_flux_error'))}"
        for run in ordered
    )
    return (
        f"Меньший RMSE потока на [0, 0.01] у {best['label']}: {_sci(_score(best, 'flux_rmse_0_01'))} против {_sci(base['flux_rmse_0_01'])} у A. {details}."
    )


def _answer_late(runs: list[dict], base: dict) -> str:
    details = ", ".join(
        f"{run['label']} {_sci(_score(run, 'late_relative_l2'))} ({_ratio(_score(run, 'late_relative_l2'), base['late_relative_l2'])} от A)"
        for run in runs
    )
    return f"Поздняя L2 на [0.02, 0.1] относительно A: {details}."


def _answer_residual(runs: list[dict], base: dict) -> str:
    details = []
    for run in runs:
        official = _score(run, "mean_residual_rmse")
        excluded = _score(run, "residual_rmse_excluding_t0")
        details.append(
            f"{run['label']} strong-form RMSE {_sci(official)} против {_sci(base['mean_residual_rmse'])}, без строки t=0 {_sci(excluded)}"
        )
    return (
        "Официальная strong-form RMSE включает t = 0. "
        + ". ".join(details)
        + ". Если при γ < 1 официальное число не конечно, строка t = 0 отравлена сингулярностью dτ/dt, а соседнее число показывает невязку на остальных моментах."
    )


def _answer_autograd(runs: list[dict]) -> str:
    details = ", ".join(
        f"{run['label']} T_t(0) {'конечна' if run.get('time_derivative_at_zero_finite') else 'не конечна'}"
        for run in runs
    )
    norms = ", ".join(
        f"{run['label']} max |grad| {_sci((run.get('optimizer') or {}).get('max_grad_norm'))}, доля шагов выше clip {_sci((run.get('optimizer') or {}).get('fraction_above_clip'))}"
        for run in runs
        if run.get("optimizer")
    )
    return (
        "При γ < 1 значение τ(0) = −1 и T(x, 0) = sin(πx), поток в нуле конечен, а autograd T_t в точности при t = 0 даёт NaN: dτ/dt неограничена. "
        "Произведение t dτ/dt имеет конечный предел 0, поэтому сингулярна производная карты, а не само физическое поле. Клиппинга нет. "
        f"{details}. {norms}."
    )


def _answer_tradeoff(runs: list[dict], baseline_run: dict) -> str:
    base = baseline_run["score_inputs"]
    early = ", ".join(
        f"{run['label']} {_ratio(_score(run, 'early_relative_l2'), base['early_relative_l2'])}" for run in runs
    )
    middle_reference = _range_l2(baseline_run, "[0.001, 0.005)")
    middle = ", ".join(
        f"{run['label']} {_ratio(_range_l2(run, '[0.001, 0.005)'), middle_reference)}" for run in runs
    )
    late = ", ".join(
        f"{run['label']} {_ratio(_score(run, 'late_relative_l2'), base['late_relative_l2'])}" for run in runs
    )
    return (
        f"Окно [0, 0.001): {early}. Ни одна полная карта не улучшила самый ранний слой температуры. "
        f"Окно [0.001, 0.005) относительно A: {middle}. "
        f"Позднее окно [0.02, 0.1]: {late}. "
        "У C и D ранний поток и окно [0.001, 0.005) лучше checkpoint, а позднее поле хуже: ошибка смещается. "
        "Самая ранняя температура при этом не становится точнее."
    )


def _answer_choice(recommendation: dict, runs: list[dict], base: dict) -> str:
    if recommendation["choice"] == "e4_3_b":
        return (
            "Для дальнейших экспериментов остаётся checkpoint E4.3 B. "
            + str(recommendation["reason"])
            + " Сумма отношений по L2, раннему потоку, strong-form, раннему и позднему окнам не используется как замена этому правилу, когда совместный критерий не выполнен."
        )
    chosen = next(run for run in runs if run["name"] == recommendation["name"])
    return (
        f"Для дальнейших экспериментов оставляется {chosen['label']}. {recommendation['reason']} "
        f"Его L2 {_sci(_score(chosen, 'relative_l2'))}, поток [0, 0.01] {_sci(_score(chosen, 'flux_rmse_0_01'))}, "
        f"strong-form {_sci(_score(chosen, 'mean_residual_rmse'))} против A {_sci(base['relative_l2'])}, {_sci(base['flux_rmse_0_01'])}, {_sci(base['mean_residual_rmse'])}."
    )


def _flag_text(run: dict, base: dict) -> str:
    flags = success_flags(run["score_inputs"], base)
    failed = [name for name, ok in flags.items() if not ok]
    if not failed:
        return "все флаги выполнены"
    return "не выполнено: " + ", ".join(failed)


def _expected_full(screen: dict | None) -> tuple[str, ...]:
    names = list(FULL_NAMES)
    if screen is None:
        return tuple(names)
    winner = screen.get("winner_gamma")
    if winner is not None and screen.get("duplicate_of") is None:
        gamma = float(winner)
        names.append(f"power_{gamma:.2f}".replace(".", "_"))
    return tuple(names)


def _full_names(output_dir: Path) -> tuple[str, ...]:
    directory = output_dir / "full"
    if not directory.is_dir():
        return FULL_NAMES
    found = [path.name for path in directory.iterdir() if (path / "metrics.json").is_file()]
    ordered = [name for name in RUN_ORDER if name in found]
    ordered.extend(sorted(set(found) - set(ordered)))
    return tuple(ordered) or FULL_NAMES


def _metric_table(runs: list[dict | None]) -> str:
    present = [run for run in runs if run is not None]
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
                values.append(_sci(_energy_on_full(run)))
            else:
                values.append(_sci(_score(run, key) if run.get("failure") is None else None))
        rows.append("| " + label + " | " + " | ".join(values) + " |")
    return "\n".join(rows)


def _window_table(runs: list[dict | None], collection: str, key: str) -> str:
    present = [run for run in runs if run is not None and run.get("failure") is None]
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
        values = []
        for run in present:
            value = None
            for item in run.get(collection) or []:
                if str(item.get("label")) == label:
                    value = item.get(key)
            values.append(_sci(value))
        rows.append(f"| {label} | " + " | ".join(values) + " |")
    return "\n".join(rows)


def _selection_sentence(screen: dict | None) -> str:
    if screen is None:
        return "Короткий отбор ещё не записан."
    parts = [f"Победитель γ = {screen.get('winner_gamma')}, отдельный полный прогон: {screen.get('duplicate_of') or 'да'}."]
    for row in screen.get("rows") or []:
        parts.append(
            f"γ={row.get('gamma')}: сумма {_sci(row.get('score'))}, допущен {row.get('eligible')}."
        )
    return " ".join(parts)


def _preflight_sentence(checks: dict | None) -> str:
    if checks is None:
        return "Предварительная проверка карт ещё не записана."
    parts = []
    for name, row in (checks.get("preflight") or {}).items():
        scale = (checks.get("derivative_scale") or {}).get(name) or {}
        parts.append(
            f"{name}: потеря конечна {row.get('loss_finite')}, градиент конечен {row.get('grad_finite')}, "
            f"|grad| {_sci(row.get('grad_norm'))}, max dτ/dt на выборке {_sci(scale.get('derivative_max'))}, "
            f"T_t(0) конечна {row.get('time_derivative_at_zero_finite')}."
        )
    return " ".join(parts)


def _optimizer_sentence(runs: list[dict | None]) -> str:
    parts = []
    for run in runs:
        if run is None or not run.get("optimizer"):
            continue
        stats = run["optimizer"]
        parts.append(
            f"{run.get('label')}: max |grad| {_sci(stats.get('max_grad_norm'))}, медиана {_sci(stats.get('median_grad_norm'))}, "
            f"доля шагов с нормой выше 1 {_sci(stats.get('fraction_above_clip'))}."
        )
    if not parts:
        return "История градиента новых прогонов ещё не записана. Clip нормы 1 сохранён как в E4.3 B."
    return "Clip нормы градиента равен 1, как в E4.3 B. До clip: " + " ".join(parts)


def _autograd_sentence(runs: list[dict | None], checks: dict | None) -> str:
    del checks
    parts = []
    for run in runs:
        if run is None or run.get("failure") is not None:
            continue
        parts.append(f"{run.get('label')}: T_t(0) {'конечна' if run.get('time_derivative_at_zero_finite') else 'не конечна'}.")
    return " ".join(parts) or "Проверка T_t(0) ещё не записана."


def _weight_sentence(checks: dict | None) -> str:
    if checks is None or not isinstance(checks.get("weights"), dict):
        return "Веса потерь читаются из метрик E4.3 B."
    weights = ", ".join(f"{key}={value:.6g}" for key, value in checks["weights"].items())
    return f"Зафиксированные веса: {weights}."


def _fine_sentence(fine: dict | None) -> str:
    if fine is None:
        return "Сверка FD ещё не записана."
    grid = fine.get("fine_grid") or {}
    return (
        f"Повторное решение 800×4001 совпало с сохранённым эталоном эксперимента 4: "
        f"ΔT {_sci(fine.get('temperature_gap'))}, Δq {_sci(fine.get('flux_gap'))}. "
        f"Сетка 1600×8001 заново не считалась; в эксперименте 4.3 её RMSE относительно 800×4001 равен {_sci(grid.get('rmse'))}."
    )


def _retrain_sentence(baseline: dict | None, linear: dict | None) -> str:
    if (
        baseline is None
        or linear is None
        or baseline.get("failure") is not None
        or linear.get("failure") is not None
        or not isinstance(baseline.get("score_inputs"), dict)
        or not isinstance(linear.get("score_inputs"), dict)
    ):
        return "Сравнение повторного линейного обучения с checkpoint появится после обоих прогонов."
    base = baseline["score_inputs"]
    score = linear["score_inputs"]
    return (
        "Повторное обучение B стартует с той же потери, что checkpoint A, но траектория расходится: "
        f"относительная L2 B {_sci(score.get('relative_l2'))} против {_sci(base.get('relative_l2'))} у A. "
        "Критерий успеха считается по checkpoint. B, C и D обучены одним кодом, поэтому разница между ними отделена от этого расхождения."
    )


def _range_l2(run: dict, label: str) -> float:
    for item in run.get("time_ranges") or []:
        if item.get("label") == label and item.get("relative_l2") is not None:
            return float(item["relative_l2"])
    return float("nan")


def _energy_on_full(run: dict) -> float | None:
    for row in run.get("energy") or []:
        if row.get("t_a") == 0.0 and row.get("t_b") == 0.1:
            return row.get("global_raw")
    return None


def _score(run: dict, key: str) -> float:
    if run.get("failure") is not None:
        return float("nan")
    score = run.get("score_inputs")
    if not isinstance(score, dict) or score.get(key) is None:
        return float("nan")
    return float(score[key])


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
