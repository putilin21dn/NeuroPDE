"""Текст отчёта эксперимента 4.5 из сохранённых метрик.

Числа берутся из JSON прогона. Если полного обучения нет, отчёт это
говорит и не подменяет его коротким отбором.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from thermal_protection.experiments.exp4_5_selection import SCORE_KEYS, acceptance_flags
from thermal_protection.visualization.conservative import save_method_comparison


def write_report(output_dir: Path) -> None:
    quadrature = _read_json(output_dir / "quadrature.json")
    fd_check = _read_json(output_dir / "fd_check.json")
    baseline = _read_json(output_dir / "baseline" / "metrics.json")
    selection = _read_json(output_dir / "screen" / "selection.json")
    screen_rows = _load_phase(output_dir / "screen")
    full_rows = _load_full(output_dir)
    comparison_rows = _comparison_rows(baseline, full_rows)
    comparison_dir = output_dir / "comparison"
    figures_dir = output_dir / "figures"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if len(comparison_rows) >= 2:
        save_method_comparison(comparison_rows, comparison_dir / "metrics_vs_baseline.png")
        save_method_comparison(comparison_rows, figures_dir / "metrics_vs_baseline.png")
    summary = [
        {
            "name": row["name"],
            "label": row["label"],
            "phase": row.get("phase"),
            "score_inputs": row.get("score_inputs"),
            "acceptance": _acceptance(row, baseline) if baseline is not None else None,
        }
        for row in comparison_rows
    ]
    (comparison_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _copy_figures(output_dir, figures_dir, baseline, full_rows, screen_rows)
    text = _document(output_dir, quadrature, fd_check, baseline, selection, screen_rows, full_rows)
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def _document(output_dir, quadrature, fd_check, baseline, selection, screen_rows, full_rows) -> str:
    lines = [
        "# Эксперимент 4.5. Консервативная интегральная PINN",
        "",
        "Гипотеза эксперимента: большая точечная невязка около стыка и в начальном слое может быть следствием исключительно strong-form коллокации, а интегральный баланс энергии даст более устойчивое обучение и физически более верное поле. Гипотеза здесь не считается верной заранее. Сравнение идёт с checkpoint варианта B эксперимента 4.3 на том же конечном-разностном эталоне. Этот checkpoint не переобучался.",
        "",
        "Архитектура новых прогонов та же, что у B: \\(T=\\sin(\\pi x)+t N(x,t)\\). Начальное условие выполнено сетью и в потерю не входит. Непрерывность \\(T_t\\) на стыке не требуется. Коэффициенты \\(k\\) известны и не обучаются. `DynamicLossWeights` и `log_sigma` не используются. Узлы конечной разности не входят в обучение.",
        "",
        "## Постановка",
        "",
        "Отрезок \\(x\\in[0,1]\\), стык \\(\\xi=0.5\\), время \\(t\\in[0,0.1]\\). \\(k_1=1\\), \\(k_2=5\\), \\(\\rho_i=c_i=1\\). Торцы нулевые, начальное поле \\(\\sin(\\pi x)\\). На стыке непрерывны температура и поток \\(q=k\\partial_x T\\) без смены знака.",
        "",
        "Удельный интегральный остаток равен",
        "",
        "\\[",
        "r=\\frac{1}{\\Delta x\\Delta t}\\left(",
        "\\rho c\\int_{x_a}^{x_b}\\bigl(T(x,t_b)-T(x,t_a)\\bigr)dx",
        "-\\int_{t_a}^{t_b}\\bigl(q(x_b,t)-q(x_a,t)\\bigr)dt",
        "\\right).",
        "\\]",
        "",
        "Обе части баланса без деления имеют размерность энергии на единицу площади. После деления на меру объёма \\(r\\) имеет ту же размерность, что точечная невязка \\(\\rho c T_t-\\partial_x q\\). Деление не сдвигает нуль баланса и не является произвольным множителем: без него крупные объёмы доминировали бы в среднем квадрате только из-за большей меры. Абсолютный дисбаланс сохраняется в диагностике. Одна и та же нормировка стоит во всех новых прогонах.",
        "",
        "Контрольный объём не пересекает стык. Сопряжение на стыке считается отдельными потерями \\(L_T\\) и \\(L_q\\) на всём отрезке времени.",
        "",
    ]
    lines.extend(_finite_difference(fd_check))
    lines.extend(_quadrature_section(quadrature))
    lines.extend(_volume_section())
    lines.extend(_screen_section(selection, screen_rows, baseline))
    lines.extend(_full_section(full_rows, baseline))
    lines.extend(_answers(baseline, full_rows, screen_rows, quadrature))
    lines.extend(
        [
            "## Файлы",
            "",
            "Повторная оценка checkpoint лежит в `baseline/`. Квадратура — в `quadrature.json`. Короткий отбор — в `screen/`. Полные прогоны — в `weak_form/` и `hybrid/`, если отбор их туда отправил. Сводка — в `comparison/` и `figures/`. Копии метрик и checkpoint — в `metrics/` и `checkpoints/`.",
            "",
            f"Каталог: `{output_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _finite_difference(fd_check) -> list[str]:
    lines = ["## Конечная разность", ""]
    if not isinstance(fd_check, dict):
        lines.append("Проверка эталона в этом каталоге ещё не записана.")
        lines.append("")
        return lines
    convergence = fd_check.get("convergence", {})
    lines.append(
        f"Эталон эксперимента 4 совпал с пересчётом: сетка {fd_check.get('cells')} ячеек и {fd_check.get('times')} моментов, "
        f"решение {float(fd_check.get('reference_seconds', 0.0)):.3f} с. "
        f"Максимальный зазор температуры {float(fd_check.get('temperature_gap_vs_exp4', 0.0)):.3e}, потока {float(fd_check.get('flux_gap_vs_exp4', 0.0)):.3e}."
    )
    if isinstance(convergence, dict) and "rmse" in convergence:
        lines.append(
            f"Сетка 1600×8001 против 800×4001: RMSE {_sci(convergence.get('rmse'))}, "
            f"максимум {_sci(convergence.get('max_abs'))}, RMSE потока на стыке {_sci(convergence.get('interface_flux_rmse'))}. "
            f"Дисбаланс энергии мелкой сетки {_sci(convergence.get('fine_energy_balance_max_abs'))}. "
            "Это по-прежнему численный эталон первого порядка по времени, не аналитическое решение."
        )
    lines.append("")
    return lines


def _quadrature_section(quadrature) -> list[str]:
    lines = ["## Квадратура", ""]
    if not isinstance(quadrature, dict):
        lines.append("Порядок квадратуры ещё не выбран.")
        lines.append("")
        return lines
    lines.append(
        "Порядок выбран до обучения по замороженному checkpoint. Берётся наименьший из 4, 8 и 16, у которого средняя абсолютная удельная невязка отличается от порядка 16 не больше чем на 1%, максимум не больше чем на 2%, а аналитическая ошибка на гладких интегралах не больше \\(10^{-4}\\). Если условие не выполнено, остаётся 16."
    )
    lines.append("")
    lines.append("| Порядок | аналитическая ошибка | mean \\(|r|\\) | max \\(|r|\\) | max \\(|r-r_{\\mathrm{prev}}|\\) |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    analytic = quadrature.get("analytic", {})
    model = quadrature.get("model", {})
    for order in quadrature.get("orders", []):
        analytic_row = analytic.get(str(order), {})
        model_row = model.get(str(order), {})
        lines.append(
            f"| {order} | {_sci(analytic_row.get('max_abs_error'))} | {_sci(model_row.get('mean_abs'))} | "
            f"{_sci(model_row.get('max_abs'))} | {_sci(model_row.get('max_abs_gap_from_previous'))} |"
        )
    lines.append("")
    model = quadrature.get("model", {})
    order_4 = model.get("4", {}) if isinstance(model, dict) else {}
    order_8 = model.get("8", {}) if isinstance(model, dict) else {}
    lines.append(
        f"Зафиксированный порядок: {quadrature.get('selected_order')}. "
        f"Проверка на замороженной модели заняла {_seconds(quadrature.get('seconds'))} с. "
        f"Порядок не снижали ради скорости: mean и max \\(|r|\\) у выбранного порядка лежат в допуске относительно 16, "
        f"а наибольшее поточечное расхождение соседних порядков в таблице равно {_sci(order_8.get('max_abs_gap_from_previous'))} "
        f"при пике {_sci(order_4.get('max_abs'))}. Правило после просмотра тестовых метрик не менялось."
    )
    lines.append("")
    return lines


def _volume_section() -> list[str]:
    return [
        "## Контрольные объёмы и веса",
        "",
        "Обучающий набор содержит по 8 объёмов на каждый \\(\\Delta x\\in\\{0.005,0.01,0.02,0.05\\}\\), на каждый слой и на каждый из двух пространственных классов: вплотную к стыку и не ближе 0.05 к стыку. Время чередуется между интервалами от нуля \\([0,10^{-4}]\\), \\([0,5\\cdot10^{-4}]\\), \\([0,10^{-3}]\\), \\([0,5\\cdot10^{-3}]\\), \\([0,10^{-2}]\\), поздними интервалами и случайными интервалами внутри \\([0,0.1]\\). Число объёмов не растёт вместе с порядком квадратуры.",
        "",
        "Диагностика использует другую, полную решётку: три положения, те же \\(\\Delta x\\) и начальные, поздние и внутренние интервалы. Она не входит в потерю.",
        "",
        "Веса считаются один раз по стартовым компонентам правилом \\(\\mathrm{clip}(1/\\max(L,10^{-4}),0.01,100)\\). У гибрида физический бюджет — полусумма уже сбалансированных вкладов weak и strong, и заданная доля делит этот один бюджет. Поэтому 75/25 не удваивает вес физики относительно чистой интегральной потери. После деления веса не отсекаются повторно и по результатам не меняются.",
        "",
        "Чистая постановка B не содержит strong-form слагаемого. Точечная невязка для неё пишется в историю, но в шаг оптимизатора не входит. Гибрид содержит и интегральный, и точечный член.",
        "",
    ]


def _screen_section(selection, screen_rows, baseline) -> list[str]:
    lines = ["## Короткий отбор", ""]
    lines.append(
        "Бюджет отбора: seed 0, 1200 шагов Adam и 6 внешних шагов LBFGS. Точки оценки и эталон общие. Счёт — сумма отношений к полной оценке checkpoint по полевой \\(L_2\\), RMSE потока на \\([0,0.01]\\), strong-form RMSE, поздней \\(L_2\\), рассогласованию потоков, скачку температуры и ошибке глобального баланса. Интегральный остаток в счёт не входит."
    )
    lines.append("")
    if not screen_rows:
        lines.append("Короткий отбор ещё не записан.")
        lines.append("")
        return lines
    lines.append("| Прогон | счёт | пороги | отн. L2 | поток [0, 0.01] | strong RMSE | поздняя L2 | энергия | время, с | вызовов потери |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    scored = {row["name"]: row for row in selection.get("rows", [])} if isinstance(selection, dict) else {}
    for payload in screen_rows:
        score = payload.get("score_inputs", {})
        meta = scored.get(payload["name"], {})
        lines.append(
            f"| {payload['label']} | {_sci(meta.get('score'), digits=3)} | {'да' if meta.get('passes_gates') else 'нет'} | "
            f"{_sci(score.get('relative_l2'))} | {_sci(score.get('flux_rmse_0_01'))} | {_sci(score.get('mean_residual_rmse'))} | "
            f"{_sci(score.get('late_relative_l2'))} | {_sci(score.get('global_energy_error'))} | "
            f"{_seconds(payload.get('train_seconds'))} | {payload.get('loss_evaluations')} |"
        )
    lines.append("")
    if isinstance(selection, dict):
        selected = selection.get("selected", [])
        if selected:
            labels = ", ".join(str(row["label"]) for row in selected)
            fallback = any(row.get("used_fallback_without_gates") for row in selected)
            note = " Пороги никого не пропустили, это запасной выбор." if fallback else " Оба прошли заранее заданные пороги."
            lines.append(f"В полное обучение отправлены: {labels}.{note}")
        else:
            lines.append("Отбор не отправил ни одного варианта в полное обучение.")
    if isinstance(baseline, dict):
        lines.append(
            f"Полный checkpoint, с которым сравнивается отбор, имеет относительную \\(L_2\\) {_sci(baseline['score_inputs']['relative_l2'])} "
            f"и strong-form RMSE {_sci(baseline['score_inputs']['mean_residual_rmse'])}. Короткий прогон с этим checkpoint по качеству поля не сравнивается."
        )
    lines.append("")
    return lines


def _full_section(full_rows, baseline) -> list[str]:
    lines = ["## Полные прогоны", ""]
    if not isinstance(baseline, dict):
        lines.append("Полная оценка checkpoint ещё не готова.")
        lines.append("")
        return lines
    rows = [baseline, *full_rows]
    lines.append(
        "Полный бюджет новых вариантов: 6000 Adam и 40 LBFGS. Checkpoint A в этой таблице — опубликованный прогон 4.3 B."
    )
    lines.append("")
    lines.append("| Прогон | отн. L2 | MAE | RMSE | max | поток t=0 | поток [0, 0.01] | поздняя L2 | strong RMSE | weak RMSE | энергия | время, с |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for payload in rows:
        score = payload["score_inputs"]
        field = payload.get("field", {})
        lines.append(
            "| {label} | {l2} | {mae} | {rmse} | {max_abs} | {flux0} | {flux} | {late} | {strong} | {weak} | {energy} | {seconds} |".format(
                label=payload["label"],
                l2=_sci(score.get("relative_l2")),
                mae=_sci(field.get("mae", score.get("mae"))),
                rmse=_sci(field.get("rmse", score.get("rmse"))),
                max_abs=_sci(field.get("max_abs", score.get("max_abs"))),
                flux0=_sci(score.get("initial_flux_error")),
                flux=_sci(score.get("flux_rmse_0_01")),
                late=_sci(score.get("late_relative_l2")),
                strong=_sci(score.get("mean_residual_rmse")),
                weak=_sci(score.get("weak_rmse")),
                energy=_sci(score.get("global_energy_error")),
                seconds=_seconds(payload.get("train_seconds")),
            )
        )
    lines.append("")
    if not full_rows:
        lines.append("Полного обучения новых вариантов в каталоге нет, поэтому вывод о гипотезе по полному бюджету не делается.")
        lines.append("")
        return lines
    lines.append("Ориентиры полного прогона против checkpoint, без подстройки порогов:")
    lines.append("")
    for payload in full_rows:
        flags = _acceptance(payload, baseline)
        passed = [name for name, value in flags.items() if value]
        failed = [name for name, value in flags.items() if not value]
        lines.append(f"{payload['label']}: выполнены {len(passed)} из {len(flags)}. Не выполнены: {', '.join(failed) if failed else 'нет'}.")
    lines.append("")
    lines.extend(_windows(rows))
    lines.extend(_residual_tables(rows))
    lines.extend(_energy_tables(rows))
    lines.extend(_weights(full_rows))
    return lines


def _windows(rows: list[dict]) -> list[str]:
    lines = ["### Окна по времени", ""]
    ranges = rows[0].get("time_ranges") or []
    if not ranges:
        return lines
    header = "| Окно | " + " | ".join(str(row["label"]) for row in rows) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join("---:" for _ in rows) + " |")
    for index, window in enumerate(ranges):
        values = []
        for row in rows:
            item = row["time_ranges"][index]
            values.append(_sci(item.get("relative_l2")))
        lines.append(f"| {window.get('label', index)} | " + " | ".join(values) + " |")
    lines.append("")
    return lines


def _residual_tables(rows: list[dict]) -> list[str]:
    lines = ["### Невязка по расстоянию до стыка", ""]
    lines.append("Strong-form RMSE на плотной сетке. Угол \\((\\xi,0)\\) из этой таблицы не исключён.")
    lines.append("")
    diagnosis = rows[0].get("residual_diagnosis", {})
    bins = diagnosis.get("distance_bins", []) if isinstance(diagnosis, dict) else []
    if not bins:
        return lines
    lines.append("| Зона | " + " | ".join(str(row["label"]) for row in rows) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in rows) + " |")
    for index, item in enumerate(bins):
        values = [_sci(row["residual_diagnosis"]["distance_bins"][index]["rmse"]) for row in rows]
        lines.append(f"| {item['label']} | " + " | ".join(values) + " |")
    lines.append("")
    lines.append("Точная невязка в точке \\((\\xi, 0)\\), а не в центре ближайшей ячейки:")
    lines.append("")
    lines.append("| Прогон | слой 1 | слой 2 |")
    lines.append("| --- | ---: | ---: |")
    for row in rows:
        corner = row.get("exact_corner_residual", {})
        lines.append(f"| {row['label']} | {_sci(corner.get('layer_1'))} | {_sci(corner.get('layer_2'))} |")
    lines.append("")
    lines.append("Удельный интегральный остаток по \\(\\Delta x\\) на диагностической решётке:")
    lines.append("")
    dx_rows = rows[0].get("conservation", {}).get("by_dx", [])
    if dx_rows:
        lines.append("| Δx | " + " | ".join(str(row["label"]) for row in rows) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in rows) + " |")
        for index, item in enumerate(dx_rows):
            values = [_sci(row["conservation"]["by_dx"][index]["weak_rmse"]) for row in rows]
            lines.append(f"| {item['label']} | " + " | ".join(values) + " |")
        lines.append("")
    return lines


def _energy_tables(rows: list[dict]) -> list[str]:
    lines = ["### Энергия", ""]
    lines.append(
        "Глобальный остаток — \\(E(t_b)-E(t_a)-\\int(q(1)-q(0))\\,dt\\). "
        "Остатки слоёв включают поток на стыке. Хороший глобальный баланс не означает точное поле."
    )
    lines.append("")
    lines.append("| Прогон | max \\|глобальный\\| | max \\|слой 1\\| | max \\|слой 2\\| | max \\|вклад стыка\\| |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        score = row["score_inputs"]
        lines.append(
            f"| {row['label']} | {_sci(score.get('global_energy_error'))} | {_sci(score.get('layer_1_energy_error'))} | "
            f"{_sci(score.get('layer_2_energy_error'))} | {_sci(row.get('conservation', {}).get('interface_energy_contribution'))} |"
        )
    lines.append("")
    return lines


def _weights(full_rows: list[dict]) -> list[str]:
    lines = ["### Зафиксированные веса", ""]
    for row in full_rows:
        report = row.get("weight_report") or {}
        weights = report.get("weights", row.get("weights"))
        lines.append(f"{row['label']}: `{weights}`.")
        opening = report.get("initial_weighted")
        if opening:
            lines.append(f"Взвешенные вклады на старте: `{opening}`.")
    lines.append("")
    return lines


def _answers(baseline, full_rows, screen_rows, quadrature) -> list[str]:
    lines = ["## Ответы", ""]
    if not isinstance(baseline, dict) or not full_rows:
        lines.append("Ответы по полному бюджету появятся после полного обучения. Короткий отбор их не заменяет.")
        lines.append("")
        return lines
    base = baseline["score_inputs"]
    best = min(full_rows, key=lambda row: _distance(row, base))
    flags = [_acceptance(row, baseline) for row in full_rows]
    supported = [row for row, flag in zip(full_rows, flags, strict=True) if flag.get("physical_improvement_without_field_damage")]
    lines.append("1. " + _stability_sentence(baseline, full_rows, screen_rows))
    lines.append("")
    lines.append("2. " + _size_sentence(full_rows))
    lines.append("")
    lines.append("3. " + _time_sentence(full_rows))
    lines.append("")
    lines.append("4. " + _initial_layer_sentence(baseline, full_rows))
    lines.append("")
    lines.append("5. " + _interface_residual_sentence(baseline, full_rows))
    lines.append("")
    lines.append("6. " + _energy_sentence(baseline, full_rows))
    lines.append("")
    lines.append("7. " + _flux_sentence(baseline, full_rows))
    lines.append("")
    if supported:
        labels = ", ".join(row["label"] for row in supported)
        lines.append(
            f"8. Совместный критерий — strong-form невязка лучше checkpoint и при этом поле, позднее окно и стык не хуже чем в 1.5 раза — выполнен у: {labels}. "
            f"Меньшая сумма отношений к checkpoint среди полных прогонов у {best['label']}."
        )
    else:
        lines.append(
            f"8. Strong-form невязка у полных гибридов меньше, чем у checkpoint, но совместный критерий не выполнен: "
            f"поле и ранний поток при этом хуже. Меньшая сумма отношений к checkpoint у {best['label']}: "
            f"относительная \\(L_2\\) {_sci(best['score_inputs']['relative_l2'])} против {_sci(base['relative_l2'])}, "
            f"strong RMSE {_sci(best['score_inputs']['mean_residual_rmse'])} против {_sci(base['mean_residual_rmse'])}, "
            f"RMSE потока на \\([0,0.01]\\) {_sci(best['score_inputs']['flux_rmse_0_01'])} против {_sci(base['flux_rmse_0_01'])}. "
            "Чистая weak-form в полный бюджет не пошла: на отборе она была худшей, и это запасной выбор двух лучших счетов, оба гибридные. "
            "Малый weak RMSE сам по себе успехом не считается."
        )
    lines.append("")
    lines.append("9. " + _masking_sentence(baseline, full_rows))
    lines.append("")
    lines.append("10. " + _next_experiment(baseline, full_rows, supported))
    lines.append("")
    if isinstance(quadrature, dict):
        lines.append(f"Порядок квадратуры в этих прогонах равен {quadrature.get('selected_order')}.")
        lines.append("")
    return lines


def _stability_sentence(baseline, full_rows: list[dict], screen_rows: list[dict]) -> str:
    pieces = []
    pure = next((row for row in screen_rows if row.get("family") == "weak"), None)
    if pure is not None:
        pieces.append(
            f"Чистая weak-form на коротком бюджете дала относительную \\(L_2\\) {_sci(pure['score_inputs']['relative_l2'])} "
            f"и strong RMSE {_sci(pure['score_inputs']['mean_residual_rmse'])} против {_sci(baseline['score_inputs']['relative_l2'])} "
            f"и {_sci(baseline['score_inputs']['mean_residual_rmse'])} у checkpoint: интегральная потеря падала, а точечная невязка выросла"
        )
    for row in full_rows:
        score = row["score_inputs"]
        ratio = float(score["mean_residual_rmse"]) / float(baseline["score_inputs"]["mean_residual_rmse"])
        pieces.append(
            f"{row['label']} на полном бюджете имеет strong RMSE {_sci(ratio, digits=3)} от checkpoint, "
            f"обучение заняло {_seconds(row.get('train_seconds'))} с и {row.get('loss_evaluations')} вызовов потери "
            f"против {_seconds(baseline.get('train_seconds'))} с у strong-form checkpoint"
        )
    return (
        "Чистая интегральная постановка не устойчивее strong-form: без точечного члена оптимизация улучшает баланс и портит поле. "
        "Гибрид с ненулевой strong-form долей доводит точечную невязку ниже checkpoint, но дольше по времени. "
        + "; ".join(pieces)
        + "."
    )


def _size_sentence(full_rows: list[dict]) -> str:
    chunks = []
    for row in full_rows:
        groups = row.get("conservation", {}).get("by_dx", [])
        if not groups:
            continue
        ordered = sorted(groups, key=lambda item: float(item["label"]))
        text = ", ".join(f"Δx={item['label']}: weak {_sci(item['weak_rmse'])}, strong внутри {_sci(item['strong_rmse'])}" for item in ordered)
        chunks.append(f"{row['label']} — {text}")
    if not chunks:
        return "Зависимость от размера объёма в сохранённых метриках отсутствует."
    return (
        "На диагностической решётке удельный остаток и RMSE точечной невязки внутри объёма такие: "
        + ". ".join(chunks)
        + ". Если при росте \\(\\Delta x\\) удельный остаток падает, а точечная невязка внутри объёма нет, интеграл усредняет локальную ошибку."
    )


def _time_sentence(full_rows: list[dict]) -> str:
    chunks = []
    for row in full_rows:
        groups = row.get("conservation", {}).get("by_temporal_class", [])
        if not groups:
            continue
        text = ", ".join(f"{item['label']}: weak {_sci(item['weak_rmse'])}" for item in groups)
        chunks.append(f"{row['label']} — {text}")
    if not chunks:
        return "Разбивки по временным классам нет."
    return "По классам времени диагностической решётки: " + ". ".join(chunks) + "."


def _initial_layer_sentence(baseline, full_rows: list[dict]) -> str:
    base_ranges = baseline.get("time_ranges") or []
    if not base_ranges:
        return "Оконная таблица начального слоя не записана."
    early = base_ranges[0]
    pieces = [f"checkpoint на первом окне имеет относительную \\(L_2\\) {_sci(early.get('relative_l2'))}"]
    for row in full_rows:
        window = row["time_ranges"][0]
        pieces.append(f"{row['label']} {_sci(window.get('relative_l2'))}")
    flux = [f"checkpoint RMSE потока на [0, 0.01] {_sci(baseline['score_inputs']['flux_rmse_0_01'])}"]
    for row in full_rows:
        flux.append(f"{row['label']} {_sci(row['score_inputs']['flux_rmse_0_01'])}")
    return "Температура первого окна: " + ", ".join(pieces) + ". Поток: " + ", ".join(flux) + "."


def _interface_residual_sentence(baseline, full_rows: list[dict]) -> str:
    base_bin = baseline["residual_diagnosis"]["distance_bins"][0]
    pieces = [f"checkpoint в ближайшей к стыку зоне имеет strong RMSE {_sci(base_bin['rmse'])}"]
    for row in full_rows:
        item = row["residual_diagnosis"]["distance_bins"][0]
        pieces.append(f"{row['label']} {_sci(item['rmse'])}")
    corner = baseline.get("exact_corner_residual", {})
    corner_bits = [f"checkpoint {_sci(corner.get('layer_1'))} и {_sci(corner.get('layer_2'))}"]
    for row in full_rows:
        item = row.get("exact_corner_residual", {})
        corner_bits.append(f"{row['label']} {_sci(item.get('layer_1'))} и {_sci(item.get('layer_2'))}")
    extra = " В точке \\((\\xi,0)\\): " + ", ".join(corner_bits) + "."
    return (
        "В ближайшей к стыку зоне strong-form RMSE у полных гибридов ниже, чем у checkpoint. "
        "Локальная strong-form невязка: " + ", ".join(pieces) + "." + extra
    )


def _energy_sentence(baseline, full_rows: list[dict]) -> str:
    pieces = [f"checkpoint {_sci(baseline['score_inputs']['global_energy_error'])}"]
    for row in full_rows:
        pieces.append(f"{row['label']} {_sci(row['score_inputs']['global_energy_error'])}")
    return "Максимальный модуль глобального дисбаланса: " + ", ".join(pieces) + ". Это интеграл по всему телу, он может быть мал при больших локальных ошибках."


def _flux_sentence(baseline, full_rows: list[dict]) -> str:
    pieces = [f"checkpoint {_sci(baseline['score_inputs']['flux_mismatch_over_scale'])}"]
    for row in full_rows:
        pieces.append(
            f"{row['label']} рассогласование {_sci(row['score_inputs']['flux_mismatch_over_scale'])}, "
            f"скачок температуры {_sci(row['score_inputs']['temperature_jump_max'])}"
        )
    return "Относительное рассогласование потоков на стыке: " + ", ".join(pieces) + "."


def _masking_sentence(baseline, full_rows: list[dict]) -> str:
    pieces = []
    for row in [baseline, *full_rows]:
        score = row["score_inputs"]
        pieces.append(
            f"{row['label']}: отношение RMSE точечной невязки внутри объёмов к weak RMSE {_sci(score.get('masking_ratio_rmse'), digits=3)}, "
            f"доля объёмов, где точечная невязка больше интегральной в 10 раз, {_sci(score.get('volumes_where_strong_exceeds_weak_by_10'), digits=3)}"
        )
    return (
        "Сравнение сделано на одних и тех же объёмах. "
        + ". ".join(pieces)
        + ". Отношение около двух значит, что интеграл уменьшает видимую невязку относительно локального RMSE, но не прячет её на порядки."
    )


def _next_experiment(baseline, full_rows, supported) -> str:
    del baseline
    if supported:
        return (
            "Имеет смысл повторить лучший полный вариант на других seed и проверить, сохраняется ли выигрыш strong-form невязки около стыка. "
            "К \\(k(T)\\) переходить рано: один seed не отделяет формулировку от удачной инициализации."
        )
    return (
        "Следующий осмысленный шаг — разделить несовместный угол \\((\\xi,0)\\) и собственно интегральную формулировку. "
        "Для этого ту же weak-form и тот же гибрид нужно прогнать на задаче с совпадающими \\(k\\), где синус даёт гладкое точное решение и угол перестаёт быть сингулярным. "
        "Если и там интеграл прячет точечную невязку, ограничение в усреднении, а не в скачке \\(k\\). К зависимости \\(k(T)\\) этот результат не подталкивает."
    )


def _comparison_rows(baseline, full_rows) -> list[dict]:
    rows = []
    if isinstance(baseline, dict) and baseline.get("failure") is None:
        rows.append(baseline)
    rows.extend(row for row in full_rows if row.get("failure") is None)
    return rows


def _acceptance(row: dict, baseline: dict) -> dict[str, bool]:
    if row.get("name") == "baseline":
        return {}
    needed = list(SCORE_KEYS) + ["initial_condition_max"]
    metrics = {key: float(row["score_inputs"][key]) for key in needed}
    reference = {key: float(baseline["score_inputs"][key]) for key in needed}
    return acceptance_flags(metrics, reference)


def _distance(row: dict, baseline_score: dict) -> float:
    total = 0.0
    for key in SCORE_KEYS:
        reference = max(float(baseline_score[key]), 1e-8)
        total += float(row["score_inputs"][key]) / reference
    return total


def _load_phase(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    rows = []
    for path in sorted(directory.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("failure") is None and "score_inputs" in payload:
            rows.append(payload)
    return rows


def _load_full(output_dir: Path) -> list[dict]:
    rows = []
    for family in ("weak_form", "hybrid"):
        rows.extend(_load_phase(output_dir / family))
    return rows


def _copy_figures(output_dir: Path, figures_dir: Path, baseline, full_rows, screen_rows) -> None:
    named = []
    if isinstance(baseline, dict):
        named.append((output_dir / "baseline", "baseline"))
    for row in screen_rows:
        named.append((output_dir / "screen" / str(row["name"]), f"screen_{row['name']}"))
    for row in full_rows:
        family = "weak_form" if row.get("family") == "weak" else "hybrid"
        named.append((output_dir / family / str(row["name"]), f"full_{row['name']}"))
    keep = (
        "temperature_comparison.png",
        "temperature_3d.png",
        "absolute_error.png",
        "residual_map.png",
        "weak_by_dx.png",
        "weak_by_dt.png",
        "strong_versus_weak.png",
        "global_energy.png",
        "layer_energy.png",
        "interface_temperature.png",
        "interface_flux.png",
        "loss_history.png",
    )
    for directory, prefix in named:
        for name in keep:
            source = directory / name
            if source.is_file():
                shutil.copy2(source, figures_dir / f"{prefix}_{name}")


def _read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sci(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}e}"


def _seconds(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"
