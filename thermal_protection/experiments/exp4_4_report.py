"""Отчёт эксперимента 4.4 по сохранённым файлам.

Числа берутся из ``metrics.json``, ``selection.json`` и проверки эталона.
Порог доли суммы квадратов 0.5 выбирает формулировку «зона доминирует»
и не участвует в отборе. Исключение одной ячейки угла считается
несущественным для RMSE, если отношение RMSE без неё к полному RMSE
не меньше 0.95.
"""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.experiments.exp4_4_selection import SCORE_KEYS, composite_score

DOMINANT_SHARE = 0.5
SINGLE_CELL_RATIO = 0.95


def write_report(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Эксперимент 4.4. Локальное разрешение начального слоя около стыка",
        "",
        _introduction(),
        "",
        "## Постановка",
        "",
        _setup(),
        "",
    ]
    compatibility = _read_json(output_dir / "compatibility.json")
    convergence = _read_json(output_dir / "fd_convergence.json")
    lines.extend(_mathematics(compatibility))
    lines.extend(_architectures())
    lines.extend(_finite_difference(convergence))
    baselines = {
        "e4": _read_json(output_dir / "baseline" / "e4" / "metrics.json"),
        "e4_3_b": _read_json(output_dir / "baseline" / "e4_3_b" / "metrics.json"),
    }
    lines.extend(_baseline_section(baselines))
    selection = _read_json(output_dir / "screen" / "selection.json")
    lines.extend(_screen_section(selection))
    full_rows = _full_rows(output_dir)
    lines.extend(_full_section(full_rows, baselines.get("e4_3_b")))
    lines.extend(_answers(baselines, selection, full_rows))
    lines.extend(_files(output_dir))
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _introduction() -> str:
    return "\n".join(
        [
            "Эксперимент 4 дал полевую относительную \\(L_2 = 3.829 \\times 10^{-3}\\), но поток на стыке в момент \\(t = 0\\) у сети был около \\(-0.817\\) при нулевом потоке конечной разности. Эксперименты 4.1 и 4.2 не убрали этот начальный поток. Эксперимент 4.3 вшил \\(T(x, 0) = \\sin(\\pi x)\\) в архитектуру. Вариант B снизил относительную \\(L_2\\) до \\(9.636 \\times 10^{-4}\\), ошибку начального потока до \\(6.866 \\times 10^{-7}\\) и рассогласование потоков до \\(9.443 \\times 10^{-4}\\), но средняя плотная невязка выросла до \\(3.820 \\times 10^{-1}\\) против \\(1.800 \\times 10^{-2}\\) у baseline.",
            "",
            "Здесь проверяется, уменьшается ли эта невязка, если отдельно разрешить быстрое изменение около стыка в начале времени. Веса потерь по результатам не подбирались. Узлы конечной разности не входят в обучение. Предыдущие каталоги не перезаписывались: checkpoint экспериментов 4 и 4.3 только читаются.",
        ]
    )


def _setup() -> str:
    return "\n".join(
        [
            "Отрезок \\(x \\in [0, 1]\\), стык \\(\\xi = 0.5\\), время \\(t \\in [0, 0.1]\\).",
            "",
            "\\[",
            "\\rho_i c_i \\partial_t T_i = \\partial_x(k_i \\partial_x T_i).",
            "\\]",
            "",
            "\\(k_1 = 1\\), \\(k_2 = 5\\), \\(\\rho_i = c_i = 1\\). На торцах температура нулевая, начальное поле \\(\\sin(\\pi x)\\). На стыке непрерывны температура и поток \\(k \\partial_x T\\). Контактного сопротивления, излучения, пиролиза и химии нет. \\(k\\) известно и не обучается.",
            "",
            "Непрерывность \\(T_t\\) на стыке в потерю не входит. Внутри слоя при начальной кривизне синуса \\(T_{i,t}(x, 0) = k_i T_{0,xx}\\), и на стыке эти пределы отличаются в пять раз. Для \\(t > 0\\) сохраняются условия непрерывности температуры и потока.",
        ]
    )


def _mathematics(compatibility: dict | None) -> list[str]:
    lines = [
        "## Совместимость угла \\((\\xi, 0)\\)",
        "",
        "Начальный поток синуса на стыке равен нулю, потому что \\(T_{0,x}(\\xi) = \\pi \\cos(\\pi/2) = 0\\). Несовместны односторонние временные производные, если в тот же момент ещё сохраняется кривизна синуса. Гладкая сеть не может иметь два разных предела \\(T_t\\) в одной точке, поэтому классическая невязка не обнуляется сразу с обеих сторон в \\((\\xi, 0)\\). Это свойство постановки. Исключение одной точки из метрики ниже — только диагностика, не способ улучшить модель.",
        "",
    ]
    if compatibility is None:
        lines.append("Файл `compatibility.json` ещё не записан.")
        lines.append("")
        return lines
    lines.append(
        " ".join(
            [
                f"Локальные \\(T_t(\\xi, 0)\\): слой 1 {_sci(compatibility['local_time_derivative_layer_1'])},",
                f"слой 2 {_sci(compatibility['local_time_derivative_layer_2'])},",
                f"отношение {_sci(compatibility['time_derivative_ratio'])}.",
                f"Поток FD в нуле {_sci(compatibility['fd_interface_flux_at_0'])}.",
                f"Первый шаг \\(\\Delta t = {_sci(compatibility['fd_first_step_dt'])}\\):",
                f"скорость температуры стыка {_sci(compatibility['fd_first_step_interface_temperature_rate'])},",
                f"скорость потока {_sci(compatibility['fd_first_step_interface_flux_rate'])}.",
            ]
        )
    )
    lines.append("")
    return lines


def _architectures() -> list[str]:
    return [
        "## Архитектуры и коллокация",
        "",
        "Контроль A — checkpoint эксперимента 4, две `CoordinateMLP`. Контроль B — checkpoint варианта B эксперимента 4.3, \\(T = \\sin(\\pi x) + t N(x, t)\\). Оба не переобучались.",
        "",
        "Короткий отбор заново обучает опору B на том же бюджете, что и новые варианты: 1200 шагов Adam и 6 внешних шагов LBFGS, seed 0. Полный checkpoint с этим коротким прогоном не сравнивается. В полное обучение идут не больше двух конфигураций: 6000 Adam и 40 LBFGS. В каждой сети 4 скрытых слоя по 64 нейрона, `tanh`, Xavier. Бюджет точек — 4096 внутренних на слой, 512 на каждом торце и 512 на стыке.",
        "",
        "Вариант C оставляет архитектуру B и перераспределяет тот же бюджет. Доля 0.5 точек берётся из полосы ширины \\(\\varepsilon\\) у стыка, остальные — равномерно по слою. Для времени доля 0.5 берётся из \\([0, \\tau)\\), остальные — равномерно по \\([0, 0.1]\\). Заранее заданы \\(\\varepsilon \\in \\{0.02, 0.05, 0.1\\}\\) и \\(\\tau \\in \\{0.001, 0.005, 0.01\\}\\). Сравниваются только пространство, только время и оба сразу. Торцы остаются равномерными на всём отрезке. Отношение плотностей при доле 0.5 равно \\(1 + L_{\\mathrm{wide}} / L_{\\mathrm{narrow}}\\): для \\(\\varepsilon = 0.02\\) это 26, для \\(\\tau = 0.001\\) это 101. Доли после прогонов не менялись.",
        "",
        "Вариант D:",
        "",
        "\\[",
        "T_i(x, t) = \\sin(\\pi x) + t N_i(x, t) + t w_i(x) M_i(x, t),",
        "\\quad w_i(x) = \\exp\\bigl(-(x-\\xi)^2 / (2\\varepsilon^2)\\bigr).",
        "\\]",
        "",
        "\\(N\\) и \\(M\\) — два выхода одного ствола. Вариант E — отдельная сеть для \\(M\\) той же ширины. Окно и множитель \\(t\\) дают \\(S(x, 0) = 0\\) и затухание при удалении от стыка. Отдельной неизвестной температуры на стыке нет: обе стороны по-прежнему связываются потерями \\(\\Delta T\\) и \\(\\Delta q\\). Время сетей нормировано на \\([0, 0.1]\\), как у B. Уравнение пишется в физическом \\(t\\).",
        "",
        "Потеря B, C, D и E:",
        "",
        "\\[",
        "\\mathcal{L} = \\lambda_1 L_{PDE,1} + \\lambda_2 L_{PDE,2} + \\lambda_{bc} L_{BC} + \\lambda_T L_T + \\lambda_q L_q.",
        "\\]",
        "",
        "Штраф начального условия для этих вариантов не добавляется. Веса считаются один раз до цикла правилом \\(\\mathrm{clip}(1/\\max(L_i, 10^{-4}), 0.01, 100)\\) по стартовым невязкам этой конфигурации и этой коллокации. `DynamicLossWeights` и `log_sigma` не используются. Численные веса поэтому различаются, формула — нет.",
        "",
        "Счёт отбора — сумма семи отношений к короткой опоре B: средняя невязка, невязка окрестности \\(|x-\\xi| < 0.05\\) и \\(t < 0.01\\), полевая относительная \\(L_2\\), поздняя \\(L_2\\), RMSE потока на \\([0, 0.01]\\), относительное рассогласование потоков и ошибка потока в нуле. Пороги: обе невязки не хуже опоры, поле не хуже чем вдвое, поздняя \\(L_2\\), ранний поток и рассогласование не хуже чем в 1.5 раза, ошибка начального потока не больше 0.05. Развал сильнее чем в 10 раз в полное обучение не берётся, пока есть более спокойный кандидат. Если пороги никого не пропускают, это запасной выбор.",
        "",
    ]


def _finite_difference(convergence: dict | None) -> list[str]:
    lines = [
        "## Конечная разность",
        "",
        "Эталон — консервативная схема эксперимента 4: 800 ячеек, 4001 момент, неявный Эйлер, стык на грани, гармоническое среднее проводимостей. Реализация не менялась. Это численный эталон первого порядка по времени, не точное решение.",
        "",
    ]
    if convergence is None:
        lines.append("Сравнение с сеткой 1600×8001 ещё не записано.")
    else:
        lines.append(
            " ".join(
                [
                    f"Сетка 1600×8001 против 800×4001: RMSE {_sci(convergence['rmse'])},",
                    f"максимум {_sci(convergence['max_abs'])},",
                    f"RMSE потока на стыке {_sci(convergence['interface_flux_rmse'])}.",
                    f"Счёт занял {float(convergence['seconds']):.2f} с.",
                    f"Дисбаланс энергии мелкой сетки {_sci(convergence['fine_energy_balance_max_abs'])}.",
                ]
            )
        )
    lines.append("")
    return lines


def _baseline_section(baselines: dict[str, dict | None]) -> list[str]:
    lines = ["## Повторная оценка контрольных checkpoint", "", "Метрики ниже посчитаны тем же кодом, что и новые прогоны. В каталоги экспериментов 4 и 4.3 ничего не записано.", ""]
    if baselines["e4"] is None or baselines["e4_3_b"] is None:
        lines.append("Оценка checkpoint ещё не закончена.")
        lines.append("")
        return lines
    lines.append(_metric_table([baselines["e4"], baselines["e4_3_b"]]))
    lines.append("")
    for key in ("e4", "e4_3_b"):
        row = baselines[key]
        assert row is not None
        gap = row.get("headline_relative_l2_gap")
        lines.append(
            f"{row['label']}: повторная относительная \\(L_2\\) отличается от опубликованной на {_sci(gap) if gap is not None else 'не записано'}."
        )
    lines.append("")
    lines.extend(_residual_story(baselines["e4_3_b"], "E4.3 B"))
    lines.extend(_residual_story(baselines["e4"], "E4"))
    lines.append(_corner_compare(baselines["e4"], baselines["e4_3_b"]))
    lines.append("")
    return lines


def _screen_section(selection: dict | None) -> list[str]:
    lines = ["## Короткий отбор", ""]
    if selection is None:
        lines.append("Отбор ещё не записан.")
        lines.append("")
        return lines
    header = "| Прогон | счёт | пороги | отн. L2 | поток t=0 | поток [0, 0.01] | поздняя L2 | невязка | угол |"
    separator = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    body = [header, separator]
    for row in selection["rows"]:
        if row.get("score") is None:
            body.append(f"| {row['label']} | — | нет | отказ |  |  |  |  |  |")
            continue
        body.append(
            "| "
            + " | ".join(
                [
                    str(row["label"]),
                    f"{float(row['score']):.3f}",
                    "да" if row["passes_gates"] else "нет",
                    _sci(row["relative_l2"]),
                    _sci(row["initial_flux_error"]),
                    _sci(row["flux_rmse_0_01"]),
                    _sci(row["late_relative_l2"]),
                    _sci(row["mean_residual_rmse"]),
                    _sci(row["corner_residual_rmse"]),
                ]
            )
            + " |"
        )
    lines.extend(body)
    lines.append("")
    selected = selection.get("selected") or []
    if not selected:
        lines.append("В полное обучение не выбран ни один прогон.")
    else:
        labels = ", ".join(str(item["label"]) for item in selected)
        fallback = any(item.get("used_fallback_without_gates") for item in selected)
        sanity = any(item.get("used_sanity_fallback") for item in selected)
        note = "Пороги пройдены." if not fallback else "Пороги никого не пропустили. Это запасной выбор."
        if sanity:
            note = "Грубый предел 10× тоже никого не оставил. Взяты два меньших конечных счёта. Это запасной выбор."
        lines.append(f"В полное обучение отобраны: {labels}. {note}")
    lines.append("")
    return lines


def _full_section(rows: list[dict], baseline: dict | None) -> list[str]:
    lines = ["## Полные прогоны", ""]
    if baseline is None or not rows:
        lines.append("Полных прогонов для сравнения с checkpoint B ещё нет.")
        lines.append("")
        return lines
    lines.append(_metric_table([baseline, *rows]))
    lines.append("")
    lines.append(_window_table([baseline, *rows], "relative_l2", "Относительная \\(L_2\\) температуры"))
    lines.append("")
    lines.append(_window_table([baseline, *rows], "flux_rmse_vs_fd", "RMSE потока против FD"))
    lines.append("")
    for row in rows:
        lines.extend(_residual_story(row, str(row["label"])))
        acceptance = row.get("acceptance") or {}
        passed = [name for name, flag in acceptance.items() if flag]
        failed = [name for name, flag in acceptance.items() if not flag]
        lines.append(
            f"{row['label']}: устройство {row.get('gpu')}, `torch` {row.get('torch')}, seed {row.get('seed')}, "
            f"время обучения {float(row.get('train_seconds') or 0.0):.1f} с, параметров {row.get('parameter_count')}. "
            f"Ориентиры выполнены: {len(passed)} из {len(acceptance)}. Не выполнены: {', '.join(failed) if failed else 'нет'}."
        )
        lines.append("")
        lines.append("Веса: " + _weight_text(row.get("weights")))
        lines.append("")
    lines.extend(_probe_table([baseline, *rows]))
    return lines


def _answers(baselines: dict[str, dict | None], selection: dict | None, full_rows: list[dict]) -> list[str]:
    lines = ["## Ответы", ""]
    hard = baselines.get("e4_3_b")
    plain = baselines.get("e4")
    lines.append("### 1. Где локализована основная физическая невязка?")
    lines.append("")
    lines.append(_where(hard, "У checkpoint B") if hard else "Повторная оценка B ещё не готова.")
    lines.append("")
    if plain:
        lines.append(_where(plain, "У checkpoint E4"))
        lines.append("")
    lines.append("### 2. Сосредоточена ли она около \\((\\xi, 0)\\)?")
    lines.append("")
    lines.append(_corner_sentence(hard) if hard else "Нет повторной оценки B.")
    lines.append("")
    lines.append("### 3. Помогло ли сгущение коллокации?")
    lines.append("")
    lines.append(_family_answer("local_sampling", "Сгущение", selection, full_rows, hard))
    lines.append("")
    lines.append("### 4. Помогла ли локальная корректирующая сеть?")
    lines.append("")
    lines.append(_family_answer("local_representation", "Общий ствол с окном", selection, full_rows, hard))
    lines.append("")
    lines.append(_family_answer("local_network", "Отдельная локальная сеть", selection, full_rows, hard))
    lines.append("")
    lines.append("### 5. Как изменились начальный поток и его рост?")
    lines.append("")
    lines.append(_flux_answer(hard, full_rows))
    lines.append("")
    lines.append("### 6. Как изменилось сопряжение температуры и потока?")
    lines.append("")
    lines.append(_coupling_answer(hard, full_rows))
    lines.append("")
    lines.append("### 7. Сохранилась ли точность позднего интервала?")
    lines.append("")
    lines.append(_late_answer(hard, full_rows))
    lines.append("")
    lines.append("### 8. Какой вариант лучше и почему?")
    lines.append("")
    lines.append(_winner(hard, full_rows, selection))
    lines.append("")
    lines.append("### 9. Что остаётся нерешённым?")
    lines.append("")
    lines.append(_unresolved(hard, full_rows))
    lines.append("")
    return lines


def _where(row: dict, prefix: str) -> str:
    diagnostics = row["residual_diagnostics"]
    distance = max(diagnostics["distance_bins"], key=lambda item: float(item["sse_share"]))
    window = max(diagnostics["time_windows"], key=lambda item: float(item["sse_share"]))
    return (
        f"{prefix} наибольшая доля \\(\\sum r^2\\) по расстоянию сидит в зоне «{distance['label']}»: "
        f"{_share(distance['sse_share'])}, RMSE {_sci(distance['rmse'])}. "
        f"По времени наибольшая доля в окне {window['label']}: {_share(window['sse_share'])}, RMSE {_sci(window['rmse'])}. "
        f"Средняя невязка {_sci(row['score_inputs']['mean_residual_rmse'])}."
    )


def _corner_sentence(row: dict) -> str:
    corner = row["residual_diagnostics"]["corner"]
    share = float(corner["neighborhood_sse_share"])
    full = float(corner["rmse_full"])
    kept = float(corner["rmse_without_corner_cell"])
    ratio = kept / full if full > 0.0 else float("nan")
    exact = row["exact_corner_residual"]
    cell_1 = corner["corner_cell_layer_1"]["residual"]
    cell_2 = corner["corner_cell_layer_2"]["residual"]
    dominant = share >= DOMINANT_SHARE
    single = ratio < SINGLE_CELL_RATIO
    place = (
        "Окрестность \\(|x-\\xi| < 0.05\\), \\(t < 0.01\\) содержит больше половины суммы квадратов."
        if dominant
        else "Эта окрестность не содержит половины суммы квадратов: невязка не сводится к одному углу."
    )
    point = (
        "Исключение двух ближайших к стыку ячеек при \\(t = 0\\) заметно меняет общий RMSE."
        if single
        else "Исключение этих двух ячеек почти не меняет общий RMSE, значит выброс не является одной точкой."
    )
    return (
        f"{place} Доля {_share(share)}, RMSE окрестности {_sci(corner['neighborhood_rmse'])}. "
        f"Общий RMSE {_sci(full)}, без двух угловых ячеек {_sci(kept)}, отношение {_sci(ratio)}. {point} "
        f"Невязка ближайших ячеек {_sci(cell_1)} и {_sci(cell_2)}. "
        f"В точной точке \\((\\xi, 0)\\), которой нет среди центров ячеек, невязка {_sci(exact['layer_1'])} и {_sci(exact['layer_2'])}."
    )


def _family_answer(family: str, title: str, selection: dict | None, full_rows: list[dict], baseline: dict | None) -> str:
    trained = [row for row in full_rows if row.get("family") == family]
    if trained and baseline is not None:
        parts = []
        base_near = baseline["residual_diagnostics"]["distance_bins"][0]
        base_max = max(float(layer["max_abs"]) for layer in baseline["residual_diagnostics"]["layers"].values())
        for row in trained:
            view = row["score_inputs"]
            ratio = float(view["mean_residual_rmse"]) / float(baseline["score_inputs"]["mean_residual_rmse"])
            near = row["residual_diagnostics"]["distance_bins"][0]
            peak = max(float(layer["max_abs"]) for layer in row["residual_diagnostics"]["layers"].values())
            success = bool(row.get("success"))
            parts.append(
                f"{row['label']} на полном бюджете: средняя невязка {_sci(view['mean_residual_rmse'])} "
                f"против {_sci(baseline['score_inputs']['mean_residual_rmse'])} у B, отношение {_sci(ratio)}. "
                f"В полосе \\(|x-\\xi| < 0.01\\) RMSE {_sci(near['rmse'])} против {_sci(base_near['rmse'])}, "
                f"доля \\(\\sum r^2\\) {_share(near['sse_share'])}. "
                f"Максимум {_sci(peak)} против {_sci(base_max)}. "
                f"Поле {_sci(view['relative_l2'])}. "
                + (
                    "Совместные ориентиры выполнены."
                    if success
                    else "Совместные ориентиры не выполнены, поэтому это не решение задачи."
                )
            )
        return title + ". " + " ".join(parts)
    if selection is None:
        return f"{title}. Короткий отбор ещё не записан."
    rows = [row for row in selection["rows"] if row.get("family") == family and row.get("score") is not None]
    if not rows:
        return f"{title}. В отборе нет конечного прогона этого семейства."
    best = min(rows, key=lambda row: float(row["score"]))
    control = next(row for row in selection["rows"] if row["family"] == "control")
    residual_ratio = float(best["mean_residual_rmse"]) / float(control["mean_residual_rmse"])
    return (
        f"{title}. На коротком бюджете лучший по счёту — {best['label']}: невязка {_sci(best['mean_residual_rmse'])} "
        f"против {_sci(control['mean_residual_rmse'])} у короткого B, отношение {_sci(residual_ratio)}, "
        f"счёт {float(best['score']):.3f}. Полного обучения этого семейства нет, потому что отбор взял другие конфигурации. "
        "Короткий прогон не сравнивается с полным checkpoint."
    )


def _flux_answer(baseline: dict | None, rows: list[dict]) -> str:
    if baseline is None:
        return "Нет повторной оценки B."
    base = baseline["score_inputs"]
    text = (
        f"Checkpoint B: ошибка потока в нуле {_sci(base['initial_flux_error'])}, "
        f"RMSE на \\([0, 0.001]\\) {_sci(base['flux_rmse_0_001'])}, "
        f"на \\([0, 0.01]\\) {_sci(base['flux_rmse_0_01'])}, "
        f"на \\([0.01, 0.1]\\) {_sci(base['flux_rmse_0_01_to_0_1'])}."
    )
    if not rows:
        return text + " Полных новых прогонов нет."
    extra = []
    for row in rows:
        view = row["score_inputs"]
        extra.append(
            f"{row['label']}: нуль {_sci(view['initial_flux_error'])}, "
            f"[0, 0.001] {_sci(view['flux_rmse_0_001'])}, "
            f"[0, 0.01] {_sci(view['flux_rmse_0_01'])}, "
            f"[0.01, 0.1] {_sci(view['flux_rmse_0_01_to_0_1'])}."
        )
    return text + " " + " ".join(extra)


def _coupling_answer(baseline: dict | None, rows: list[dict]) -> str:
    if baseline is None:
        return "Нет повторной оценки B."
    pieces = [_coupling_piece(baseline)]
    pieces.extend(_coupling_piece(row) for row in rows)
    return " ".join(pieces)


def _coupling_piece(row: dict) -> str:
    view = row["score_inputs"]
    dense = row["interface_dense"]
    return (
        f"{row['label']}: максимум \\(|\\Delta T|\\) {_sci(view['temperature_jump_max'])}, "
        f"RMSE \\(\\Delta T\\) {_sci(view['temperature_jump_rmse'])}, "
        f"максимум \\(|\\Delta q| / q_{{scale}}\\) {_sci(view['flux_mismatch_over_scale'])}. "
        f"На плотной сетке максимум \\(|\\Delta T|\\) {_sci(dense['temperature_jump_max'])}, "
        f"RMSE \\(\\Delta q\\) {_sci(dense['flux_jump_rmse'])}."
    )


def _late_answer(baseline: dict | None, rows: list[dict]) -> str:
    if baseline is None:
        return "Нет повторной оценки B."
    text = f"Поздняя относительная \\(L_2\\) checkpoint B на \\([0.02, 0.1]\\) равна {_sci(baseline['score_inputs']['late_relative_l2'])}."
    if not rows:
        return text
    extra = ", ".join(f"{row['label']} {_sci(row['score_inputs']['late_relative_l2'])}" for row in rows)
    return text + " Полные прогоны: " + extra + "."


def _winner(baseline: dict | None, rows: list[dict], selection: dict | None) -> str:
    if baseline is None or not rows:
        fallback = ""
        if selection and selection.get("selected"):
            labels = ", ".join(str(item["label"]) for item in selection["selected"])
            fallback = f" Отбор указал: {labels}."
        return "Полного сравнения ещё нет." + fallback
    reference = {key: float(baseline["score_inputs"][key]) for key in SCORE_KEYS}
    ranked = sorted(rows, key=lambda row: composite_score({key: float(row["score_inputs"][key]) for key in SCORE_KEYS}, reference))
    best = ranked[0]
    metrics = {key: float(best["score_inputs"][key]) for key in SCORE_KEYS}
    score = composite_score(metrics, reference)
    self_score = composite_score(reference, reference)
    if best.get("success"):
        verdict = "Совместные ориентиры выполнены: невязка меньше, чем у B, а поле, поздний интервал, ранний поток и сопряжение не развалились."
    else:
        verdict = "Совместные ориентиры не выполнены. Улучшением физического решения его считать нельзя."
    against_baseline = (
        f"Сумма отношений к B равна {score:.3f}, а сам B дал бы {self_score:.3f}. "
        + ("По этому счёту прогон лучше B." if score < self_score else "По этому счёту прогон хуже самого B.")
    )
    return (
        f"Среди новых полных прогонов меньшая сумма у {best['label']}. {against_baseline} {verdict} "
        "Счёт тот же, что у отбора; после просмотра полных метрик он не заменялся."
    )


def _unresolved(baseline: dict | None, rows: list[dict]) -> str:
    success = [str(row["label"]) for row in rows if row.get("success")]
    if success:
        closed = f"Ориентиры эксперимента выполнены у {', '.join(success)}. "
    elif rows and baseline is not None:
        notes = []
        base_residual = float(baseline["score_inputs"]["mean_residual_rmse"])
        for row in rows:
            residual = float(row["score_inputs"]["mean_residual_rmse"])
            failed = [name for name, flag in (row.get("acceptance") or {}).items() if not flag]
            change = "ниже" if residual < base_residual else "не ниже"
            notes.append(
                f"{row['label']}: средняя невязка {change} невязки B ({_sci(residual)} против {_sci(base_residual)}); "
                f"не выполнены {', '.join(failed) if failed else 'нет'}."
            )
        closed = "Ни один полный прогон не закрыл все ориентиры сразу. " + " ".join(notes) + " "
    else:
        closed = "Полного прогона, который можно сравнить с B по всем ориентирам, нет. "
    math_note = (
        "Односторонние \\(T_t(\\xi, 0) = k_i T_{0,xx}(\\xi)\\) по-прежнему отличаются в пять раз. "
        "Гладкая поправка может уменьшить невязку в окрестности, но не делает оба классических предела верными в одной точке. "
        "Конечная разность остаётся схемой первого порядка по времени. "
        "К \\(k_1(T)\\) и \\(k_2(T)\\) переход не делается."
    )
    if baseline is None:
        return closed + math_note
    exact = baseline["exact_corner_residual"]
    return (
        closed
        + f"У B невязка в точном углу равна {_sci(exact['layer_1'])} и {_sci(exact['layer_2'])}. "
        + math_note
    )


def _metric_table(rows: list[dict]) -> str:
    header = "| Прогон | отн. L2 | MAE | RMSE | max | поток t=0 | [0, 0.001] | [0, 0.01] | [0.01, 0.1] | поздняя L2 | невязка | угол |"
    separator = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    body = [header, separator]
    for row in rows:
        view = row["score_inputs"]
        body.append(
            "| "
            + " | ".join(
                [
                    str(row["label"]),
                    _sci(view["relative_l2"]),
                    _sci(view["mae"]),
                    _sci(view["rmse"]),
                    _sci(view["max_abs"]),
                    _sci(view["initial_flux_error"]),
                    _sci(view["flux_rmse_0_001"]),
                    _sci(view["flux_rmse_0_01"]),
                    _sci(view["flux_rmse_0_01_to_0_1"]),
                    _sci(view["late_relative_l2"]),
                    _sci(view["mean_residual_rmse"]),
                    _sci(view["corner_residual_rmse"]),
                ]
            )
            + " |"
        )
    return "\n".join(body)


def _window_table(rows: list[dict], key: str, title: str) -> str:
    labels = [str(item["label"]) for item in rows[0]["time_ranges"]]
    header = "| Окно | " + " | ".join(str(row["label"]) for row in rows) + " |"
    separator = "| --- | " + " | ".join("---" for _ in rows) + " |"
    body = [title, "", header, separator]
    for index, label in enumerate(labels):
        values = [_sci(row["time_ranges"][index][key]) for row in rows]
        body.append("| " + label + " | " + " | ".join(values) + " |")
    return "\n".join(body)


def _residual_story(row: dict, title: str) -> list[str]:
    diagnostics = row["residual_diagnostics"]
    lines = [f"### Невязка {title}", ""]
    lines.append("| Зона | RMSE | доля Σ r² | RMSE слоя 1 | RMSE слоя 2 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for item in diagnostics["distance_bins"]:
        lines.append(
            f"| {item['label']} | {_sci(item['rmse'])} | {_share(item['sse_share'])} | {_sci(item['layer_1_rmse'])} | {_sci(item['layer_2_rmse'])} |"
        )
    lines.append("")
    lines.append("| Окно | RMSE | доля Σ r² |")
    lines.append("| --- | --- | --- |")
    for item in diagnostics["time_windows"]:
        lines.append(f"| {item['label']} | {_sci(item['rmse'])} | {_share(item['sse_share'])} |")
    lines.append("")
    layers = diagnostics["layers"]
    for name, layer in layers.items():
        place = layer["max_location"]
        lines.append(
            f"{name}: RMSE {_sci(layer['rmse'])}, MAE {_sci(layer['mae'])}, максимум {_sci(layer['max_abs'])} "
            f"в x={float(place['x']):.4f}, t={float(place['t']):.4g}, расстояние до стыка {float(place['distance']):.4f}."
        )
    lines.append("")
    return lines


def _probe_table(rows: list[dict]) -> list[str]:
    lines = ["## Стык в контрольные моменты", ""]
    for row in rows:
        lines.append(f"{row['label']}.")
        lines.append("")
        lines.append("| t | источник FD | ΔT | Δq | q1 | q2 | q FD |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for item in row["interface_probe"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _sci(item["time"]),
                        str(item["fd_source"]),
                        _sci(item["delta_temperature"]),
                        _sci(item["delta_flux"]),
                        _sci(item["flux_1"]),
                        _sci(item["flux_2"]),
                        _sci(item["flux_fd"]),
                    ]
                )
                + " |"
            )
        lines.append("")
    return lines


def _corner_compare(plain: dict, hard: dict) -> str:
    plain_share = float(plain["residual_diagnostics"]["corner"]["neighborhood_sse_share"])
    hard_share = float(hard["residual_diagnostics"]["corner"]["neighborhood_sse_share"])
    return (
        f"Доля суммы квадратов в окрестности угла: E4 {_share(plain_share)}, "
        f"B {_share(hard_share)}. "
        f"Средняя невязка E4 {_sci(plain['score_inputs']['mean_residual_rmse'])}, "
        f"B {_sci(hard['score_inputs']['mean_residual_rmse'])}."
    )


def _full_rows(output_dir: Path) -> list[dict]:
    rows = []
    for family in ("local_sampling", "local_representation", "local_network"):
        family_dir = output_dir / family
        if not family_dir.is_dir():
            continue
        for path in sorted(family_dir.glob("*/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("phase") == "full" and payload.get("failure") is None:
                rows.append(payload)
    return rows


def _weight_text(weights: dict | None) -> str:
    if not isinstance(weights, dict):
        return "не записаны"
    names = ("physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux")
    return ", ".join(f"{name} = {_sci(weights[name])}" for name in names if name in weights)


def _files(output_dir: Path) -> list[str]:
    return [
        "## Файлы",
        "",
        f"Каталог: `{output_dir}`.",
        "",
        "Повторные оценки лежат в `baseline/e4` и `baseline/e4_3_b`. Короткий отбор — в `screen/`. Полные прогоны — в `local_sampling/`, `local_representation/` и `local_network/`, если отбор их туда отправил. Сводка — в `comparison/` и `figures/`. Копии метрик и checkpoint — в `metrics/` и `checkpoints/`.",
        "",
        "Ключи счёта: " + ", ".join(f"`{key}`" for key in SCORE_KEYS) + ".",
        "",
    ]


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sci(value: object) -> str:
    number = float(value)
    return f"{number:.3e}"


def _share(value: object) -> str:
    return f"{100.0 * float(value):.1f}%"
