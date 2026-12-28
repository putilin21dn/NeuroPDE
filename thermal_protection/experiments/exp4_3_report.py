"""Отчёт эксперимента 4.3 по сохранённым файлам.

Числа берутся из ``metrics.json``, ``selection.json`` и проверки эталона.
Прогон, которого нет в каталоге, в таблицу не подставляется.
"""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.experiments.exp4_3_selection import SCORE_KEYS, composite_score

PUBLISHED = {
    "exp4": {
        "source": "README эксперимента 4 и повторная оценка в экспериментах 4.1 и 4.2",
        "relative_l2": 3.829e-3,
        "initial_flux_error": 8.170e-1,
        "flux_rmse_0_01": 1.524e-1,
        "mean_residual_rmse": 1.361e-2,
        "late_relative_l2": 3.419e-3,
        "temperature_jump_max": 2.711e-2,
        "flux_mismatch_over_scale": 2.058e-2,
    },
    "exp4_1_c": {
        "source": "README эксперимента 4.1, прогон E4.1-C",
        "relative_l2": 3.906e-3,
        "initial_flux_error": 8.461e-1,
    },
    "exp4_2_c": {
        "source": "README эксперимента 4.2, вариант C при tc = 0.01",
        "relative_l2": 5.374e-3,
        "initial_flux_error": 7.897e-1,
        "residual_factor": 2.59,
    },
}


def write_report(output_dir: Path, exp4_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = _load(output_dir / "baseline" / "metrics.json")
    screen = _load(output_dir / "screen" / "selection.json")
    compatibility = _load(output_dir / "compatibility.json")
    convergence = _load(output_dir / "fd_convergence.json")
    equivalence = _load(output_dir / "screen" / "time_scale_0_1_equivalence.json")
    full = _full_runs(output_dir)
    text = _document(output_dir, exp4_dir, baseline, screen, full, compatibility, convergence, equivalence)
    (output_dir / "README.md").write_text(text, encoding="utf-8")
    print(f"отчёт: {output_dir / 'README.md'}", flush=True)


def _document(
    output_dir: Path,
    exp4_dir: Path,
    baseline: dict[str, object] | None,
    screen: dict[str, object] | None,
    full: list[dict[str, object]],
    compatibility: dict[str, object] | None,
    convergence: dict[str, object] | None,
    equivalence: dict[str, object] | None,
) -> str:
    parts = [
        _intro(),
        _physics(),
        _compatibility(compatibility, baseline, full),
        _architectures(equivalence),
        _losses(baseline, full),
        _training(),
        _fd(convergence),
        _screen_section(screen),
        _metrics_section(baseline, full),
        _windows(baseline, full),
        _probes(baseline, full),
        _profiles(baseline, full),
        _interfaces(baseline, full),
        _residuals(baseline, full),
        _published_comparison(),
        _limits(),
        _conclusion(baseline, full),
        _files(output_dir, exp4_dir),
    ]
    return "\n".join(part for part in parts if part)


def _intro() -> str:
    return "\n".join(
        (
            "# Эксперимент 4.3. Жёсткое начальное условие",
            "",
            "В эксперименте 4 полевая относительная \\(L_2\\) равна \\(3.829 \\times 10^{-3}\\), "
            "но поток на стыке в момент \\(t = 0\\) у сети около \\(-0.817\\), а у конечной разности равен нулю. "
            "К \\(t = 0.01\\) поток эталона около \\(-2.08\\). Эксперимент 4.1 не убрал этот переход ни сгущением точек, "
            "ни штрафом начального потока. Эксперимент 4.2 разрезал время и тоже оставил ошибку начального потока около \\(0.79\\).",
            "",
            "Здесь проверяется другая гипотеза: штраф на значение \\(T(x, 0)\\) не держит производные в начальном слое. "
            "Сравниваются конструкции, которые точно воспроизводят начальное поле. Физическая постановка, коэффициенты "
            "и конечная разность эксперимента 4 не менялись. Эталон остаётся численным, а не замкнутым рядом.",
            "",
        )
    )


def _physics() -> str:
    return "\n".join(
        (
            "## Постановка",
            "",
            "Отрезок \\(x \\in [0, 1]\\), стык \\(\\xi = 0.5\\), время \\(t \\in [0, 0.1]\\).",
            "",
            "\\[",
            "\\rho_i c_i \\partial_t T_i = \\partial_x(k_i \\partial_x T_i).",
            "\\]",
            "",
            "\\(k_1 = 1\\), \\(k_2 = 5\\), \\(\\rho_i = c_i = 1\\). На торцах температура нулевая, "
            "начальное поле \\(\\sin(\\pi x)\\). На стыке непрерывны температура и поток \\(k \\partial_x T\\) "
            "без смены знака. Контактного сопротивления, излучения, пиролиза и химии нет. "
            "\\(k\\) известно и не обучается.",
            "",
        )
    )


def _compatibility(
    compatibility: dict[str, object] | None,
    baseline: dict[str, object] | None,
    full: list[dict[str, object]],
) -> str:
    lines = [
        "## Совместимость начального условия и стыка",
        "",
        "Начальное поле \\(T_0 = \\sin(\\pi x)\\) бесконечно гладкое и совпадает с нулевыми торцами. "
        "Его производная \\(T_{0,x} = \\pi\\cos(\\pi x)\\) в точке \\(\\xi = 0.5\\) равна нулю, поэтому "
        "оба начальных потока равны нулю. Непрерывность температуры и непрерывность потока порядка нуль "
        "начальным полем выполнены.",
        "",
        "Внутри слоя, если в момент нуля ещё справедлива кривизна синуса, уравнение даёт",
        "",
        "\\[",
        "T_{i,t}(x, 0) = k_i T_{0,xx}(x) = -k_i \\pi^2 \\sin(\\pi x).",
        "\\]",
        "",
        "На стыке это \\(-\\pi^2\\) слева и \\(-5\\pi^2\\) справа. Отношение равно \\(k_2 / k_1 = 5\\). "
        "Если температура непрерывна при \\(t > 0\\), след \\(\\theta(t) = T(\\xi, t)\\) один. "
        "Там, где \\(\\theta\\) дифференцируема, односторонние \\(T_t\\) не могут сохранять два разных предела. "
        "Значит, классическая невязка не может быть нулём сразу с обеих сторон в одной точке \\((\\xi, 0)\\): "
        "кривизна обязана отойти от \\(-\\pi^2\\sin(\\pi x)\\) в окрестности стыка при любом \\(t > 0\\). "
        "Это несовместность первого порядка, а не дефект сети.",
        "",
        "Непрерывными остаются температура и поток, включая \\(q(\\xi, 0) = 0\\). "
        "Разрывными или сингулярными могут быть односторонние \\(T_t\\) и \\(T_{xx}\\) в углу \\((\\xi, 0)\\). "
        "Поток после нуля обязан вырасти: правый слой при той же кривизне остывает быстрее, "
        "и у стыка появляется отрицательный градиент.",
        "",
        "Непрерывность \\(T_t\\) на стыке в потерю не добавлялась. Такое слагаемое сравнивало бы две "
        "разные правые части уравнения и противоречило бы постановке.",
        "",
    ]
    if compatibility is not None:
        lines.extend(
            (
                "Числа ниже посчитаны из синуса и из первого шага эталона. "
                "Первый шаг — разность неявного Эйлера на \\(\\Delta t\\), а не точечная производная решения.",
                "",
                f"- \\(T_{{0,x}}(\\xi) = { _sci(compatibility['initial_slope']) }\\).",
                f"- Локальные \\(T_t(\\xi, 0)\\): слой 1 { _sci(compatibility['local_time_derivative_layer_1']) }, "
                f"слой 2 { _sci(compatibility['local_time_derivative_layer_2']) }, "
                f"отношение {_sci(compatibility['time_derivative_ratio'])}.",
                f"- Поток FD в момент 0: { _sci(compatibility['fd_interface_flux_at_0']) }.",
                f"- Первый шаг \\(\\Delta t = { _sci(compatibility['fd_first_step_dt']) }\\): "
                f"скорость температуры стыка { _sci(compatibility['fd_first_step_interface_temperature_rate']) }, "
                f"скорость потока { _sci(compatibility['fd_first_step_interface_flux_rate']) }, "
                f"поток на первом уровне { _sci(compatibility['fd_interface_flux_at_first_step']) }.",
                "",
                "Скорость температуры на первом шаге одна и не совпадает ни с \\(-\\pi^2\\), ни с \\(-5\\pi^2\\). "
                "Эталон поэтому тоже не реализует обе локальные формулы одновременно.",
                "",
            )
        )
    else:
        lines.append("Файл `compatibility.json` в этом каталоге ещё не записан.")
        lines.append("")
    for row in [baseline, *full]:
        if row is None or "initial_probe" not in row:
            continue
        lines.append(f"Зонд {row['label']} в момент \\(t = 0\\).")
        lines.append("")
        lines.append("| точка | слой | T | T_x | T_t | k T_x | k T0_xx | первый шаг FD |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for probe in row["initial_probe"]:
            lines.append(
                "| {label} | {side} | {temperature} | {temperature_x} | {temperature_t} | {flux} | {local} | {fd} |".format(
                    label=probe["label"],
                    side=probe["side"],
                    temperature=_sci(probe["temperature"]),
                    temperature_x=_sci(probe["temperature_x"]),
                    temperature_t=_sci(probe["temperature_t"]),
                    flux=_sci(probe["flux"]),
                    local=_sci(probe["local_pde_temperature_t"]),
                    fd=_sci(probe["fd_first_step_temperature_t"]),
                )
            )
        lines.append("")
    return "\n".join(lines)


def _architectures(equivalence: dict[str, object] | None) -> str:
    lines = [
        "## Архитектуры",
        "",
        "Вариант A — две независимые `CoordinateMLP`, как в эксперименте 4. "
        "Полная оценка берётся из его checkpoint. Короткий A обучается заново только для отбора.",
        "",
        "Варианты B–D оставляют две независимые сети. Начальное поле вшито в ответ:",
        "",
        "\\[",
        "T_i(x, t) = \\sin(\\pi x) + g(t)\\, N_i(x, t), \\qquad g(0) = 0.",
        "\\]",
        "",
        "Пока \\(N\\) конечно, \\(T(x, 0) = \\sin(\\pi x)\\), \\(T_x(x, 0) = \\pi\\cos(\\pi x)\\) "
        "и \\(T_{xx}(x, 0) = -\\pi^2\\sin(\\pi x)\\). Начальный поток поэтому равен нулю в обоих слоях "
        "до обучения. Временная производная \\(T_t(x, 0) = g'(0) N(x, 0)\\) свободная. "
        "Точная начальная температура не означает правильную \\(T_t\\) и не означает правильный рост потока при \\(t > 0\\).",
        "",
        "Вариант B: \\(g(t) = t\\). Тогда \\(g'(0) = 1\\), а \\(N\\) имеет размерность температуры, делённой на время. "
        "Сеть нормирует время на весь отрезок \\([0, 0.1]\\).",
        "",
        "Вариант C: то же \\(g(t) = t\\), но буфер \\(t_{span}\\) сети равен заранее заданному \\(t_{scale}\\). "
        "В уравнение подставляется физическое \\(t\\). Автодифференцирование даёт",
        "",
        "\\[",
        "\\partial_t T = \\frac{1}{t_{scale}} \\partial_\\tau T, \\qquad \\tau = t / t_{scale}.",
        "\\]",
        "",
        "Проверены масштабы 0.001, 0.005 и 0.01. Масштаб 0.1 совпадает с нормировкой варианта B, "
        "поэтому отдельным обучением не запускался.",
        "",
    ]
    if equivalence is not None:
        lines.append(
            "На одинаковом seed расхождение B и масштаба 0.1: "
            f"температура { _sci(equivalence['max_abs_temperature']) }, "
            f"производная по времени { _sci(equivalence['max_abs_time_derivative']) }, "
            f"веса { _sci(equivalence['max_abs_state']) }."
        )
        lines.append("")
    lines.extend(
        (
            "Вариант D меняет только \\(g\\), время сети снова покрывает \\([0, 0.1]\\).",
            "",
            "\\[",
            "g(t) = 1 - \\exp(-t/\\tau_s), \\qquad g(t) = \\frac{t}{t + \\tau_s}.",
            "\\]",
            "",
            "Обе функции безразмерные, \\(g(0) = 0\\), \\(g'(0) = 1/\\tau_s\\). "
            "\\(N\\) имеет размерность температуры. Масштабы \\(\\tau_s \\in \\{0.001, 0.005, 0.01\\}\\) "
            "взяты из уже известных границ раннего окна, до полного обучения, и не подгонялись под эталон. "
            "При малом \\(\\tau_s\\) начальная скорость велика, если \\(N(x, 0)\\) не мало: это проверяемая жёсткость, "
            "а не дополнительная физика.",
            "",
            "Для \\(t \\gg t_{scale}\\) вход варианта C выходит из \\([-1, 1]\\) и \\(\\tanh\\) насыщается. "
            "Это свойство выбранной нормировки, его не смягчали другой функцией времени.",
            "",
        )
    )
    return "\n".join(lines)


def _losses(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    lines = [
        "## Функция потерь",
        "",
        "Компоненты прежние: невязка каждого слоя, торцы, непрерывность температуры и непрерывность потока. "
        "Начальное условие входит только в вариант A. В B–D оно выполнено архитектурой и в сумму не входит. "
        "Веса варианта A — опубликованные веса эксперимента 4. Веса B–D считаются один раз до цикла правилом "
        "\\(\\mathrm{clip}(1/\\max(L_i, 10^{-4}), 0.01, 100)\\) по стартовым невязкам этой архитектуры. "
        "`log_sigma` и `DynamicLossWeights` не используются. После прогонов веса не менялись.",
        "",
        "\\[",
        "\\mathcal{L} = \\lambda_1\\langle R_1^2\\rangle + \\lambda_2\\langle R_2^2\\rangle "
        "+ \\lambda_{bc}\\langle T(0)^2 + T(1)^2\\rangle "
        "+ \\lambda_T\\langle (T_1 - T_2)^2\\rangle + \\lambda_q\\langle (q_1 - q_2)^2\\rangle.",
        "\\]",
        "",
        "Для варианта A к этой сумме добавляется \\(\\lambda_{ic}\\) на обоих слоях.",
        "",
    ]
    for row in [baseline, *full]:
        if row is None or not row.get("loss_terms"):
            continue
        terms = ", ".join(f"{item['name']} = {_sci(item['weight'])}" for item in row["loss_terms"])
        lines.append(f"{row['label']}: {terms}.")
        lines.append("")
    return "\n".join(lines)


def _training() -> str:
    return "\n".join(
        (
            "## Обучение",
            "",
            "Seed 0. В каждой сети 4 скрытых слоя по 64 нейрона, `tanh`, Xavier. "
            "Коллокация эксперимента 4: 4096 внутренних точек на слой, 512 на каждом торце, "
            "512 начальных, 512 на стыке. Точки начального условия для B–D считаются тем же генератором, "
            "но в потерю не входят. Adam с шагом \\(10^{-3}\\), затем LBFGS.",
            "",
            "Короткий отбор: 1200 шагов Adam и 6 внешних шагов LBFGS. "
            "Полное обучение: 6000 и 40, как в эксперименте 4. "
            "Короткий прогон не сравнивается с полным checkpoint.",
            "",
            "Счёт отбора — сумма семи отношений к короткому A: RMSE потока на \\([0, 0.001]\\), "
            "RMSE потока на \\([0, 0.01]\\), полевая относительная \\(L_2\\), средняя невязка, "
            "поздняя \\(L_2\\) на \\([0.02, 0.1]\\), относительное рассогласование потоков и ошибка потока в нуле. "
            "Пороги: поле и невязка не хуже опоры больше чем вдвое, поздняя \\(L_2\\) и рассогласование потоков "
            "не больше чем в 1.5 раза, ошибка начального потока не больше 0.05. "
            "Последний порог взят из эксперимента 4.2. В полное обучение идут не больше двух конфигураций; "
            "вторая по возможности из другого семейства. Если пороги никого не пропускают, берутся два меньших счёта.",
            "",
        )
    )


def _fd(convergence: dict[str, object] | None) -> str:
    lines = [
        "## Конечная разность",
        "",
        "Эталон — консервативная схема эксперимента 4: 800 ячеек, 4001 момент, неявный Эйлер, "
        "стык на грани, гармоническое среднее проводимостей. Реализация схемы не менялась. "
        "Это численный эталон, не точное решение задачи с разными \\(k\\).",
        "",
    ]
    if convergence is None:
        lines.append("Дополнительная сетка 1600×8001 в этом каталоге не записана.")
        lines.append("")
        return "\n".join(lines)
    lines.append(
        f"Сетка 1600×8001 против 800×4001: RMSE { _sci(convergence['rmse']) }, "
        f"максимум { _sci(convergence['max_abs']) }, "
        f"RMSE потока на стыке { _sci(convergence['interface_flux_rmse']) }. "
        f"Счёт занял { float(convergence['seconds']):.2f} с. "
        f"Дисбаланс энергии мелкой сетки { _sci(convergence['fine_energy_balance_max_abs']) }."
    )
    lines.append("")
    return "\n".join(lines)


def _screen_section(screen: dict[str, object] | None) -> str:
    lines = ["## Короткий отбор", ""]
    if screen is None:
        lines.append("Файл отбора ещё не записан.")
        lines.append("")
        return "\n".join(lines)
    lines.append("| Прогон | счёт | пороги | отн. L2 | поток t=0 | поток [0, 0.001] | поток [0, 0.01] | поздняя L2 | невязка |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in screen["rows"]:
        score = "—" if row.get("score") is None else f"{float(row['score']):.3f}"
        passed = "да" if row.get("passes_gates") else "нет"
        if row.get("failure"):
            lines.append(f"| {row['label']} | — | нет | ошибка | — | — | — | — | — |")
            continue
        lines.append(
            "| {label} | {score} | {passed} | {l2} | {q0} | {q1} | {q2} | {late} | {res} |".format(
                label=row["label"],
                score=score,
                passed=passed,
                l2=_sci(row["relative_l2"]),
                q0=_sci(row["initial_flux_error"]),
                q1=_sci(row["flux_rmse_0_001"]),
                q2=_sci(row["flux_rmse_0_01"]),
                late=_sci(row["late_relative_l2"]),
                res=_sci(row["mean_residual_rmse"]),
            )
        )
    selected = screen.get("selected") or []
    if selected:
        labels = ", ".join(str(item["label"]) for item in selected)
        fallback = any(item.get("used_fallback_without_gates") for item in selected)
        lines.extend(("", f"В полное обучение отобраны: {labels}.", ""))
        if fallback:
            lines.append(
                "Пороги никого не пропустили. Взят меньший счёт, а второй прогон — лучший из другого семейства. Это запасной выбор."
            )
            lines.append("")
    else:
        lines.extend(("", "Полные конфигурации из этого отбора не выбраны.", ""))
    return "\n".join(lines)


def _metrics_section(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    lines = [
        "## Полные прогоны",
        "",
        "Полевая относительная \\(L_2\\), MAE, RMSE и максимум считаются на сетке эксперимента 4: "
        "каждый 40-й момент и контрольные времена. Окна и начальный поток считаются на плотной сетке, "
        "где до \\(t = 0.02\\) шаг эталона прорежен вчетверо. Одна и та же пара сеток используется для всех вариантов.",
        "",
        "| Прогон | отн. L2 | MAE | RMSE | max | поток t=0 | [0, 0.001] | [0, 0.01] | [0.01, 0.1] | поздняя L2 | невязка | время, с |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in [baseline, *full]:
        if row is None or "score_inputs" not in row:
            continue
        view = row["score_inputs"]
        seconds = row.get("train_seconds")
        lines.append(
            "| {label} | {l2} | {mae} | {rmse} | {max_abs} | {q0} | {a} | {b} | {c} | {late} | {res} | {seconds} |".format(
                label=row["label"],
                l2=_sci(view["relative_l2"]),
                mae=_sci(view["mae"]),
                rmse=_sci(view["rmse"]),
                max_abs=_sci(view["max_abs"]),
                q0=_sci(view["initial_flux_error"]),
                a=_sci(view["flux_rmse_0_001"]),
                b=_sci(view["flux_rmse_0_01"]),
                c=_sci(view["flux_rmse_0_01_to_0_1"]),
                late=_sci(view["late_relative_l2"]),
                res=_sci(view["mean_residual_rmse"]),
                seconds="—" if seconds is None else f"{float(seconds):.1f}",
            )
        )
    lines.append("")
    for row in [baseline, *full]:
        if row is None:
            continue
        device = row.get("gpu") or row.get("device")
        lines.append(
            f"{row['label']}: устройство {device}, `torch` {row.get('torch')}, seed {row.get('seed')}, "
            f"checkpoint повторно использован: {'да' if row.get('reused_checkpoint') else 'нет'}, "
            f"лучший этап {row.get('best_stage')}."
        )
        if row.get("acceptance"):
            passed = [name for name, flag in row["acceptance"].items() if flag]
            failed = [name for name, flag in row["acceptance"].items() if not flag]
            lines.append(f"Ориентиры: выполнены {len(passed)} из {len(row['acceptance'])}. Не выполнены: {', '.join(failed) or 'нет'}.")
        if row.get("failure"):
            lines.append(f"Прогон не сошёлся: {row['failure']}.")
    lines.append("")
    return "\n".join(lines)


def _windows(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    rows = [row for row in [baseline, *full] if row is not None and row.get("time_ranges")]
    if not rows:
        return ""
    lines = ["## Окна по времени", "", "Относительная \\(L_2\\) температуры на плотной сетке.", ""]
    header = "| Окно | " + " | ".join(str(row["label"]) for row in rows) + " |"
    lines.extend((header, "| --- | " + " | ".join("---" for _ in rows) + " |"))
    for index, window in enumerate(rows[0]["time_ranges"]):
        values = " | ".join(_sci(row["time_ranges"][index]["relative_l2"]) for row in rows)
        lines.append(f"| {window['label']} | {values} |")
    lines.extend(("", "RMSE потока против FD на тех же окнах.", ""))
    lines.extend((header, "| --- | " + " | ".join("---" for _ in rows) + " |"))
    for index, window in enumerate(rows[0]["time_ranges"]):
        values = " | ".join(_sci(row["time_ranges"][index]["flux_rmse_vs_fd"]) for row in rows)
        lines.append(f"| {window['label']} | {values} |")
    lines.append("")
    return "\n".join(lines)


def _probes(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    del baseline, full
    return ""


def _profiles(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    lines = [
        "## Поток в слоях",
        "",
        "RMSE ниже — между потоком сети и потоком граней схемы внутри слоя, без самой грани стыка. "
        "Момент \\(10^{-5}\\) не лежит на сетке \\(\\Delta t = 2.5 \\times 10^{-5}\\). "
        "Для него температура эталона линейно интерполируется между соседними уровнями, "
        "и это не новый эталон. Остальные моменты взяты с узлов.",
        "",
    ]
    found = False
    for row in [baseline, *full]:
        if row is None or not row.get("flux_profile_snapshots"):
            continue
        found = True
        lines.append(f"{row['label']}.")
        lines.append("")
        lines.append("| t | источник FD | RMSE слоя 1 | RMSE слоя 2 | q1 | q2 | q FD |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for item in row["flux_profile_snapshots"]:
            lines.append(
                "| {time} | {source} | {a} | {b} | {q1} | {q2} | {qfd} |".format(
                    time=_sci(item["time"]),
                    source=item["fd_source"],
                    a=_sci(item["rmse_layer_1"]),
                    b=_sci(item["rmse_layer_2"]),
                    q1=_sci(item["interface_flux_1"]),
                    q2=_sci(item["interface_flux_2"]),
                    qfd=_sci(item["interface_flux_fd"]),
                )
            )
        lines.append("")
    if not found:
        return ""
    return "\n".join(lines)


def _interfaces(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    lines = ["## Стык", ""]
    found = False
    for row in [baseline, *full]:
        if row is None or "score_inputs" not in row:
            continue
        found = True
        view = row["score_inputs"]
        dense = row.get("interface_dense") or {}
        lines.append(
            f"{row['label']}: \\(q(0) = ({_sci(view['flux_1_at_0'])}, {_sci(view['flux_2_at_0'])})\\), "
            f"FD {_sci(view['flux_fd_at_0'])}, ошибка {_sci(view['initial_flux_error'])}. "
            f"На сетке эксперимента 4 максимум \\(|\\Delta T|\\) = {_sci(view['temperature_jump_max'])}, "
            f"RMSE \\(\\Delta T\\) = {_sci(view['temperature_jump_rmse'])}, "
            f"максимум \\(|\\Delta q|\\) = {_sci(view['flux_mismatch_max'])}, "
            f"RMSE \\(\\Delta q\\) = {_sci(view['flux_mismatch_rmse'])}, "
            f"максимум \\(|\\Delta q| / q_{{scale}}\\) = {_sci(view['flux_mismatch_over_scale'])}."
        )
        if dense:
            lines.append(
                f"На плотной сетке максимум \\(|\\Delta T|\\) = {_sci(dense['temperature_jump_max'])}, "
                f"RMSE \\(\\Delta T\\) = {_sci(dense['temperature_jump_rmse'])}, "
                f"максимум \\(|\\Delta q|\\) = {_sci(dense['flux_jump_max'])}, "
                f"RMSE \\(\\Delta q\\) = {_sci(dense['flux_jump_rmse'])}."
            )
        lines.append("")
    if not found:
        return ""
    return "\n".join(lines)


def _residuals(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    lines = [
        "## Невязка",
        "",
        "Плотная сетка чувствительнее к \\(t = 0\\). Рядом — сетка эксперимента 4, на которой опубликован RMSE около \\(1.36 \\times 10^{-2}\\).",
        "",
    ]
    found = False
    for row in [baseline, *full]:
        if row is None or "residuals_dense" not in row:
            continue
        found = True
        dense = row["residuals_dense"]
        headline = row["residuals_headline"]
        lines.append(
            f"{row['label']}, плотная сетка: RMSE { _sci(dense['layer_1_rmse']) } и { _sci(dense['layer_2_rmse']) }, "
            f"MAE { _sci(dense['layer_1_mae']) } и { _sci(dense['layer_2_mae']) }, "
            f"максимум { _sci(dense['layer_1_max']) } и { _sci(dense['layer_2_max']) }."
        )
        lines.append(
            f"Сетка эксперимента 4: RMSE { _sci(headline['layer_1_rmse']) } и { _sci(headline['layer_2_rmse']) }, "
            f"MAE { _sci(headline['layer_1_mae']) } и { _sci(headline['layer_2_mae']) }, "
            f"максимум { _sci(headline['layer_1_max']) } и { _sci(headline['layer_2_max']) }."
        )
        lines.append("")
    if not found:
        return ""
    return "\n".join(lines)


def _published_comparison() -> str:
    exp4 = PUBLISHED["exp4"]
    later = PUBLISHED["exp4_1_c"]
    cut = PUBLISHED["exp4_2_c"]
    return "\n".join(
        (
            "## Сравнение с экспериментами 4, 4.1 и 4.2",
            "",
            "Числа этого раздела взяты из README тех экспериментов и здесь заново не обучались. "
            "Повторно измерен только checkpoint эксперимента 4, его метрики лежат в `baseline/`.",
            "",
            f"Эксперимент 4: относительная \\(L_2\\) { _sci(exp4['relative_l2']) }, "
            f"ошибка начального потока { _sci(exp4['initial_flux_error']) }, "
            f"RMSE потока на \\([0, 0.01]\\) { _sci(exp4['flux_rmse_0_01']) }, "
            f"средняя невязка { _sci(exp4['mean_residual_rmse']) }, "
            f"поздняя \\(L_2\\) { _sci(exp4['late_relative_l2']) }.",
            "",
            f"Лучший по счёту полный прогон 4.1, E4.1-C: относительная \\(L_2\\) { _sci(later['relative_l2']) }, "
            f"начальный поток { _sci(later['initial_flux_error']) }. Начальный слой он не исправил.",
            "",
            f"Лучший полный прогон 4.2, вариант C: относительная \\(L_2\\) { _sci(cut['relative_l2']) }, "
            f"ошибка начального потока { _sci(cut['initial_flux_error']) }, "
            f"средняя невязка выросла примерно в {float(cut['residual_factor']):.2f} раза. "
            "На разрезе остались скачки производной и потока.",
            "",
        )
    )


def _limits() -> str:
    return "\n".join(
        (
            "## Ограничения",
            "",
            "Замкнутого ряда для \\(k_1 \\ne k_2\\) нет. Эталон — неявный Эйлер первого порядка по времени. "
            "Полное обучение выбранных вариантов выполнено один раз при seed 0. "
            "Короткий отбор короче полного и не доказывает то же упорядочение на полном бюджете; "
            "правило выбора до просмотра полных метрик не менялось. "
            "Веса после просмотра результатов не подстраивались. "
            "Масштаб 0.1 отдельно не обучался, потому что совпадает с вариантом B. "
            "Интерполяция потока в момент \\(10^{-5}\\) не является измельчением схемы.",
            "",
        )
    )


def _conclusion(baseline: dict[str, object] | None, full: list[dict[str, object]]) -> str:
    lines = ["## Выводы", ""]
    if baseline is None or "score_inputs" not in baseline:
        lines.append("Checkpoint эксперимента 4 в этом каталоге ещё не оценён, поэтому вывод по полным прогонам не сформулирован.")
        lines.append("")
        return "\n".join(lines)
    failed = [row for row in full if row.get("failure") or "score_inputs" not in row]
    full = [row for row in full if row.get("score_inputs")]
    for row in failed:
        lines.append(f"{row.get('label', row.get('name'))} не дал метрик: {row.get('failure')}.")
    if failed:
        lines.append("")
    if not full:
        lines.append("Полные прогоны в каталоге отсутствуют или не сошлись. Вывод по короткому отбору нельзя подменять полным бюджетом.")
        lines.append("")
        return "\n".join(lines)
    base = baseline["score_inputs"]
    ranked = sorted(full, key=lambda row: composite_score(row["score_inputs"], base))
    best = ranked[0]
    best_view = best["score_inputs"]
    score = composite_score(best_view, base)
    lines.append(
        f"По тому же счёту, что и отбор, но уже против checkpoint A, меньшая сумма у {best['label']}: {score:.3f}. "
        f"Относительная \\(L_2\\) { _sci(best_view['relative_l2']) } против { _sci(base['relative_l2']) }, "
        f"ошибка потока в нуле { _sci(best_view['initial_flux_error']) } против { _sci(base['initial_flux_error']) }, "
        f"RMSE потока на \\([0, 0.01]\\) { _sci(best_view['flux_rmse_0_01']) } против { _sci(base['flux_rmse_0_01']) }, "
        f"поздняя \\(L_2\\) { _sci(best_view['late_relative_l2']) } против { _sci(base['late_relative_l2']) }, "
        f"средняя плотная невязка { _sci(best_view['mean_residual_rmse']) } против { _sci(base['mean_residual_rmse']) }."
    )
    lines.append("")
    lines.append(
        "Счёт складывает отношения и поэтому может поставить выше прогон с точным потоком в одной точке "
        "и плохим ростом после нуля. Ниже каждый полный прогон сравнивается с checkpoint отдельно."
    )
    lines.append("")
    any_rise = False
    any_residual_ok = False
    any_late_ok = False
    for row in full:
        view = row["score_inputs"]
        hard_fixed = float(view["initial_flux_error"]) <= 0.05 and float(view["initial_condition_mae"]) < 1e-4
        rise_fixed = float(view["flux_rmse_0_01"]) < float(base["flux_rmse_0_01"])
        late_ok = float(view["late_relative_l2"]) <= 1.5 * float(base["late_relative_l2"])
        residual_ok = float(view["mean_residual_rmse"]) <= float(base["mean_residual_rmse"])
        any_rise = any_rise or rise_fixed
        any_residual_ok = any_residual_ok or residual_ok
        any_late_ok = any_late_ok or late_ok
        early = _window(row, "[0, 0.001)")
        early_base = _window(baseline, "[0, 0.001)")
        late = _window(row, "[0.02, 0.1]")
        late_base = _window(baseline, "[0.02, 0.1]")
        lines.append(
            f"{row['label']}: начальный поток { _sci(view['initial_flux_error']) }, "
            f"MAE начальной температуры { _sci(view['initial_condition_mae']) }. "
            + (
                "Температура и поток в момент нуля зафиксированы архитектурой."
                if hard_fixed
                else "Начальный слой в момент нуля архитектурой не удержан."
            )
        )
        lines.append(
            f"RMSE потока на \\([0, 0.01]\\) { _sci(view['flux_rmse_0_01']) } против { _sci(base['flux_rmse_0_01']) }. "
            f"Позднее окно { _sci(view['late_relative_l2']) } против { _sci(base['late_relative_l2']) }. "
            f"Плотная невязка { _sci(view['mean_residual_rmse']) } против { _sci(base['mean_residual_rmse']) }. "
            f"Скачок температуры { _sci(view['temperature_jump_max']) } против { _sci(base['temperature_jump_max']) }, "
            f"рассогласование потоков { _sci(view['flux_mismatch_over_scale']) } против { _sci(base['flux_mismatch_over_scale']) }."
        )
        if early and early_base and late and late_base:
            lines.append(
                f"Относительная \\(L_2\\) на \\([0, 0.001)\\): { _sci(early['relative_l2']) } против { _sci(early_base['relative_l2']) }. "
                f"На \\([0.02, 0.1]\\): { _sci(late['relative_l2']) } против { _sci(late_base['relative_l2']) }."
            )
        if hard_fixed and not rise_fixed:
            lines.append("Точный момент \\(t = 0\\) здесь не сопровождается лучшим ростом потока на \\([0, 0.01]\\).")
        elif rise_fixed and not residual_ok:
            lines.append("Рост потока на этом окне лучше checkpoint, но невязка выросла. Одним полем задачу начального слоя считать решённой нельзя.")
        lines.append("")
    lines.extend(_corner_paragraph(full))
    lines.append(_next_step(any_rise, any_residual_ok, any_late_ok))
    lines.append("")
    return "\n".join(lines)


def _corner_paragraph(full: list[dict[str, object]]) -> list[str]:
    lines = [
        "Вдали от стыка жёсткое условие оставляет \\(T_t(x, 0)\\) свободной, и сеть может приблизить \\(k_i T_{0,xx}\\). "
        "На самом стыке две локальные цели различаются в пять раз, а след температуры один. "
        "Большой максимум невязки у такого прогона — это невязка в угле \\((\\xi, 0)\\), а не отдельный штраф."
    ]
    for row in full:
        probe = row.get("initial_probe") or []
        left = next((item for item in probe if item.get("label") == "0.5-"), None)
        right = next((item for item in probe if item.get("label") == "0.5+"), None)
        if left is None or right is None or "residuals_dense" not in row:
            continue
        lines.append(
            f"{row['label']}: \\(T_t(0.5^-) = { _sci(left['temperature_t']) }\\) при \\(k_1 T_{{0,xx}} = { _sci(left['local_pde_temperature_t']) }\\), "
            f"\\(T_t(0.5^+) = { _sci(right['temperature_t']) }\\) при \\(k_2 T_{{0,xx}} = { _sci(right['local_pde_temperature_t']) }\\). "
            f"Максимум плотной невязки { _sci(row['residuals_dense']['layer_1_max']) } и { _sci(row['residuals_dense']['layer_2_max']) }."
        )
    lines.append("")
    return lines


def _next_step(any_rise: bool, any_residual_ok: bool, any_late_ok: bool) -> str:
    if any_rise and any_residual_ok and any_late_ok:
        return (
            "Хотя бы один полный прогон улучшил ранний поток, не ухудшив позднюю ошибку и невязку. "
            "Этого ещё мало для \\(k(T)\\): нужен другой seed и проверка, что слой около стыка не держится на одном масштабе."
        )
    return (
        "Ни один полный прогон не закрыл одновременно рост потока, позднюю ошибку и невязку. "
        "Точный момент \\(t = 0\\) эту тройку не заменяет. Переходить к \\(k_1(T)\\) и \\(k_2(T)\\) рано. "
        "Следующий шаг при постоянных \\(k\\) — отдельное представление быстрого слоя около стыка, "
        "где односторонние \\(T_t\\) несовместны, а не подгонка сети к отдельным узлам конечной разности."
    )


def _window(row: dict[str, object], label: str) -> dict[str, object] | None:
    for item in row.get("time_ranges") or []:
        if item.get("label") == label:
            return item
    return None


def _full_runs(output_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for family in ("hard_initial", "time_scaled", "initial_layer"):
        family_dir = output_dir / family
        if not family_dir.is_dir():
            continue
        for path in sorted(family_dir.glob("*/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("phase") == "full":
                rows.append(payload)
    return rows


def _load(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sci(value: object) -> str:
    number = float(value)
    return f"{number:.3e}"


def _files(output_dir: Path, exp4_dir: Path) -> str:
    return "\n".join(
        (
            "## Файлы",
            "",
            f"Каталог: `{output_dir}`.",
            f"Checkpoint варианта A: `{exp4_dir / 'checkpoint.pt'}`.",
            "",
            "Повторная оценка A лежит в `baseline/`. Короткий отбор — в `screen/`. "
            "Полные прогоны, если они выбраны, лежат в `hard_initial/`, `time_scaled/` и `initial_layer/`. "
            "Сводка — в `comparison/` и `figures/`. Копии метрик и checkpoint — в `metrics/` и `checkpoints/`.",
            "",
            "Ключи счёта: " + ", ".join(f"`{key}`" for key in SCORE_KEYS) + ".",
            "",
        )
    )
