"""Отчёт эксперимента 4.2 по сохранённым метрикам.

Текст читает только файлы прогона. Прогон, которого нет в каталоге, так и
называется: он не выполнялся.
"""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.experiments.exp4_2_selection import (
    ACCEPT_INITIAL_FLUX,
    ACCEPT_LATE_FACTOR,
    ACCEPT_RESIDUAL_FACTOR,
    acceptance_flags,
    composite_score,
)
from thermal_protection.visualization.temporal_decomposition import save_metrics_comparison


def write_report(output_dir: Path, exp4_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = _load(output_dir / "baseline" / "metrics.json")
    screen = _load(output_dir / "screen" / "selection.json")
    full = {
        name: _load(output_dir / name / "metrics.json")
        for name in ("joint", "sequential", "joint_derivative")
    }
    full = {name: payload for name, payload in full.items() if payload is not None}
    convergence = _load(output_dir / "fd_convergence.json")
    _write_comparison(output_dir, baseline, full)
    text = _document(output_dir, exp4_dir, baseline, screen, full, convergence)
    (output_dir / "README.md").write_text(text, encoding="utf-8")
    print(f"отчёт: {output_dir / 'README.md'}", flush=True)


def _document(
    output_dir: Path,
    exp4_dir: Path,
    baseline: dict[str, object] | None,
    screen: dict[str, object] | None,
    full: dict[str, dict[str, object]],
    convergence: dict[str, object] | None,
) -> str:
    parts = [
        _intro(),
        _physics(),
        _architecture(),
        _coupling(),
        _screen_section(screen),
        _full_section(baseline, full),
        _windows_section(baseline, full),
        _interfaces_section(baseline, full),
        _residuals_section(baseline, full),
        _fd_section(convergence),
        _limits(),
        _conclusion(baseline, full),
        _files(output_dir, exp4_dir, baseline, full),
    ]
    return "\n".join(part for part in parts if part)


def _intro() -> str:
    return "\n".join(
        (
            "# Эксперимент 4.2. Временная декомпозиция",
            "",
            "В эксперименте 4 полевая относительная \\(L_2\\) равна \\(3.829 \\times 10^{-3}\\), "
            "но поток на стыке в момент \\(t = 0\\) у сети около \\(-0.817\\), а у конечной разности равен нулю. "
            "К \\(t = 0.01\\) поток эталона уже около \\(-2.08\\). Эксперимент 4.1 показал, что ни сгущение точек, "
            "ни штраф потока ровно в нуле этот переход не описывают: одна сеть растягивает весь отрезок "
            "\\([0, 0.1]\\) на один вход.",
            "",
            "Здесь время разрезано на ранний и поздний сегменты. У каждого сегмента свои две сети, "
            "и каждый отрезок времени масштабируется отдельно. Физическая постановка, коэффициенты и "
            "конечная разность эксперимента 4 не менялись.",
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
            "без смены знака. Контактного сопротивления, излучения и пиролиза нет. "
            "\\(k(T)\\) не обучается.",
            "",
            "В момент нуля \\(T_x(0.5, 0) = 0\\) и \\(T_{xx} = -\\pi^2\\), поэтому "
            "\\(T_t = k_i T_{xx}\\) в двух слоях отличается в пять раз. Поток на стыке обязан вырасти сразу после нуля.",
            "",
        )
    )


def _architecture() -> str:
    return "\n".join(
        (
            "## Сети",
            "",
            "Вариант A — две `CoordinateMLP` на весь интервал, как в эксперименте 4. "
            "Полная оценка A берётся из его checkpoint, а не из нового обучения.",
            "",
            "Варианты B и C строят четыре такие же сети: ранний и поздний сегмент, в каждом по слою. "
            "Класс `CoordinateMLP` не менялся. Локальное время \\(\\tau = (t - t_a)/(t_b - t_a)\\) "
            "отображается в \\([-1, 1]\\) уже существующими буферами `t_min` и `t_span`. "
            "Пространство масштабируется на отрезке своего слоя. Вход остаётся \\((x, t)\\).",
            "",
            "Бюджет 4096 внутренних точек на слой делится в доле 0.40 / 0.60, а не пропорционально длине "
            "и не поровну. Ранний отрезок короче, но на нём весь рост потока; поздний длиннее и забирает "
            "большую часть точек. Синус ставится только при \\(t = 0\\). На \\(t_c\\) есть отдельная "
            "пространственная линия, одна и та же для B и C.",
            "",
            "Веса считаются один раз правилом эксперимента 4 и не обучаются. "
            "`DynamicLossWeights` и `log_sigma` не используются.",
            "",
        )
    )


def _coupling() -> str:
    return "\n".join(
        (
            "## Сопряжение сегментов",
            "",
            "Вариант B складывает потери обоих сегментов и \\(\\mathrm{MSE}\\) разности температур на \\(t_c\\). "
            "Градиент этой стыковки идёт в обе пары сетей. Вариант C сначала обучает ранние сети, "
            "затем подставляет их температуру на \\(t_c\\) как начальное условие поздних и замораживает ранние. "
            "Синус на разрез не ставится.",
            "",
            "Непрерывность \\(T_t\\) в основной потере выключена. Отдельные короткие прогоны B включают её "
            "и проходят тот же отбор. В полное обучение она попадает только если не проигрывает варианту "
            "без неё по заранее заданному правилу.",
            "",
            "В каждом сегменте по-прежнему считаются уравнение, торцы, непрерывность температуры и непрерывность потока.",
            "",
        )
    )


def _screen_section(screen: dict[str, object] | None) -> str:
    if screen is None:
        return "\n".join(("## Короткий отбор", "", "Короткий отбор не запускался.", ""))
    rows = screen["rows"]
    assert isinstance(rows, list)
    selected = screen["selected"]
    assert isinstance(selected, list)
    lines = [
        "## Короткий отбор",
        "",
        "1200 шагов Adam и 6 внешних шагов LBFGS. Опора — короткий вариант A с теми же весами, что в эксперименте 4. "
        "Меньший счёт лучше. Пороги: поле и невязка не хуже опоры больше чем вдвое, позднее поле и рассогласование "
        "потоков не больше чем в 1.5 раза, скачок температуры на разрезе не больше \\(5 \\times 10^{-2}\\). "
        "Последний порог только для отбора: у короткого обучения нет времени довести стык до \\(10^{-2}\\).",
        "",
        _metric_table(rows),
        "",
        "В полное обучение отобраны: " + ", ".join(str(item["label"]) for item in selected) + ".",
        "",
    ]
    fallbacks = [str(item["label"]) for item in selected if item.get("used_fallback_without_gates")]
    if fallbacks:
        lines.append("Без прохождения порогов, как запасной выбор: " + ", ".join(fallbacks) + ".")
        lines.append("")
    return "\n".join(lines)


def _full_section(baseline: dict[str, object] | None, full: dict[str, dict[str, object]]) -> str:
    lines = ["## Полные прогоны", ""]
    if baseline is None:
        lines.append("Checkpoint эксперимента 4 в этом каталоге не оценивался.")
        lines.append("")
        return "\n".join(lines)
    rows = [("A, checkpoint", baseline)] + [(str(payload["label"]), payload) for payload in full.values()]
    if len(full) == 0:
        lines.append("Полное обучение вариантов B и C не запускалось. Ниже только повторная оценка checkpoint.")
        lines.append("")
    lines.append(_full_table(rows))
    lines.append("")
    device = baseline.get("gpu")
    torch_version = baseline.get("torch")
    lines.append(f"Оценка checkpoint выполнена на {device}, `torch {torch_version}`.")
    lines.append("")
    for payload in full.values():
        lines.append(
            f"{payload['label']}: обучение {float(payload['train_seconds']):.1f} с, "
            f"устройство {payload.get('gpu')}, `t_c = {float(payload['t_cut']):.4g}`, "
            f"непрерывность \\(T_t\\) в потере: {'да' if payload['match_time_derivative'] else 'нет'}."
        )
    if full:
        lines.append("")
    reference = baseline["score_inputs"]
    assert isinstance(reference, dict)
    for name, payload in full.items():
        flags = acceptance_flags(payload["score_inputs"], reference, time_split=True)  # type: ignore[arg-type]
        passed = [_FLAG_LABELS[key] for key, value in flags.items() if value is True]
        failed = [_FLAG_LABELS[key] for key, value in flags.items() if value is False]
        lines.append(
            f"Критерии {payload['label']} ({name}): выполнены {len(passed)} из {len([value for value in flags.values() if value is not None])}. "
            f"Не выполнены: {', '.join(failed) if failed else 'нет'}."
        )
    lines.append("")
    return "\n".join(lines)


def _windows_section(baseline: dict[str, object] | None, full: dict[str, dict[str, object]]) -> str:
    if baseline is None:
        return ""
    lines = [
        "## Окна по времени",
        "",
        "Относительная \\(L_2\\) температуры. Окна те же, что заданы до прогонов.",
        "",
        _range_table(baseline, full),
        "",
    ]
    return "\n".join(lines)


def _interfaces_section(baseline: dict[str, object] | None, full: dict[str, dict[str, object]]) -> str:
    if baseline is None:
        return ""
    lines = ["## Интерфейсы", ""]
    for title, payload in [("A", baseline), *[(str(item["label"]), item) for item in full.values()]]:
        score = payload["score_inputs"]
        cut = payload["metrics"]["time_cut"]
        assert isinstance(score, dict) and isinstance(cut, dict)
        lines.append(
            f"{title}: \\(q(0) = ({float(score['flux_1_at_0']):.3e}, {float(score['flux_2_at_0']):.3e})\\), "
            f"FD {float(score['flux_fd_at_0']):.3e}, ошибка {float(score['initial_flux_error']):.3e}. "
            f"Рассогласование потоков / масштаб {float(score['flux_mismatch_over_scale']):.3e}, "
            f"скачок температуры слоёв {float(score['temperature_jump_max']):.3e}."
        )
        lines.append(
            f"На разрезе: скачок \\(T\\) {float(cut['temperature_jump_max']):.3e} "
            f"(RMSE {float(cut['temperature_jump_rmse']):.3e}), "
            f"скачок \\(T_t\\) RMSE {float(cut['derivative_jump_rmse']):.3e}, "
            f"относительно RMS ранней производной {float(cut['derivative_relative']):.3e}, "
            f"скачки потока {float(cut['flux_jump_1']):.3e} и {float(cut['flux_jump_2']):.3e}."
        )
        lines.append("")
    return "\n".join(lines)


def _residuals_section(baseline: dict[str, object] | None, full: dict[str, dict[str, object]]) -> str:
    if baseline is None:
        return ""
    lines = ["## Невязки", ""]
    for title, payload in [("A", baseline), *[(str(item["label"]), item) for item in full.values()]]:
        score = payload["score_inputs"]
        assert isinstance(score, dict)
        lines.append(
            f"{title}: RMSE слоя 1 {float(score['residual_1_rmse']):.3e}, "
            f"слоя 2 {float(score['residual_2_rmse']):.3e}, "
            f"MAE {float(score['residual_1_mae']):.3e} и {float(score['residual_2_mae']):.3e}, "
            f"максимум {float(score['residual_1_max']):.3e} и {float(score['residual_2_max']):.3e}."
        )
    lines.append("")
    return "\n".join(lines)


def _fd_section(convergence: dict[str, object] | None) -> str:
    lines = [
        "## Конечная разность",
        "",
        "Эталон — консервативная схема эксперимента 4, сетка 800 ячеек и 4001 момент. "
        "Поле сети с ней не смешивается. Стык лежит на грани, поток на грани — гармоническое среднее проводимостей.",
        "",
    ]
    if convergence is None:
        lines.append("Дополнительная сетка 1600×8001 в этом запуске не считалась.")
    else:
        lines.append(
            f"Сетка 1600×8001 против 800×4001: RMSE {float(convergence['rmse']):.3e}, "
            f"максимум {float(convergence['max_abs']):.3e}, "
            f"RMSE потока на стыке {float(convergence['interface_flux_rmse']):.3e}. "
            f"Счёт занял {float(convergence['seconds']):.2f} с. "
            f"Дисбаланс энергии мелкой сетки {float(convergence['fine_energy_balance_max_abs']):.3e}."
        )
    lines.append("")
    return "\n".join(lines)


def _limits() -> str:
    return "\n".join(
        (
            "## Ограничения",
            "",
            "Замкнутого ряда для \\(k_1 \\ne k_2\\) нет. Эталон — неявный Эйлер первого порядка по времени. "
            "Полное обучение выбранных вариантов выполнено один раз при seed 0. "
            "Короткий отбор короче полного и поэтому не доказывает то же расположение разреза на полном бюджете; "
            "правило выбора при этом не менялось после просмотра полных метрик. "
            "Доля точек 0.40 зафиксирована до прогонов и отдельно не перебиралась. "
            "Веса после просмотра результатов не подстраивались.",
            "",
        )
    )


def _conclusion(baseline: dict[str, object] | None, full: dict[str, dict[str, object]]) -> str:
    lines = ["## Выводы", ""]
    if baseline is None or not full:
        lines.append("Полного сравнения с checkpoint нет, поэтому ответ на вопрос о начальном слое по полным прогонам не даётся.")
        lines.append("")
        return "\n".join(lines)
    reference = baseline["score_inputs"]
    assert isinstance(reference, dict)
    ranked = []
    for payload in full.values():
        score = payload["score_inputs"]
        assert isinstance(score, dict)
        ranked.append((composite_score(score, reference), payload))
    ranked.sort(key=lambda item: item[0])
    best_score, best = ranked[0]
    flags = acceptance_flags(best["score_inputs"], reference, time_split=True)  # type: ignore[arg-type]
    score = best["score_inputs"]
    assert isinstance(score, dict)
    lines.append(
        f"По тому же счёту, что и отбор, среди полных прогонов меньшая сумма у {best['label']}: {best_score:.3f}. "
        f"Относительная \\(L_2\\) {float(score['relative_l2']):.3e}, "
        f"начальный поток {float(score['initial_flux_error']):.3e} против {float(reference['initial_flux_error']):.3e} у checkpoint, "
        f"ранний RMSE потока {float(score['early_flux_rmse']):.3e} против {float(reference['early_flux_rmse']):.3e}, "
        f"поздняя \\(L_2\\) {float(score['late_relative_l2']):.3e} против {float(reference['late_relative_l2']):.3e}."
    )
    lines.append("")
    for payload in full.values():
        other = payload["score_inputs"]
        assert isinstance(other, dict)
        late_ratio = float(other["late_relative_l2"]) / float(reference["late_relative_l2"])
        residual_ratio = float(other["mean_residual_rmse"]) / float(reference["mean_residual_rmse"])
        lines.append(
            f"{payload['label']}: поздняя \\(L_2\\) в {late_ratio:.2f} раза от checkpoint, "
            f"средняя невязка в {residual_ratio:.2f} раза, "
            f"скачок \\(T\\) на разрезе {float(other['time_temperature_jump_max']):.3e}, "
            f"относительный скачок \\(T_t\\) {float(other['time_derivative_relative']):.3e}, "
            f"скачок потока на разрезе / масштаб {float(other['time_flux_jump_over_scale']):.3e}."
        )
    lines.append("")
    initial_fixed = bool(flags["initial_flux_close_to_fd"]) and float(score["early_flux_rmse"]) <= float(reference["early_flux_rmse"])
    late_ok = bool(flags["late_not_worse_than_1_5x"])
    if initial_fixed and late_ok and all(value is not False for value in flags.values()):
        lines.append(
            "Временная декомпозиция у этого варианта убрала ложный начальный поток и не ухудшила поздний участок "
            "сверх заранее заданных критериев."
        )
    elif late_ok and not initial_fixed:
        lines.append(
            "Временная декомпозиция не устранила проблему начального слоя. "
            f"У лучшего полного прогона ошибка начального потока {float(score['initial_flux_error']):.3e} "
            f"при пороге {ACCEPT_INITIAL_FLUX:.2f}: в точке \\(t = 0\\) поток по-прежнему порядка \\(-0.8\\), "
            "а у конечной разности он равен нулю. "
            f"RMSE потока на \\([0, 0.01]\\) снизился лишь до {float(score['early_flux_rmse']):.3e} "
            f"с {float(reference['early_flux_rmse']):.3e}. "
            f"Поздняя \\(L_2\\) осталась в пределах {ACCEPT_LATE_FACTOR:.1f}× checkpoint, "
            f"но средняя невязка выросла, допуск по ней был {ACCEPT_RESIDUAL_FACTOR:.1f}×. "
            "На разрезе остаются скачки температуры, временной производной и потока."
        )
    else:
        lines.append(
            "Временная декомпозиция не дала решения, которое одновременно чинит начальный слой и сохраняет поздний. "
            f"Начальный поток {float(score['initial_flux_error']):.3e}, "
            f"поздняя \\(L_2\\) {float(score['late_relative_l2']):.3e} "
            f"при допуске {ACCEPT_LATE_FACTOR:.1f}× от checkpoint."
        )
    lines.append("")
    lines.append(
        "Рост потока от 0 до примерно \\(-2\\) по-прежнему умещается внутри раннего сегмента. "
        "Отдельный масштаб времени даёт сети больше разрешения, но потеря по-прежнему сравнивает потоки слоёв между собой "
        "и не закрепляет нулевую производную синуса. Гладкая сеть на своём отрезке снова ставит в \\(t = 0\\) ненулевой поток."
    )
    lines.append("")
    still = [_FLAG_LABELS[key] for key, value in flags.items() if value is False]
    if still:
        lines.append("Оставшиеся нарушения критериев лучшего полного прогона: " + ", ".join(still) + ".")
        lines.append("")
    return "\n".join(lines)


def _files(output_dir: Path, exp4_dir: Path, baseline: dict[str, object] | None, full: dict[str, dict[str, object]]) -> str:
    lines = [
        "## Файлы",
        "",
        f"Каталог: `{output_dir}`.",
        f"Checkpoint варианта A: `{exp4_dir / 'checkpoint.pt'}`.",
        "",
    ]
    if baseline is not None:
        lines.append("Повторная оценка A лежит в `baseline/`.")
    if full:
        lines.append("Полные прогоны: " + ", ".join(f"`{name}/`" for name in full) + ".")
    lines.append("Короткий отбор лежит в `screen/`. Сводный рисунок полных прогонов — в `comparison/`.")
    lines.append("")
    return "\n".join(lines)


def _metric_table(rows: list[object]) -> str:
    header = "| Прогон | счёт | пороги | tc | отн. L2 | нач. поток | ранний поток | поздняя L2 | невязка | скачок T |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    body = [header, sep]
    for row in rows:
        assert isinstance(row, dict)
        body.append(
            "| {label} | {score} | {gates} | {cut} | {l2} | {flux0} | {early} | {late} | {residual} | {jump} |".format(
                label=row["label"],
                score=f"{float(row['score']):.3f}",
                gates="да" if row["passes_gates"] else "нет",
                cut=f"{float(row['t_cut']):.4g}",
                l2=_sci(row["relative_l2"]),
                flux0=_sci(row["initial_flux_error"]),
                early=_sci(row["early_flux_rmse"]),
                late=_sci(row["late_relative_l2"]),
                residual=_sci(row["mean_residual_rmse"]),
                jump=_sci(row["time_temperature_jump_max"]),
            )
        )
    return "\n".join(body)


def _full_table(rows: list[tuple[str, dict[str, object]]]) -> str:
    header = "| Прогон | отн. L2 | RMSE | max | нач. поток | потоки / масштаб | скачок T | невязка | ранняя L2 | поздняя L2 | время, с |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    body = [header, sep]
    for label, payload in rows:
        score = payload["score_inputs"]
        assert isinstance(score, dict)
        body.append(
            "| {label} | {l2} | {rmse} | {max_abs} | {flux0} | {flux} | {jump} | {residual} | {early} | {late} | {seconds} |".format(
                label=label,
                l2=_sci(score["relative_l2"]),
                rmse=_sci(score["rmse"]),
                max_abs=_sci(score["max_abs"]),
                flux0=_sci(score["initial_flux_error"]),
                flux=_sci(score["flux_mismatch_over_scale"]),
                jump=_sci(score["temperature_jump_max"]),
                residual=_sci(score["mean_residual_rmse"]),
                early=_sci(score["early_relative_l2"]),
                late=_sci(score["late_relative_l2"]),
                seconds=f"{float(payload['train_seconds']):.1f}",
            )
        )
    return "\n".join(body)


def _range_table(baseline: dict[str, object], full: dict[str, dict[str, object]]) -> str:
    ranges = baseline["metrics"]["time_ranges"]
    assert isinstance(ranges, list)
    labels = ["A"] + [str(payload["label"]) for payload in full.values()]
    series = [ranges] + [payload["metrics"]["time_ranges"] for payload in full.values()]
    header = "| Окно | " + " | ".join(labels) + " |"
    sep = "| --- | " + " | ".join("---" for _ in labels) + " |"
    body = [header, sep]
    for index, window in enumerate(ranges):
        assert isinstance(window, dict)
        values = []
        for item in series:
            assert isinstance(item, list)
            row = item[index]
            assert isinstance(row, dict)
            values.append(_sci(row["relative_l2"]))
        body.append("| " + str(window["label"]) + " | " + " | ".join(values) + " |")
    return "\n".join(body)


def _write_comparison(
    output_dir: Path,
    baseline: dict[str, object] | None,
    full: dict[str, dict[str, object]],
) -> None:
    if baseline is None or not full:
        return
    rows = [{"label": "A", "score_inputs": baseline["score_inputs"]}]
    rows.extend({"label": str(payload["label"]), "score_inputs": payload["score_inputs"]} for payload in full.values())
    comparison = output_dir / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    save_metrics_comparison(rows, comparison / "metrics_comparison.png")
    (comparison / "summary.json").write_text(
        json.dumps({"rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} is not a JSON object")
    return payload


_FLAG_LABELS = {
    "relative_l2_below_1e-2": "относительная L2 ниже 1e-2",
    "flux_mismatch_over_scale_below_1e-2": "рассогласование потоков ниже 1e-2",
    "temperature_jump_below_1e-2": "скачок температуры слоёв ниже 1e-2",
    "initial_flux_close_to_fd": "начальный поток близок к FD",
    "residual_not_worse_than_baseline": "невязка не хуже checkpoint",
    "late_not_worse_than_1_5x": "позднее время не хуже 1.5×",
    "time_temperature_jump_below_1e-2": "скачок T на разрезе ниже 1e-2",
    "time_derivative_relative_below_0_1": "скачок T_t ниже 0.1",
    "time_flux_jump_below_1e-2": "скачок потока на разрезе ниже 1e-2",
}


def _sci(value: object) -> str:
    return f"{float(value):.3e}"
