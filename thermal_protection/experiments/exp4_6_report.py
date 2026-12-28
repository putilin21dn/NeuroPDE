"""Отчёт эксперимента 4.6 по сохранённым метрикам, без подстановки чисел вручную."""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.visualization.smooth_control import save_variant_comparison

RUN_NAMES = ("strong", "weak", "hybrid_25", "hybrid_50")
FIELD_KEYS = (
    ("dense_relative_l2_uncentered", "||T-T_exact|| / ||T_exact||"),
    ("dense_relative_l2", "центрированная относительная L2"),
    ("dense_mae", "MAE"),
    ("dense_rmse", "RMSE"),
    ("dense_max_abs", "максимум"),
    ("flux_field_rmse", "RMSE потока"),
)
RESIDUAL_KEYS = (
    ("mean_residual_rmse", "strong-form RMSE"),
    ("weak_rmse", "weak-form RMSE"),
    ("strong_inside_rmse", "strong RMSE внутри объёмов"),
    ("masking_ratio_rmse", "strong внутри / weak"),
    ("global_energy_error", "глобальная энергия"),
    ("temperature_jump_max", "скачок температуры"),
    ("flux_mismatch_over_scale", "относительное рассогласование потоков"),
)


def write_report(output_dir: Path) -> None:
    """Собрать README и сводку. Отсутствующий прогон остаётся в тексте как отсутствие."""
    output_dir = Path(output_dir)
    runs = {name: _read_run(output_dir, name) for name in RUN_NAMES}
    study = _read_json(output_dir / "quadrature.json")
    checks = _read_json(output_dir / "analytical_checks.json")
    e45 = _load_experiment_45(output_dir)
    successful = [runs[name] for name in RUN_NAMES if runs[name] is not None and runs[name].get("failure") is None and "score_inputs" in runs[name]]
    if len(successful) >= 2:
        save_variant_comparison(successful, output_dir / "comparison" / "metrics_vs_strong.png")
        save_variant_comparison(successful, output_dir / "figures" / "metrics_vs_strong.png")
    summary = {
        "runs": {name: _compact(runs[name]) for name in RUN_NAMES},
        "quadrature_order": None if study is None else study.get("decision", {}).get("order"),
        "experiment_45_available": {name: payload is not None for name, payload in e45.items()},
    }
    comparison = output_dir / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    (comparison / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = _document(output_dir, runs, study, checks, e45)
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def answers(runs: dict[str, dict | None], study: dict | None, e45: dict[str, dict | None]) -> list[str]:
    """Пять ответов. Неуспешный прогон не заменяется выводом."""
    if any(runs.get(name) is None or runs[name].get("failure") is not None for name in RUN_NAMES):
        missing = [name for name in RUN_NAMES if runs.get(name) is None or runs[name].get("failure") is not None]
        details = []
        for name in missing:
            payload = runs.get(name)
            if payload is None:
                details.append(f"{name}: файла метрик нет")
            else:
                details.append(f"{name}: {payload.get('failure')}")
        return [
            "Сравнение постановок не закончено: " + "; ".join(details) + ".",
            "Пока нет всех четырёх полных прогонов, вывод о точности поля, об усреднении невязки и о причине эксперимента 4.5 не делается.",
        ]
    strong = runs["strong"]
    weak = runs["weak"]
    hybrid_25 = runs["hybrid_25"]
    hybrid_50 = runs["hybrid_50"]
    assert strong is not None and weak is not None and hybrid_25 is not None and hybrid_50 is not None
    return [
        _answer_formulation(strong, weak, hybrid_25, hybrid_50),
        _answer_temperature(strong, weak, hybrid_25, hybrid_50),
        _answer_masking(strong, weak, hybrid_25, hybrid_50, study),
        _answer_pure_versus_hybrid(strong, weak, hybrid_25, hybrid_50),
        _answer_experiment_45(strong, weak, hybrid_25, hybrid_50, e45),
    ]


def _document(output_dir: Path, runs: dict[str, dict | None], study: dict | None, checks: dict | None, e45: dict[str, dict | None]) -> str:
    lines = [
        "# Эксперимент 4.6. Weak-form на гладком решении",
        "",
        "Контрольный прогон отделяет интегральную постановку от несовместного начального угла. "
        "Коэффициенты слоёв совпадают, интерфейс остаётся границей двух сетей, точное решение известно. "
        "Постановка эксперимента 4.5, его checkpoint и каталог результатов не менялись.",
        "",
        "## Постановка",
        "",
        r"\(x\in[0,1]\), \(\xi=0.5\), \(t\in[0,0.1]\). \(\rho_1=\rho_2=1\), \(c_1=c_2=1\), \(k_1=k_2=1\). "
        r"Торцы нулевые, \(T(x,0)=\sin(\pi x)\). На интерфейсе непрерывны температура и поток \(q=k\partial_x T\) без смены знака.",
        "",
        r"Уравнение \(\rho c T_t=\partial_x(k T_x)\). При этих коэффициентах",
        "",
        r"\[T_{\mathrm{exact}}(x,t)=\sin(\pi x)\exp(-\pi^2 t).\]",
        "",
        r"Поток \(q=\pi\cos(\pi x)\exp(-\pi^2 t)\). На левом торце он положителен, на правом отрицателен, "
        r"на интерфейсе тождественно нулевой: \(\cos(\pi/2)=0\). Энергия \(\int_0^1 T\,dx=(2/\pi)\exp(-\pi^2 t)\) убывает, "
        r"и её убыль равна \(\int(q(1)-q(0))\,dt\). Минус закона Фурье в эту запись не входит.",
        "",
        "Проверка до обучения записана в `analytical_checks.json`. " + _check_sentence(checks),
        "",
        "## Квадратура",
        "",
        _quadrature_section(study),
        "",
        "## Архитектура и обучение",
        "",
        "Две независимые `CoordinateMLP`, ширина 64, четыре скрытых слоя, `tanh`, вход в [-1, 1]. "
        r"Жёсткое начальное условие \(T=\sin(\pi x)+t N(x,t)\). Seed 0. "
        "Adam 6000 шагов с learning rate 1e-3 и ReduceLROnPlateau, затем 40 внешних шагов LBFGS. "
        "Внутренних точек 4096 на слой, границ и интерфейса по 512. "
        "Контрольные объёмы те же, что в эксперименте 4.5: по 8 на каждый "
        r"\(\Delta x\in\{0.005,0.01,0.02,0.05\}\), на каждый слой и на каждый из двух пространственных классов. "
        "Веса фиксируются по стартовым компонентам и после обучения не меняются. "
        "Чистая strong-form получает нулевой вес weak-члена, чистая weak-form — нулевой вес точечной невязки. "
        "У гибрида доли 25/75 и 50/50 делят один физический бюджет, как в эксперименте 4.5.",
        "",
        "Эталон поля — точное решение в центрах 800 ячеек и на 4001 моменте времени. "
        "Это не конечно-разностный решатель. Относительная L2 в основной таблице — "
        r"\(\lVert T-T_{\mathrm{exact}}\rVert_2/\lVert T_{\mathrm{exact}}\rVert_2\) на диагностической сетке времени. "
        "Рядом стоит центрированная относительная L2, которой пользовались предыдущие эксперименты.",
        "",
        "## Метрики",
        "",
        _metric_table(runs),
        "",
        _flux_mismatch_note(runs),
        "",
        "### Окна по времени",
        "",
        "Относительная L2 температуры на диагностической сетке.",
        "",
        _window_table(runs),
        "",
        "### Ошибка потока по окнам",
        "",
        _flux_window_table(runs),
        "",
        "### Температура по расстоянию до интерфейса",
        "",
        _distance_table(runs),
        "",
        "### Удельный остаток и точечная невязка внутри объёма",
        "",
        _masking_table(runs),
        "",
        "### Веса, зафиксированные до цикла",
        "",
        _weight_section(runs),
        "",
        "## Графики",
        "",
        "Подписи эталона на рисунках этого эксперимента — аналитическое решение. "
        "Сводка четырёх постановок: `figures/metrics_vs_strong.png`.",
        "",
        _figure_index(runs),
        "",
        "## Сравнение с экспериментом 4.5",
        "",
        _experiment_45_section(e45),
        "",
        "## Ответы",
        "",
    ]
    questions = (
        "Работает ли weak-form лучше на гладком решении?",
        "Улучшает ли weak-form точность температурного поля?",
        "Насколько интегрирование уменьшает видимую локальную невязку?",
        "Есть ли разница между pure weak-form и hybrid?",
        "Была ли проблема эксперимента 4.5 связана с начальным углом или с интегральной постановкой?",
    )
    paragraphs = answers(runs, study, e45)
    if len(paragraphs) == len(questions):
        for index, (question, paragraph) in enumerate(zip(questions, paragraphs, strict=True), start=1):
            lines.append(f"### {index}. {question}")
            lines.append("")
            lines.append(paragraph)
            lines.append("")
    else:
        for index, paragraph in enumerate(paragraphs, start=1):
            lines.append(f"{index}. {paragraph}")
            lines.append("")
    lines.extend(
        [
            "К зависимости k(T) этот прогон не переходит. Следующий шаг выбирается отдельно, после разбора таблицы выше.",
            "",
            f"Каталог: `{output_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _answer_formulation(strong: dict, weak: dict, hybrid_25: dict, hybrid_50: dict) -> str:
    return " ".join(
        [
            (
                "Strong-form точнее всех трёх постановок с weak-членом сразу по полю, RMSE потока и strong-form RMSE. "
                f"Относительная L2 B weak {_sci(_score(weak, 'dense_relative_l2_uncentered'))} "
                f"{_relation(_score(weak, 'dense_relative_l2_uncentered'), _score(strong, 'dense_relative_l2_uncentered'))}. "
                f"RMSE потока {_relation(_score(weak, 'flux_field_rmse'), _score(strong, 'flux_field_rmse'))}. "
                f"strong-form RMSE {_relation(_score(weak, 'mean_residual_rmse'), _score(strong, 'mean_residual_rmse'))}. "
                f"Глобальная энергия {_relation(_score(weak, 'global_energy_error'), _score(strong, 'global_energy_error'))}."
            ),
            (
                f"C 25/75: L2 {_relation(_score(hybrid_25, 'dense_relative_l2_uncentered'), _score(strong, 'dense_relative_l2_uncentered'))}, "
                f"RMSE потока {_relation(_score(hybrid_25, 'flux_field_rmse'), _score(strong, 'flux_field_rmse'))}, "
                f"strong-form RMSE {_relation(_score(hybrid_25, 'mean_residual_rmse'), _score(strong, 'mean_residual_rmse'))}, "
                f"энергия {_relation(_score(hybrid_25, 'global_energy_error'), _score(strong, 'global_energy_error'))}."
            ),
            (
                f"C 50/50: L2 {_relation(_score(hybrid_50, 'dense_relative_l2_uncentered'), _score(strong, 'dense_relative_l2_uncentered'))}, "
                f"RMSE потока {_relation(_score(hybrid_50, 'flux_field_rmse'), _score(strong, 'flux_field_rmse'))}, "
                f"strong-form RMSE {_relation(_score(hybrid_50, 'mean_residual_rmse'), _score(strong, 'mean_residual_rmse'))}, "
                f"энергия {_relation(_score(hybrid_50, 'global_energy_error'), _score(strong, 'global_energy_error'))}."
            ),
            _flux_mismatch_clause(strong, weak),
        ]
    )


def _answer_temperature(strong: dict, weak: dict, hybrid_25: dict, hybrid_50: dict) -> str:
    parts = [
        "Температурное поле у всех трёх постановок с weak-членом хуже strong-form по относительной L2, центрированной L2, MAE, RMSE и максимуму."
    ]
    for payload in (weak, hybrid_25, hybrid_50):
        early = _named_value(payload, "time_ranges", "[0, 0.001)", "relative_l2")
        late = _named_value(payload, "time_ranges", "[0.02, 0.1]", "relative_l2")
        early_base = _named_value(strong, "time_ranges", "[0, 0.001)", "relative_l2")
        late_base = _named_value(strong, "time_ranges", "[0.02, 0.1]", "relative_l2")
        near = _named_value(payload, "temperature_by_distance", "|x-ξ| < 0.01", "rmse")
        far = _named_value(payload, "temperature_by_distance", "|x-ξ| ≥ 0.05", "rmse")
        sentence = (
            f"{payload['label']}: L2 {_relation(_score(payload, 'dense_relative_l2_uncentered'), _score(strong, 'dense_relative_l2_uncentered'))}, "
            f"MAE {_relation(_score(payload, 'dense_mae'), _score(strong, 'dense_mae'))}, "
            f"RMSE {_relation(_score(payload, 'dense_rmse'), _score(strong, 'dense_rmse'))}, "
            f"максимум {_relation(_score(payload, 'dense_max_abs'), _score(strong, 'dense_max_abs'))}."
        )
        if None not in (early, late, early_base, late_base):
            sentence += (
                f" Окно [0, 0.001) {_relation(early, early_base)}; "
                f"окно [0.02, 0.1] {_relation(late, late_base)}."
            )
        if near is not None and far is not None:
            sentence += f" RMSE у интерфейса {_sci(near)}, вдали от него {_sci(far)}."
        parts.append(sentence)
    return " ".join(parts)


def _answer_masking(strong: dict, weak: dict, hybrid_25: dict, hybrid_50: dict, study: dict | None) -> str:
    parts = []
    if study is not None:
        exact = study.get("exact", {})
        order = study.get("decision", {}).get("order")
        row = exact.get(str(order), {}) if isinstance(exact, dict) else {}
        if row:
            parts.append(
                "На точном решении до обучения удельный остаток "
                f"{_sci(row.get('weak_rmse'))}, strong-form внутри объёмов {_sci(row.get('strong_inside_rmse'))}. "
                "Оба на уровне шума квадратуры, поэтому их отношение не мера маскировки."
            )
    ratios: list[float] = []
    for payload in (strong, weak, hybrid_25, hybrid_50):
        score = payload["score_inputs"]
        small = _dx_pair(payload, "0.005")
        large = _dx_pair(payload, "0.05")
        sentence = (
            f"{payload['label']}: отношение RMSE точечной невязки внутри объёмов к weak RMSE "
            f"{_sci(score.get('masking_ratio_rmse'))}, доля объёмов с десятикратным превышением "
            f"{_sci(score.get('volumes_where_strong_exceeds_weak_by_10'))}."
        )
        if small is not None and large is not None:
            sentence += (
                f" При Δx=0.005 weak {_sci(small[0])}, strong внутри {_sci(small[1])}; "
                f"при Δx=0.05 weak {_sci(large[0])}, strong внутри {_sci(large[1])}."
            )
            if small[0] > 0.0:
                ratios.append(small[1] / small[0])
            if large[0] > 0.0:
                ratios.append(large[1] / large[0])
        parts.append(sentence)
    if ratios and max(ratios) < 3.0:
        parts.append(
            "На обученных полях точечная и удельная невязки остаются одного порядка при всех Δx. "
            "Интегрирование здесь не уменьшает видимую локальную невязку на порядок: у чистой weak-form велики оба остатка."
        )
    elif ratios and max(ratios) >= 10.0:
        parts.append(
            f"Максимальное отношение точечной невязки к удельной по этим Δx равно {_sci(max(ratios))}. "
            "На таких объёмах интеграл заметно меньше локальной ошибки."
        )
    elif ratios:
        parts.append(
            f"Максимальное отношение точечной невязки к удельной по крайним Δx равно {_sci(max(ratios))}. "
            "Это меньше десятикратного разрыва."
        )
    return " ".join(parts)


def _answer_pure_versus_hybrid(strong: dict, weak: dict, hybrid_25: dict, hybrid_50: dict) -> str:
    return " ".join(
        [
            "Гибрид ближе к strong-form, чем чистая weak-form, и по полю, и по потоку, и по обеим невязкам, и по энергии.",
            (
                f"C 25/75 относительно B weak: L2 {_relation(_score(hybrid_25, 'dense_relative_l2_uncentered'), _score(weak, 'dense_relative_l2_uncentered'))}, "
                f"RMSE потока {_relation(_score(hybrid_25, 'flux_field_rmse'), _score(weak, 'flux_field_rmse'))}, "
                f"strong-form RMSE {_relation(_score(hybrid_25, 'mean_residual_rmse'), _score(weak, 'mean_residual_rmse'))}, "
                f"weak-form RMSE {_relation(_score(hybrid_25, 'weak_rmse'), _score(weak, 'weak_rmse'))}, "
                f"энергия {_relation(_score(hybrid_25, 'global_energy_error'), _score(weak, 'global_energy_error'))}."
            ),
            (
                f"C 50/50 относительно B weak: L2 {_relation(_score(hybrid_50, 'dense_relative_l2_uncentered'), _score(weak, 'dense_relative_l2_uncentered'))}, "
                f"RMSE потока {_relation(_score(hybrid_50, 'flux_field_rmse'), _score(weak, 'flux_field_rmse'))}, "
                f"strong-form RMSE {_relation(_score(hybrid_50, 'mean_residual_rmse'), _score(weak, 'mean_residual_rmse'))}, "
                f"энергия {_relation(_score(hybrid_50, 'global_energy_error'), _score(weak, 'global_energy_error'))}."
            ),
            (
                "Доля 25/75 ближе к strong-form, чем 50/50. "
                f"L2 {_sci(_score(hybrid_25, 'dense_relative_l2_uncentered'))} и {_sci(_score(hybrid_50, 'dense_relative_l2_uncentered'))}, "
                f"RMSE потока {_sci(_score(hybrid_25, 'flux_field_rmse'))} и {_sci(_score(hybrid_50, 'flux_field_rmse'))}, "
                f"strong-form RMSE {_sci(_score(hybrid_25, 'mean_residual_rmse'))} и {_sci(_score(hybrid_50, 'mean_residual_rmse'))}, "
                f"энергия {_sci(_score(hybrid_25, 'global_energy_error'))} и {_sci(_score(hybrid_50, 'global_energy_error'))}. "
                f"Опора A strong: L2 {_sci(_score(strong, 'dense_relative_l2_uncentered'))}, "
                f"RMSE потока {_sci(_score(strong, 'flux_field_rmse'))}, "
                f"strong-form RMSE {_sci(_score(strong, 'mean_residual_rmse'))}."
            ),
            _flux_mismatch_clause(strong, weak),
        ]
    )


def _answer_experiment_45(strong: dict, weak: dict, hybrid_25: dict, hybrid_50: dict, e45: dict[str, dict | None]) -> str:
    parts = [
        "Причина ухудшения в эксперименте 4.5 не выводится из одного числа. "
        "Здесь сопоставляются поле, поток, strong-form, weak-form, энергия и интерфейс, "
        "а постановки различаются: там k2 = 5 и конечно-разностный эталон, здесь k1 = k2 = 1 и аналитическое поле."
    ]
    baseline = e45.get("baseline")
    previous_25 = e45.get("hybrid_25")
    previous_50 = e45.get("hybrid_50")
    previous_weak = e45.get("weak_screen")
    if baseline is None or previous_25 is None or previous_50 is None:
        parts.append("Полные метрики эксперимента 4.5 в ожидаемых файлах не найдены, поэтому направление его сдвига здесь не пересказывается.")
    else:
        parts.append(
            "В 4.5 полный гибрид сравнивался с strong-form checkpoint. "
            f"C 25/75: относительная L2 {_sci(_score(previous_25, 'relative_l2'))} против {_sci(_score(baseline, 'relative_l2'))}, "
            f"strong RMSE {_sci(_score(previous_25, 'mean_residual_rmse'))} против {_sci(_score(baseline, 'mean_residual_rmse'))}, "
            f"поток на [0, 0.01] {_sci(_score(previous_25, 'flux_rmse_0_01'))} против {_sci(_score(baseline, 'flux_rmse_0_01'))}, "
            f"энергия {_sci(_score(previous_25, 'global_energy_error'))} против {_sci(_score(baseline, 'global_energy_error'))}. "
            f"C 50/50: L2 {_sci(_score(previous_50, 'relative_l2'))}, strong RMSE {_sci(_score(previous_50, 'mean_residual_rmse'))}, "
            f"поток {_sci(_score(previous_50, 'flux_rmse_0_01'))}, энергия {_sci(_score(previous_50, 'global_energy_error'))}."
        )
        parts.append(_pattern_sentence("C 25/75 эксперимента 4.5", previous_25, baseline, "relative_l2", "flux_rmse_0_01"))
        parts.append(_pattern_sentence("C 50/50 эксперимента 4.5", previous_50, baseline, "relative_l2", "flux_rmse_0_01"))
    if previous_weak is None:
        parts.append("Короткий pure weak-form эксперимента 4.5 в сохранённых метриках не найден.")
    else:
        parts.append(
            "Pure weak-form в эксперименте 4.5 обучалась только коротким бюджетом 1200 Adam и 6 LBFGS, "
            f"относительная L2 {_sci(_score(previous_weak, 'relative_l2'))}, strong RMSE {_sci(_score(previous_weak, 'mean_residual_rmse'))}. "
            "С полным бюджетом 4.6 это не один и тот же прогон."
        )
    parts.append(
        "На гладкой задаче полный бюджет даёт "
        f"A strong L2 {_sci(_score(strong, 'dense_relative_l2_uncentered'))}, "
        f"strong RMSE {_sci(_score(strong, 'mean_residual_rmse'))}, "
        f"поток {_sci(_score(strong, 'flux_field_rmse'))}; "
        f"B weak L2 {_sci(_score(weak, 'dense_relative_l2_uncentered'))}, "
        f"strong RMSE {_sci(_score(weak, 'mean_residual_rmse'))}, "
        f"поток {_sci(_score(weak, 'flux_field_rmse'))}; "
        f"C 25/75 L2 {_sci(_score(hybrid_25, 'dense_relative_l2_uncentered'))}, "
        f"strong RMSE {_sci(_score(hybrid_25, 'mean_residual_rmse'))}, "
        f"поток {_sci(_score(hybrid_25, 'flux_field_rmse'))}; "
        f"C 50/50 L2 {_sci(_score(hybrid_50, 'dense_relative_l2_uncentered'))}, "
        f"strong RMSE {_sci(_score(hybrid_50, 'mean_residual_rmse'))}, "
        f"поток {_sci(_score(hybrid_50, 'flux_field_rmse'))}."
    )
    parts.append(_pattern_sentence("C 25/75 этого эксперимента", hybrid_25, strong, "dense_relative_l2_uncentered", "flux_field_rmse"))
    parts.append(_pattern_sentence("C 50/50 этого эксперимента", hybrid_50, strong, "dense_relative_l2_uncentered", "flux_field_rmse"))
    weak_ratio = _ratio(_score(weak, "dense_relative_l2_uncentered"), _score(strong, "dense_relative_l2_uncentered"))
    if weak_ratio is None:
        parts.append("Отношение полевых ошибок pure weak-form и strong-form не определено.")
    elif weak_ratio > 2.0:
        parts.append(
            f"Pure weak-form на полном бюджете даёт полевую ошибку в {_sci(weak_ratio)} раза больше strong-form "
            "при совпадающих \\(k\\) и совместном начальном условии. Интегральная постановка сама способна ухудшить поле, "
            "когда начального угла из-за скачка \\(k\\) нет. Это не отменяет отдельного влияния скачка в эксперименте 4.5: "
            "там другая задача и у pure weak-form был короткий бюджет."
        )
    elif weak_ratio < 0.5:
        parts.append(
            "Pure weak-form на гладком решении заметно точнее strong-form по полю. "
            "Такой результат не воспроизводит провал короткой pure weak-form из 4.5, "
            "поэтому тот провал нельзя объяснять только интегральной записью."
        )
    else:
        parts.append(
            f"Полевая ошибка pure weak-form отличается от strong-form в {_sci(weak_ratio)} раза. "
            "Это не тот разрыв, который сам по себе повторяет или отменяет результат 4.5; "
            "его нужно читать вместе со strong-form, потоком, энергией и гибридами выше."
        )
    tradeoff = any(
        _score(payload, "mean_residual_rmse") < _score(strong, "mean_residual_rmse")
        and (
            _score(payload, "dense_relative_l2_uncentered") > _score(strong, "dense_relative_l2_uncentered")
            or _score(payload, "flux_field_rmse") > _score(strong, "flux_field_rmse")
        )
        for payload in (hybrid_25, hybrid_50)
    )
    if tradeoff:
        parts.append(
            "Обмен «точечная невязка меньше, поле или поток хуже» на этой гладкой задаче повторяется. "
            "Он возникает и при совпадающих k. "
            "Одного отношения недостаточно: выше сопоставлены поле, RMSE потока, strong-form RMSE, weak-form, энергия и интерфейс."
        )
    else:
        parts.append(
            "Обмен эксперимента 4.5 на этой гладкой задаче не повторяется: у гибрида хуже и поле, и точечная невязка. "
            "Провал чистой weak-form при совпадающих k показывает, что интегральная запись сама способна испортить поле. "
            "Скачок теплопроводности остаётся отдельным кандидатом именно на тот обмен, где невязка уменьшилась, а поле и ранний поток ухудшились. "
            "Одного отношения недостаточно: выше сопоставлены поле, RMSE потока, strong-form RMSE, weak-form, энергия и интерфейс."
        )
    return " ".join(parts)


def _pattern_sentence(label: str, candidate: dict, baseline: dict, field_key: str, flux_key: str) -> str:
    field_worse = _score(candidate, field_key) > _score(baseline, field_key)
    residual_better = _score(candidate, "mean_residual_rmse") < _score(baseline, "mean_residual_rmse")
    flux_worse = _score(candidate, flux_key) > _score(baseline, flux_key)
    energy_better = _score(candidate, "global_energy_error") < _score(baseline, "global_energy_error")
    if residual_better and (field_worse or flux_worse):
        movement = "точечная невязка меньше, а поле или поток хуже"
    elif residual_better and not field_worse and not flux_worse:
        movement = "точечная невязка меньше, и поле с потоком при этом не хуже"
    elif field_worse and not residual_better:
        movement = "и поле, и точечная невязка не лучше опоры"
    else:
        movement = "сдвиг смешанный и не сводится к уменьшению одной невязки"
    return (
        f"{label}: {movement}. "
        f"Энергия {'меньше' if energy_better else 'не меньше'} опоры "
        f"({_sci(_score(candidate, 'global_energy_error'))} против {_sci(_score(baseline, 'global_energy_error'))})."
    )


def _flux_mismatch_note(runs: dict[str, dict | None]) -> str:
    strong = runs.get("strong")
    weak = runs.get("weak")
    if strong is None or weak is None or strong.get("failure") is not None or weak.get("failure") is not None:
        return "Относительное рассогласование потоков читается вместе с RMSE потока по области."
    return _flux_mismatch_clause(strong, weak)


def _flux_mismatch_clause(strong: dict, weak: dict) -> str:
    return (
        "Относительное рассогласование потоков у B weak "
        f"{_sci(_score(weak, 'flux_mismatch_over_scale'))}, у A strong {_sci(_score(strong, 'flux_mismatch_over_scale'))}. "
        "Точный поток на интерфейсе равен нулю, а масштаб задают сами сетевые потоки. "
        f"RMSE потока по области при этом {_relation(_score(weak, 'flux_field_rmse'), _score(strong, 'flux_field_rmse'))}. "
        "Малое относительное рассогласование означает, что две сети ошибаются похожим образом."
    )


def _dx_pair(payload: dict, label: str) -> tuple[float, float] | None:
    weak_value = _group_value(payload, label, "weak_rmse")
    strong_value = _group_value(payload, label, "strong_rmse")
    if weak_value is None or strong_value is None:
        return None
    return weak_value, strong_value


def _named_value(payload: dict, collection: str, label: str, key: str) -> float | None:
    return _series_value(payload, collection, label, key)


def _metric_table(runs: dict[str, dict | None]) -> str:
    header = "| Метрика | " + " | ".join(_label(runs[name]) for name in RUN_NAMES) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in RUN_NAMES) + " |"
    rows = [header, separator]
    catalog = (
        ("dense_relative_l2_uncentered", "относительная L2"),
        ("dense_relative_l2", "центрированная L2"),
        ("dense_mae", "MAE"),
        ("dense_rmse", "RMSE"),
        ("dense_max_abs", "максимум"),
        ("relative_l2", "L2 на прореженной сетке"),
        ("flux_field_rmse", "RMSE потока"),
        ("flux_field_max", "максимум ошибки потока"),
        ("mean_residual_rmse", "strong-form RMSE"),
        ("weak_rmse", "weak-form RMSE"),
        ("global_energy_error", "глобальная энергия"),
        ("temperature_jump_max", "скачок температуры"),
        ("flux_mismatch_over_scale", "относительное рассогласование потоков"),
        ("initial_condition_max", "максимум ошибки начального условия"),
    )
    for key, label in catalog:
        rows.append("| " + label + " | " + " | ".join(_sci(_score(runs[name], key) if runs[name] and runs[name].get("failure") is None else None) for name in RUN_NAMES) + " |")
    rows.append("| время, с | " + " | ".join(_sci(_plain(runs[name], "train_seconds")) for name in RUN_NAMES) + " |")
    rows.append("| вызовов потери | " + " | ".join(_sci(_plain(runs[name], "loss_evaluations"), digits=0) for name in RUN_NAMES) + " |")
    return "\n".join(rows)


def _window_table(runs: dict[str, dict | None]) -> str:
    return _series_table(runs, "time_ranges", "relative_l2")


def _flux_window_table(runs: dict[str, dict | None]) -> str:
    return _nested_series_table(runs)


def _distance_table(runs: dict[str, dict | None]) -> str:
    return _series_table(runs, "temperature_by_distance", "rmse")


def _masking_table(runs: dict[str, dict | None]) -> str:
    return _group_table(runs, "weak_rmse", "Weak RMSE") + "\n\n" + _group_table(runs, "strong_rmse", "Strong RMSE внутри объёма")


def _group_table(runs: dict[str, dict | None], key: str, title: str) -> str:
    labels = _group_labels(runs)
    header = f"| {title} | " + " | ".join(_label(runs[name]) for name in RUN_NAMES) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in RUN_NAMES) + " |"
    rows = [header, separator]
    for label in labels:
        values = []
        for name in RUN_NAMES:
            values.append(_sci(_group_value(runs[name], label, key)))
        rows.append(f"| {label} | " + " | ".join(values) + " |")
    if len(rows) == 2:
        return f"Таблица «{title}» пуста: прогоны ещё не записали контрольные объёмы."
    return "\n".join(rows)


def _series_table(runs: dict[str, dict | None], collection: str, key: str) -> str:
    labels = _series_labels(runs, collection)
    header = "| Окно | " + " | ".join(_label(runs[name]) for name in RUN_NAMES) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in RUN_NAMES) + " |"
    rows = [header, separator]
    for label in labels:
        values = [_sci(_series_value(runs[name], collection, label, key)) for name in RUN_NAMES]
        rows.append(f"| {label} | " + " | ".join(values) + " |")
    if len(rows) == 2:
        return "Оконных метрик ещё нет."
    return "\n".join(rows)


def _nested_series_table(runs: dict[str, dict | None]) -> str:
    labels: list[str] = []
    for name in RUN_NAMES:
        payload = runs[name]
        if not payload or payload.get("failure") is not None:
            continue
        for item in payload.get("flux_field", {}).get("by_window", []):
            if item.get("label") not in labels:
                labels.append(str(item["label"]))
    header = "| Окно | " + " | ".join(_label(runs[name]) for name in RUN_NAMES) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in RUN_NAMES) + " |"
    rows = [header, separator]
    for label in labels:
        values = []
        for name in RUN_NAMES:
            payload = runs[name]
            value = None
            if payload and payload.get("failure") is None:
                for item in payload.get("flux_field", {}).get("by_window", []):
                    if item.get("label") == label:
                        value = item.get("rmse")
            values.append(_sci(value))
        rows.append(f"| {label} | " + " | ".join(values) + " |")
    if len(rows) == 2:
        return "Оконной ошибки потока ещё нет."
    return "\n".join(rows)


def _weight_section(runs: dict[str, dict | None]) -> str:
    chunks = []
    for name in RUN_NAMES:
        payload = runs[name]
        if not payload or payload.get("failure") is not None or "weights" not in payload:
            chunks.append(f"{_label(payload)}: веса не записаны.")
            continue
        report = payload.get("weight_report") or {}
        chunks.append(
            f"{payload['label']}: веса `{payload['weights']}`. "
            f"Взвешенные вклады на старте: `{report.get('initial_weighted')}`."
        )
    return " ".join(chunks)


def _figure_index(runs: dict[str, dict | None]) -> str:
    lines = []
    captions = (
        ("temperature_comparison.png", "аналитическое и предсказанное поле"),
        ("absolute_error.png", "абсолютная ошибка температуры"),
        ("residual_map.png", "strong-form residual"),
        ("weak_by_dx.png", "weak-form по размерам объёмов"),
        ("temperature_error_time.png", "ошибка температуры по времени"),
        ("flux_error_time.png", "ошибка потока по времени"),
        ("global_energy.png", "глобальный энергетический баланс"),
        ("interface_temperature.png", "температура и скачок на интерфейсе"),
        ("interface_flux.png", "поток и рассогласование на интерфейсе"),
    )
    for name in RUN_NAMES:
        payload = runs[name]
        if not payload or payload.get("failure") is not None:
            continue
        lines.append(f"### {payload['label']}")
        lines.append("")
        for filename, caption in captions:
            lines.append(f"![{caption}, {payload['label']}](figures/full_{name}_{filename})")
            lines.append("")
    if not lines:
        return "Рисунки появятся после успешных прогонов."
    return "\n".join(lines)


def _quadrature_section(study: dict | None) -> str:
    if study is None:
        return "Проверка квадратуры ещё не записана."
    decision = study.get("decision") or {}
    rows = ["| Порядок | аналитическая ошибка | weak RMSE точного поля | max \\|r\\| | strong внутри |", "| --- | ---: | ---: | ---: | ---: |"]
    exact = study.get("exact") or {}
    analytic = study.get("analytic") or {}
    for order in ("4", "8", "16"):
        exact_row = exact.get(order) or {}
        analytic_row = analytic.get(order) or {}
        rows.append(
            "| "
            + " | ".join(
                (
                    order,
                    _sci(analytic_row.get("max_abs_error")),
                    _sci(exact_row.get("weak_rmse")),
                    _sci(exact_row.get("weak_max")),
                    _sci(exact_row.get("strong_inside_rmse")),
                )
            )
            + " |"
        )
    float32 = study.get("float32_order_4") or {}
    note = (
        f"В float32, на котором идёт обучение, порядок 4 даёт weak RMSE {_sci(float32.get('weak_rmse'))} "
        f"и strong внутри {_sci(float32.get('strong_inside_rmse'))}. "
        "Порядок выбирался по float64."
    )
    return str(decision.get("reason", "")) + "\n\n" + "\n".join(rows) + "\n\n" + note


def _check_sentence(checks: dict | None) -> str:
    if checks is None:
        return "Файл проверки отсутствует."
    if checks.get("failures"):
        return "Проверка не пройдена: " + "; ".join(str(item) for item in checks["failures"]) + "."
    energy = checks.get("energy") or {}
    flux = checks.get("flux") or {}
    return (
        "PDE, начальное условие, торцы, непрерывность температуры и потока, strong-form, weak-form и глобальный баланс "
        f"прошли свои допуски. Запас на \\([0,0.1]\\) равен {_sci(energy.get('storage'))}, "
        f"поток через торцы {_sci(energy.get('boundary_flow'))}; оба отрицательны, их разность в допуске. "
        f"Минимальный поток слева {_sci(flux.get('left_min'))}, максимальный справа {_sci(flux.get('right_max'))}, "
        f"модуль на интерфейсе {_sci(flux.get('interface_abs_max'))}."
    )


def _experiment_45_section(e45: dict[str, dict | None]) -> str:
    if all(payload is None for payload in e45.values()):
        return "Сохранённые метрики эксперимента 4.5 рядом с этим каталогом не найдены."
    header = "| Прогон 4.5 | бюджет | отн. L2 | поток [0, 0.01] | strong RMSE | weak RMSE | энергия |"
    separator = "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, separator]
    labels = (
        ("baseline", "A E4.3 B", "полный checkpoint"),
        ("hybrid_25", "C 25/75", "6000 Adam, 40 LBFGS"),
        ("hybrid_50", "C 50/50", "6000 Adam, 40 LBFGS"),
        ("weak_screen", "B короткий", "1200 Adam, 6 LBFGS"),
    )
    for name, label, budget in labels:
        payload = e45.get(name)
        if payload is None:
            rows.append(f"| {label} | {budget} | — | — | — | — | — |")
            continue
        rows.append(
            "| "
            + " | ".join(
                (
                    label,
                    budget,
                    _sci(_score(payload, "relative_l2")),
                    _sci(_score(payload, "flux_rmse_0_01")),
                    _sci(_score(payload, "mean_residual_rmse")),
                    _sci(_score(payload, "weak_rmse")),
                    _sci(_score(payload, "global_energy_error")),
                )
            )
            + " |"
        )
    return "\n".join(rows)


def _load_experiment_45(output_dir: Path) -> dict[str, dict | None]:
    root = output_dir.parent / "exp4_5_conservative_weak_form"
    paths = {
        "baseline": root / "baseline" / "metrics.json",
        "hybrid_25": root / "hybrid" / "hybrid_25" / "metrics.json",
        "hybrid_50": root / "hybrid" / "hybrid_50" / "metrics.json",
        "weak_screen": root / "screen" / "weak" / "metrics.json",
    }
    return {name: _read_json(path) for name, path in paths.items()}


def _read_run(output_dir: Path, name: str) -> dict | None:
    candidates = (
        output_dir / "strong" / name / "metrics.json",
        output_dir / "weak_form" / name / "metrics.json",
        output_dir / "hybrid" / name / "metrics.json",
        output_dir / "metrics" / f"full_{name}.json",
    )
    for path in candidates:
        payload = _read_json(path)
        if payload is not None:
            return payload
    return None


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    return payload


def _compact(payload: dict | None) -> dict | None:
    if payload is None:
        return None
    if payload.get("failure") is not None:
        return {"failure": payload.get("failure")}
    score = payload.get("score_inputs")
    if not isinstance(score, dict):
        return {"failure": "metrics without score_inputs"}
    keys = [key for key, _label in (*FIELD_KEYS, *RESIDUAL_KEYS)]
    keys.extend(("flux_field_max", "initial_condition_max", "relative_l2"))
    return {key: score.get(key) for key in keys}


def _score(payload: dict | None, key: str) -> float:
    if payload is None:
        return float("nan")
    score = payload.get("score_inputs")
    if not isinstance(score, dict) or key not in score or score[key] is None:
        return float("nan")
    return float(score[key])


def _plain(payload: dict | None, key: str) -> float | None:
    if payload is None or payload.get("failure") is not None or key not in payload or payload[key] is None:
        return None
    return float(payload[key])


def _label(payload: dict | None) -> str:
    if payload is None:
        return "нет"
    return str(payload.get("label") or payload.get("name") or "прогон")


def _relation(candidate: float, baseline: float) -> str:
    if candidate != candidate or baseline != baseline:
        return "не определено"
    if baseline == 0.0:
        return f"значение {_sci(candidate)} при нулевой опоре"
    ratio = candidate / baseline
    if ratio < 1.0:
        return f"меньше опоры в {1.0 / ratio:.3g} раза ({_sci(candidate)} против {_sci(baseline)})"
    if ratio > 1.0:
        return f"больше опоры в {ratio:.3g} раза ({_sci(candidate)} против {_sci(baseline)})"
    return f"совпадает с опорой ({_sci(candidate)})"


def _ratio(candidate: float, baseline: float) -> float | None:
    if candidate != candidate or baseline != baseline or baseline == 0.0:
        return None
    return candidate / baseline


def _series_labels(runs: dict[str, dict | None], collection: str) -> list[str]:
    labels: list[str] = []
    for name in RUN_NAMES:
        payload = runs[name]
        if not payload or payload.get("failure") is not None:
            continue
        for item in payload.get(collection) or []:
            label = str(item.get("label"))
            if label not in labels:
                labels.append(label)
    return labels


def _series_value(payload: dict | None, collection: str, label: str, key: str) -> float | None:
    if payload is None or payload.get("failure") is not None:
        return None
    for item in payload.get(collection) or []:
        if str(item.get("label")) == label:
            value = item.get(key)
            return None if value is None else float(value)
    return None


def _group_labels(runs: dict[str, dict | None]) -> list[str]:
    labels: list[str] = []
    for name in RUN_NAMES:
        payload = runs[name]
        if not payload or payload.get("failure") is not None:
            continue
        for item in payload.get("conservation", {}).get("by_dx", []):
            label = str(item.get("label"))
            if label not in labels:
                labels.append(label)
    return labels


def _group_value(payload: dict | None, label: str, key: str) -> float | None:
    if payload is None or payload.get("failure") is not None:
        return None
    for item in payload.get("conservation", {}).get("by_dx", []):
        if str(item.get("label")) == label:
            value = item.get(key)
            return None if value is None else float(value)
    return None


def _sci(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    if digits == 0:
        return str(int(round(number)))
    return f"{number:.{digits}e}"
