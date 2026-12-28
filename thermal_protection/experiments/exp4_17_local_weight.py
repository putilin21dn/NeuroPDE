"""E4.17. Один фактор: вес локальной полосы E4.15.

λ_local выбран до обучения так, чтобы на старте E4.10 B
λ * L_local равнялся temperature_weighted протокола A.
Точки, архитектура, λ_T, λ_q=0 и бюджет совпадают с E4.15.
Парный контроль — сохранённые checkpoint E4.15, без переобучения.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.interface_times import load_interface_sample
from thermal_protection.evaluation.extended_robustness import (
    capture_new_adam,
    expected_best_checkpoint,
    find_optimizer_state,
    moments_were_loaded,
)
from thermal_protection.evaluation.residual_localization import scan_models
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair, _load_points
from thermal_protection.experiments.exp4_11_interface_recovery import FULL_ADAM_STEPS, FULL_LBFGS_STEPS, FULL_LOG_EVERY
from thermal_protection.experiments.exp4_12_interface_robustness import GRID_NAMES, _axes, _batch_checksums, _require_cuda
from thermal_protection.experiments.exp4_13_extended_robustness import _e410_checkpoint
from thermal_protection.experiments.exp4_15_local_time import (
    EXTENDED_BAND,
    _collocation_path,
    _e413_dir,
    _pair_fingerprint,
    _regions,
)
from thermal_protection.experiments.exp4_9_residual_localization import _load_batch, _load_reference, _save_batch, _score_pair
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.interface_recovery import CLIP_NORM, _evaluate_terms, train_interface_recovery
from thermal_protection.training.local_physics import state_fingerprint

SEEDS = (0, 5, 7)
PROTOCOL = "temperature"
STRONG_FORM_RATIO_MAX = 1.05
PRIMARY_GRID = "800x4001"
OLD_LAMBDA = 2.0567476913410404e-08


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _self_check_decision()
    arguments = _parse_args()
    if arguments.phase in {"all", "preflight"}:
        if not preflight():
            raise SystemExit(1)
    if arguments.phase in {"all", "train"}:
        train(arguments.force)
    if arguments.phase in {"all", "evaluate"}:
        evaluate(arguments.force)
    if arguments.phase in {"all", "report"}:
        report()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.17")
    parser.add_argument("--phase", default="all", choices=("all", "preflight", "train", "evaluate", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _artifact_dir() -> Path:
    return Path(__file__).resolve().parent / "E4.17"


def _e415_dir() -> Path:
    return Path(__file__).resolve().parent / "E4.15"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _success_rule() -> dict:
    return {
        "primary_metric": "RMSE strong-form слоя 1 в |x-0.5|<0.005, t в [0.001, 0.005)",
        "control": "сохранённый E4.15 того же seed",
        "supported": "ячейка ниже E4.15 на всех трёх сетках у всех трёх seed; strong-form не выше 1.05; relative L2 не выше",
        "rejected": "guardrail нарушен хотя бы у одного seed или ячейка 800x4001 ниже не больше чем у одного seed",
        "partial": "ячейка улучшилась не у всех seed или не на всех сетках, guardrail соблюдён",
        "strong_form_ratio_max": STRONG_FORM_RATIO_MAX,
        "relative_l2": "не выше E4.15 того же seed",
        "mechanism_note": "если local в лучшей точке выше стартового, член всё ещё приносится в жертву; это чтение механизма и не меняет статус ячейки",
        "n_seeds": 3,
        "locked_before_training": True,
    }


def preflight() -> bool:
    artifact = _artifact_dir()
    config_e415 = _read_json(_e415_dir() / "config" / "experiment_config.json")
    openings = []
    for seed in SEEDS:
        opening = _read_json(_e415_dir() / "seeds" / f"seed_{seed}" / "train.json")["opening"]
        openings.append(opening)
    local_values = {float(item["local"]) for item in openings}
    temperature_values = {float(item["temperature_weighted"]) for item in openings}
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add("opening_local_shared", len(local_values) == 1, f"local {sorted(local_values)}")
    add("opening_temperature_shared", len(temperature_values) == 1, f"temperature_weighted {sorted(temperature_values)}")
    saved_local = float(openings[0]["local"])
    saved_temperature = float(openings[0]["temperature_weighted"])
    lambda_local = saved_temperature / saved_local
    add("lambda_positive", math.isfinite(lambda_local) and lambda_local > OLD_LAMBDA, f"λ={lambda_local:.16e}, старый {OLD_LAMBDA:.16e}")
    add(
        "old_lambda_matches_e415",
        float(config_e415["lambda_local"]) == OLD_LAMBDA,
        "λ E4.15 совпал с замороженным значением E4.10",
    )
    add(
        "other_coefficients_frozen",
        float(config_e415["lambda_flux"]) == 0.0 and float(config_e415["adam_steps"]) == FULL_ADAM_STEPS,
        "λ_q=0, Adam 1500",
    )
    _require_cuda()
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    points = _load_points(_e415_dir() / "data" / "local_points_extended.pt", device, EXTENDED_BAND)
    summary = _read_json(_e415_dir() / "data" / "local_sampling_summary.json")
    from thermal_protection.experiments.exp4_11_interface_recovery import _tensor_hash

    add("local_x_checksum", _tensor_hash(points.x_1.detach().cpu()) == summary["e415"]["checksums"]["x_1"], "x полосы совпал с E4.15")
    add("local_t_checksum", _tensor_hash(points.t_1.detach().cpu()) == summary["e415"]["checksums"]["t_1"], "t полосы совпал с E4.15")
    state = torch.load(_e410_checkpoint(), map_location="cpu", weights_only=False)
    add("init_has_no_optimizer", not find_optimizer_state(state), "в E4.10 B нет состояния оптимизатора")
    model_1, model_2 = _fresh_pair(problem, device, state)
    start = _pair_fingerprint(model_1, model_2)
    add("init_fingerprint", start == config_e415["start_fingerprint"], start)
    batch = _load_batch(_collocation_path(0), device)
    sample = load_interface_sample(_e413_dir() / "points" / "interface.pt", device, problem)
    weights = {key: float(value) for key, value in config_e415["weights"].items()}
    model_1.eval()
    model_2.eval()
    with torch.enable_grad():
        live = _evaluate_terms(
            model_1,
            model_2,
            batch,
            points,
            sample,
            problem,
            weights,
            lambda_local,
            float(config_e415["lambda_temperature"]),
            0.0,
            False,
        )
    local_gap = abs(float(live["local"]) - saved_local) / saved_local
    weight_gap = abs(float(live["local_weighted"]) - float(live["temperature_weighted"])) / float(live["temperature_weighted"])
    add("live_local_matches_saved", local_gap < 1e-4, f"относительный зазор local {local_gap:.3e}")
    add("opening_weights_equal", weight_gap < 1e-4, f"относительный зазор λL и temperature_weighted {weight_gap:.3e}")
    failed = [item["name"] for item in checks if not item["passed"]]
    status = "pass" if not failed else "fail"
    config = {
        "experiment": "E4.17",
        "factor": "LAMBDA_LOCAL",
        "lambda_local": lambda_local,
        "lambda_local_e415": OLD_LAMBDA,
        "lambda_ratio_to_e415": lambda_local / OLD_LAMBDA,
        "lambda_temperature": float(config_e415["lambda_temperature"]),
        "lambda_flux": 0.0,
        "weights": weights,
        "adam_steps": FULL_ADAM_STEPS,
        "lbfgs_steps": FULL_LBFGS_STEPS,
        "adam_lr": float(config_e415["adam_lr"]),
        "clip_norm": CLIP_NORM,
        "include_initial": False,
        "seeds": list(SEEDS),
        "protocol": "A",
        "start_fingerprint": start,
        "init_checkpoint": str(_e410_checkpoint()),
        "control": "сохранённые checkpoint E4.15",
        "points": str(_e415_dir() / "data" / "local_points_extended.pt"),
        "selection": "λ = temperature_weighted / local на старте E4.15, общем для seed 0, 5, 7",
        "saved_opening_local": saved_local,
        "saved_opening_temperature_weighted": saved_temperature,
        "live_opening": live,
        "success_rule": _success_rule(),
        "tf32": False,
    }
    _write_json(artifact / "config" / "experiment_config.json", config)
    _write_json(artifact / "preflight" / "preflight.json", {"status": status, "checks": checks, "failed": failed})
    print(f"preflight {status} λ={lambda_local:.6e} отношение {lambda_local / OLD_LAMBDA:.4f}", flush=True)
    if failed:
        print("отказы: " + ", ".join(failed), flush=True)
    return status == "pass"


def train(force: bool) -> None:
    artifact = _artifact_dir()
    if _read_json(artifact / "preflight" / "preflight.json")["status"] != "pass":
        raise RuntimeError("preflight не пройден")
    _require_cuda()
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    config = _read_json(artifact / "config" / "experiment_config.json")
    points = _load_points(_e415_dir() / "data" / "local_points_extended.pt", device, EXTENDED_BAND)
    sample = load_interface_sample(_e413_dir() / "points" / "interface.pt", device, problem)
    weights = {key: float(value) for key, value in config["weights"].items()}
    init_path = _e410_checkpoint()
    for seed in SEEDS:
        directory = artifact / "seeds" / f"seed_{seed}"
        if (directory / "checkpoint.pt").is_file() and (directory / "train.json").is_file() and not force:
            print(f"seed {seed} уже обучен", flush=True)
            continue
        batch = _load_batch(_collocation_path(seed), device)
        expected = _read_json(_e413_dir() / "samples.json")["per_seed"][str(seed)]
        checksums = _batch_checksums(batch)
        if checksums["base_x"] != expected["base_x"] or checksums["base_t"] != expected["base_t"]:
            raise RuntimeError(f"seed {seed}: базовые точки не совпали")
        if checksums["base_x_2"] != expected["base_x_2"] or checksums["base_t_2"] != expected["base_t_2"]:
            raise RuntimeError(f"seed {seed}: второй слой не совпал")
        _train_one(problem, device, batch, points, sample, weights, config, seed, directory, init_path, checksums)
        torch.cuda.empty_cache()


def _train_one(problem, device, batch, points, sample, weights, config, seed, directory: Path, init_path: Path, base_checksums: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    state = torch.load(init_path, map_location="cpu", weights_only=False)
    model_1, model_2 = _fresh_pair(problem, device, state)
    start = _pair_fingerprint(model_1, model_2)
    if start != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с E4.10 B")
    set_seed(seed)
    if _pair_fingerprint(model_1, model_2) != start:
        raise RuntimeError("set_seed изменил стартовые веса")
    print(f"старт E4.17 seed {seed}", flush=True)
    started = time.perf_counter()
    with capture_new_adam() as probe:
        trained = train_interface_recovery(
            model_1,
            model_2,
            batch,
            points,
            sample,
            problem,
            weights,
            float(config["lambda_local"]),
            float(config["lambda_temperature"]),
            0.0,
            adam_epochs=FULL_ADAM_STEPS,
            adam_lr=float(config["adam_lr"]),
            lbfgs_steps=FULL_LBFGS_STEPS,
            log_every=FULL_LOG_EVERY,
            include_initial=False,
        )
    seconds = time.perf_counter() - started
    created = probe["created"]
    if len(created) != 1 or moments_were_loaded(created[0], probe["load_state_dict_calls"]):
        raise RuntimeError(f"seed {seed}: Adam не новый")
    if trained.lbfgs_error:
        raise RuntimeError(f"seed {seed}: LBFGS остановился: {trained.lbfgs_error}")
    if len(trained.history.total) != FULL_ADAM_STEPS + FULL_LBFGS_STEPS:
        raise RuntimeError(f"seed {seed}: длина истории {len(trained.history.total)}")
    best = expected_best_checkpoint(trained.history.total, float(trained.opening["total"]), FULL_ADAM_STEPS)
    if int(best["best_index"]) != int(trained.best_index):
        raise RuntimeError(f"seed {seed}: best checkpoint не совпал с минимумом истории")
    if not trained.finite:
        raise RuntimeError(f"seed {seed}: история не конечна")
    weight_gap = abs(float(trained.opening["local_weighted"]) - float(trained.opening["temperature_weighted"]))
    weight_gap /= float(trained.opening["temperature_weighted"])
    if weight_gap > 1e-4:
        raise RuntimeError(f"seed {seed}: на старте λL не равен temperature_weighted, зазор {weight_gap:.3e}")
    final = state_fingerprint(trained.best_state[0]) + ":" + state_fingerprint(trained.best_state[1])
    payload = {
        "variant": PROTOCOL,
        "seed": seed,
        "source": "новый прогон E4.17",
        "start_fingerprint": start,
        "final_fingerprint": final,
        "init_source": str(init_path),
        "train_seconds": seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "best_total": trained.best_total,
        "opening": trained.opening,
        "finite": True,
        "coefficients": {
            "lambda_temperature": float(config["lambda_temperature"]),
            "lambda_flux": 0.0,
            "lambda_local": float(config["lambda_local"]),
        },
        "optimizer_probe": {
            "class_name": created[0]["class_name"],
            "learning_rate": float(created[0]["learning_rate"]),
            "moments_loaded": False,
        },
        "best_check": best,
        "history_length": len(trained.history.total),
        "checksums": base_checksums,
    }
    _write_json(directory / "train.json", payload)
    np.savez_compressed(directory / "history.npz", **trained.history.as_arrays())
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "final_model_layer_1": trained.final_state[0],
            "final_model_layer_2": trained.final_state[1],
            "seed": seed,
            "start_fingerprint": start,
            "final_fingerprint": final,
            "experiment": "E4.17",
        },
        directory / "checkpoint.pt",
    )
    torch.save(
        {"model_layer_1": trained.final_state[0], "model_layer_2": trained.final_state[1], "seed": seed, "which": "last"},
        directory / "last_checkpoint.pt",
    )
    _save_batch(_load_batch(_collocation_path(seed), torch.device("cpu")), directory / "base_points.pt")
    shutil.copy2(_e415_dir() / "data" / "local_points_extended.pt", directory / "local_points.pt")
    print(
        f"E4.17 seed {seed}: лучший {trained.best_stage} {trained.best_index}, {seconds:.1f} с, "
        f"local {trained.opening['local']:.6g} → история пишется отдельно",
        flush=True,
    )


def evaluate(force: bool) -> None:
    artifact = _artifact_dir()
    if _read_json(artifact / "preflight" / "preflight.json")["status"] != "pass":
        raise RuntimeError("preflight не пройден")
    _require_cuda()
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    reference = _load_reference(problem)
    axes = _axes(problem)
    for seed in SEEDS:
        destination = artifact / "evaluation" / "raw" / f"E4.17_seed_{seed}.json"
        if destination.is_file() and not force:
            print(f"оценка seed {seed} уже есть", flush=True)
            continue
        checkpoint = artifact / "seeds" / f"seed_{seed}" / "checkpoint.pt"
        meta = _read_json(artifact / "seeds" / f"seed_{seed}" / "train.json")
        model_1, model_2 = _fresh_pair(problem, device, torch.load(checkpoint, map_location="cpu", weights_only=False))
        model_1.eval()
        model_2.eval()
        fingerprint = _pair_fingerprint(model_1, model_2)
        if fingerprint != meta["final_fingerprint"]:
            raise RuntimeError(f"seed {seed}: fingerprint не совпал")
        headline = _score_pair(model_1, model_2, problem, reference, device)
        grids = {}
        for grid in GRID_NAMES:
            x_axis, t_axis = axes[grid]
            summary = scan_models(model_1, model_2, problem, x_axis, t_axis, device)
            regions = _regions(summary)
            grids[grid] = {
                "strong_form_rmse": float(summary["strong_form_rmse"]),
                "layer_1_rmse": float(summary["layer_1"]["rmse"]),
                "layer_2_rmse": float(summary["layer_2"]["rmse"]),
                "target_layer_1": float(regions["layer_1"]["target"]["rmse"]),
                "target_layer_2": float(regions["layer_2"]["target"]["rmse"]),
            }
            print(f"  seed {seed} {grid}: strong-form {summary['strong_form_rmse']:.6e} target {grids[grid]['target_layer_1']:.6g}", flush=True)
        history = np.load(artifact / "seeds" / f"seed_{seed}" / "history.npz")
        index = int(meta["best_index"])
        payload = {
            "seed": seed,
            "fingerprint": fingerprint,
            "field_headline": {key: float(value) for key, value in headline.items()},
            "grids": grids,
            "opening_local": float(meta["opening"]["local"]),
            "best_local": float(history["local"][index]),
            "opening_local_weighted": float(meta["opening"]["local_weighted"]),
            "best_local_weighted": float(history["local_weighted"][index]),
            "opening_total": float(meta["opening"]["total"]),
            "best_total": float(meta["best_total"]),
        }
        _write_json(destination, payload)
        del model_1, model_2
        torch.cuda.empty_cache()


def report() -> None:
    artifact = _artifact_dir()
    config = _read_json(artifact / "config" / "experiment_config.json")
    rows = []
    for seed in SEEDS:
        new = _read_json(artifact / "evaluation" / "raw" / f"E4.17_seed_{seed}.json")
        old = _read_json(_e415_dir() / "evaluation" / "raw" / f"E4.15_seed_{seed}.json")
        target = {}
        all_grids = True
        strong_ratios = []
        for grid in GRID_NAMES:
            old_target = float(old["grids"][grid]["regions"]["layer_1"]["target"]["rmse"])
            new_target = float(new["grids"][grid]["target_layer_1"])
            improved = new_target < old_target
            all_grids = all_grids and improved
            target[grid] = {"e415": old_target, "e417": new_target, "improved": improved}
            strong_ratios.append(float(new["grids"][grid]["strong_form_rmse"]) / float(old["grids"][grid]["strong_form_rmse"]))
        rel_old = float(old["field_headline"]["relative_l2"])
        rel_new = float(new["field_headline"]["relative_l2"])
        rows.append(
            {
                "seed": seed,
                "target": target,
                "target_improved_primary": bool(target[PRIMARY_GRID]["improved"]),
                "target_improved_all_grids": bool(all_grids),
                "strong_ratios": strong_ratios,
                "relative_l2_e415": rel_old,
                "relative_l2_e417": rel_new,
                "relative_l2_ratio": rel_new / rel_old,
                "guardrail_fail": bool(any(ratio > STRONG_FORM_RATIO_MAX for ratio in strong_ratios) or rel_new > rel_old),
                "opening_local": float(new["opening_local"]),
                "best_local": float(new["best_local"]),
                "local_rose": bool(float(new["best_local"]) > float(new["opening_local"])),
                "best_local_share": float(new["best_local_weighted"]) / float(new["best_total"]),
            }
        )
    status = classify(rows)
    mechanism = "local_term_rose" if any(row["local_rose"] for row in rows) else "local_term_reduced"
    summary = {"status": status, "mechanism": mechanism, "seeds": rows, "rule": _success_rule(), "lambda_local": config["lambda_local"]}
    _write_json(artifact / "statistics" / "summary.json", summary)
    (artifact / "README.md").write_text(_markdown(config, summary), encoding="utf-8")
    print(f"статус {status}, механизм {mechanism}", flush=True)
    print(artifact / "README.md", flush=True)


def classify(rows: list[dict]) -> str:
    if len(rows) != 3:
        return "inconclusive"
    n_primary = sum(bool(row["target_improved_primary"]) for row in rows)
    n_all = sum(bool(row["target_improved_all_grids"]) for row in rows)
    guard_fail = any(bool(row["guardrail_fail"]) for row in rows)
    if guard_fail or n_primary <= 1:
        return "hypothesis_rejected"
    if n_all == 3:
        return "hypothesis_supported"
    return "partial_improvement"


def _self_check_decision() -> None:
    def row(primary: bool, all_grids: bool = True, strong: float = 1.0, rel: float = 1.0, rose: bool = False):
        return {
            "target_improved_primary": primary,
            "target_improved_all_grids": all_grids and primary,
            "strong_ratios": [strong, strong, strong],
            "relative_l2_ratio": rel,
            "guardrail_fail": strong > STRONG_FORM_RATIO_MAX or rel > 1.0,
            "local_rose": rose,
        }

    assert classify([row(True), row(True), row(True)]) == "hypothesis_supported"
    assert classify([row(True), row(True), row(False)]) == "partial_improvement"
    assert classify([row(True, all_grids=False), row(True), row(True)]) == "partial_improvement"
    assert classify([row(True), row(False), row(False)]) == "hypothesis_rejected"
    assert classify([row(True, strong=1.06), row(True), row(True)]) == "hypothesis_rejected"
    assert classify([row(True, rel=1.01), row(True), row(True)]) == "hypothesis_rejected"
    assert classify([row(True, rose=True), row(True, rose=True), row(True, rose=True)]) == "hypothesis_supported"
    assert classify([row(True), row(True)]) == "inconclusive"


def _markdown(config: dict, summary: dict) -> str:
    lines = [
        "# E4.17. Вес локальной полосы",
        "",
        f"Статус гипотезы: `{summary['status']}`.",
        f"Механизм локального члена: `{summary['mechanism']}`. Он записан отдельно и статус ячейки не меняет.",
        "",
        "Один фактор: `λ_local`. Полоса, точки, протокол A, архитектура и бюджет совпадают с E4.15. "
        f"Новый вес `{config['lambda_local']:.6e}` выбран как `temperature_weighted / local` на общем старте E4.15. "
        f"Это в `{config['lambda_ratio_to_e415']:.4f}` раза больше прежнего `{config['lambda_local_e415']:.6e}`.",
        "",
        "Правило до обучения: ячейка слоя 1 ниже E4.15 на всех трёх сетках у всех трёх seed, strong-form не выше 1.05 от E4.15, headline relative L2 не выше. "
        "Рост local MSE в лучшей точке читается как конфликт членов.",
        "",
        "## Целевая RMSE слоя 1",
        "",
        "| seed | сетка | E4.15 | E4.17 | ниже |",
        "|---:|---|---:|---:|---|",
    ]
    for row in summary["seeds"]:
        for grid, cell in row["target"].items():
            lines.append(f"| {row['seed']} | {grid} | {cell['e415']:.6g} | {cell['e417']:.6g} | {'да' if cell['improved'] else 'нет'} |")
    lines.extend(
        [
            "",
            "## Guardrails и локальный член",
            "",
            "| seed | max strong-form ratio | rel L2 ratio | guardrail | local старт | local в лучшей точке | доля λL |",
            "|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in summary["seeds"]:
        lines.append(
            f"| {row['seed']} | {max(row['strong_ratios']):.6g} | {row['relative_l2_ratio']:.6g} | "
            f"{'нарушен' if row['guardrail_fail'] else 'соблюдён'} | {row['opening_local']:.6g} | {row['best_local']:.6g} | {row['best_local_share']:.6g} |"
        )
    lines.extend(["", "## Ответ", "", _answer(summary), ""])
    return "\n".join(lines)


def _answer(summary: dict) -> str:
    status = summary["status"]
    if status == "hypothesis_supported":
        text = "Подъём λ_local до равенства со стартовым температурным членом снизил целевую ячейку у всех трёх seed на всех трёх сетках и не нарушил guardrail."
    elif status == "partial_improvement":
        text = "Ячейка снизилась не у всех seed или не на всех сетках. Guardrail соблюдён. Одним весом проблема не закрыта."
    elif status == "hypothesis_rejected":
        text = "Заранее записанное правило отвергает гипотезу: ячейка не улучшилась устойчиво или guardrail нарушен."
    else:
        text = "Сравнение неполное."
    if summary["mechanism"] == "local_term_rose":
        text += " Хотя бы у одного seed local MSE в лучшей точке выше стартового: член по-прежнему приносится в жертву полной потере."
    else:
        text += " У всех трёх seed local MSE в лучшей точке не выше стартового."
    return text


if __name__ == "__main__":
    main()
