"""E4.19. Парное сравнение двух уже замороженных λ_local на новых seed.

Seed 0, 5 и 7 задали режимы в E4.18 и сюда не входят. Веса не подбираются.
На каждом seed обучаются оба веса от одного checkpoint E4.10 B.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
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
from thermal_protection.evaluation.residual_localization import (
    _residual_block,
    distance_bin_index,
    mean_layer_rmse,
    time_bin_index,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair, _load_points
from thermal_protection.experiments.exp4_11_interface_recovery import FULL_ADAM_STEPS, FULL_LBFGS_STEPS, FULL_LOG_EVERY
from thermal_protection.experiments.exp4_12_interface_robustness import _batch_checksums, _require_cuda
from thermal_protection.experiments.exp4_13_extended_robustness import _e410_checkpoint
from thermal_protection.experiments.exp4_15_local_time import (
    EXTENDED_BAND,
    _collocation_path,
    _e413_dir,
    _pair_fingerprint,
)
from thermal_protection.experiments.exp4_9_residual_localization import _load_batch, _load_reference, _save_batch, _score_pair
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.interface_recovery import CLIP_NORM, train_interface_recovery
from thermal_protection.training.local_physics import state_fingerprint

SEEDS = (1, 2, 3, 4, 6)
HELD_OUT = (0, 5, 7)
OLD_LAMBDA = 2.0567476913410404e-08
NEW_LAMBDA = 1.440700661333798e-07
OPENING_LOCAL = 71.59309387207031
OPENING_TEMPERATURE = 1.0314421768842438e-05
LEVELS = ("old", "new")
TARGET_COUNT = 640
EARLY_COUNT = 144


def _artifact() -> Path:
    return Path(__file__).resolve().parent / "E4.19"


def _e415() -> Path:
    return Path(__file__).resolve().parent / "E4.15"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _lambda_of(level: str) -> float:
    if level == "old":
        return OLD_LAMBDA
    if level == "new":
        return NEW_LAMBDA
    raise ValueError(level)


def _run_dir(seed: int, level: str) -> Path:
    return _artifact() / "seeds" / f"seed_{seed}" / level


def _rule() -> dict:
    return {
        "question": "как часто на новых seed встречается режим seed 7",
        "seeds": list(SEEDS),
        "excluded_seeds": list(HELD_OUT),
        "excluded_reason": "0, 5 и 7 задали определение режимов в E4.18; в знаменатель новой частоты они не входят",
        "lambdas": {"old": OLD_LAMBDA, "new": NEW_LAMBDA},
        "lambda_not_refit": True,
        "saturated_then_worse": "при старом весе local MSE в лучшей точке ниже стартового и целевая RMSE при новом весе выше",
        "sacrificed_then_better": "при старом весе local MSE в лучшей точке выше стартового и целевая RMSE при новом весе ниже",
        "other": "любая другая комбинация двух предикатов",
        "readouts": ["local_mse_versus_opening", "target_X1_W3", "early_X1_W2", "physics_2"],
        "primary_count": "число saturated_then_worse среди пяти новых seed",
        "locked_before_training": True,
    }


def preflight() -> bool:
    config_15 = _read_json(_e415() / "config" / "experiment_config.json")
    config_17 = _read_json(Path(__file__).resolve().parent / "E4.17" / "config" / "experiment_config.json")
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    add("seeds_are_held_out_remainder", set(SEEDS).isdisjoint(HELD_OUT) and set(SEEDS) | set(HELD_OUT) == {0, 1, 2, 3, 4, 5, 6, 7}, str(SEEDS))
    add("old_lambda_is_e415", float(config_15["lambda_local"]) == OLD_LAMBDA, f"{OLD_LAMBDA:.16e}")
    add("new_lambda_is_e417", float(config_17["lambda_local"]) == NEW_LAMBDA, f"{NEW_LAMBDA:.16e}")
    add("lambda_not_recomputed", abs((NEW_LAMBDA / OLD_LAMBDA) - 7.00475156675359) < 1e-9, f"отношение {NEW_LAMBDA / OLD_LAMBDA:.6f}")
    add("shared_budget", float(config_15["adam_steps"]) == FULL_ADAM_STEPS and float(config_15["lambda_flux"]) == 0.0, "Adam 1500, λ_q=0")
    _require_cuda()
    problem = TwoLayerTransient()
    init_state = torch.load(_e410_checkpoint(), map_location="cpu", weights_only=False)
    add("init_has_no_optimizer", not find_optimizer_state(init_state), "E4.10 B")
    fingerprint = _pair_fingerprint(*_fresh_pair(problem, torch.device("cpu"), init_state))
    add("init_fingerprint", fingerprint == config_15["start_fingerprint"], fingerprint)
    samples = _read_json(_e413_dir() / "samples.json")
    for seed in SEEDS:
        path = _collocation_path(seed)
        batch = _load_batch(path, torch.device("cpu"))
        checksums = _batch_checksums(batch)
        expected = samples["per_seed"][str(seed)]
        same = all(checksums[key] == expected[key] for key in ("base_x", "base_t", "base_x_2", "base_t_2"))
        add(f"seed_{seed}_base_points", path.is_file() and same, str(path))
    local = _e415() / "data" / "local_points_extended.pt"
    loaded = _load_points(local, torch.device("cpu"), EXTENDED_BAND)
    add("local_band_file", local.is_file() and loaded.band == EXTENDED_BAND, f"{loaded.band}, n={loaded.x_1.numel()}")
    add("interface_sample", (_e413_dir() / "points" / "interface.pt").is_file(), "interface.pt")
    x800 = uniform_cell_centers(800, problem.x_left, problem.x_right)
    t800 = uniform_times(4001, problem.t_min, problem.t_final)
    reference = _load_reference(problem)
    add("fd_matches_800", bool(np.allclose(reference.x, x800) and np.allclose(reference.t, t800)), f"{reference.temperature.shape}")
    failed = [item["name"] for item in checks if not item["passed"]]
    config = {
        "experiment": "E4.19",
        "factor": "none_new",
        "seeds": list(SEEDS),
        "levels": {"old": OLD_LAMBDA, "new": NEW_LAMBDA},
        "lambda_temperature": float(config_15["lambda_temperature"]),
        "lambda_flux": 0.0,
        "weights": {key: float(value) for key, value in config_15["weights"].items()},
        "adam_steps": FULL_ADAM_STEPS,
        "lbfgs_steps": FULL_LBFGS_STEPS,
        "adam_lr": float(config_15["adam_lr"]),
        "clip_norm": CLIP_NORM,
        "include_initial": False,
        "protocol": "A",
        "start_fingerprint": fingerprint,
        "init_checkpoint": str(_e410_checkpoint()),
        "points": str(local),
        "rule": _rule(),
        "tf32": False,
    }
    _write_json(_artifact() / "config" / "experiment_config.json", config)
    _write_json(_artifact() / "preflight" / "preflight.json", {"status": "pass" if not failed else "fail", "failed": failed, "checks": checks})
    print(f"preflight {'pass' if not failed else 'fail'}", flush=True)
    return not failed


def _require_preflight() -> dict:
    payload = _read_json(_artifact() / "preflight" / "preflight.json")
    if payload["status"] != "pass":
        raise RuntimeError("preflight не пройден")
    return _read_json(_artifact() / "config" / "experiment_config.json")


def train(force: bool) -> None:
    config = _require_preflight()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _require_cuda()
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    points = _load_points(Path(config["points"]), device, EXTENDED_BAND)
    sample = load_interface_sample(_e413_dir() / "points" / "interface.pt", device, problem)
    weights = {key: float(value) for key, value in config["weights"].items()}
    init_path = Path(config["init_checkpoint"])
    for seed in SEEDS:
        batch = _load_batch(_collocation_path(seed), device)
        checksums = _batch_checksums(_load_batch(_collocation_path(seed), torch.device("cpu")))
        for level in LEVELS:
            directory = _run_dir(seed, level)
            if (directory / "checkpoint.pt").is_file() and (directory / "train.json").is_file() and not force:
                print(f"seed {seed} {level} уже обучен", flush=True)
                continue
            _train_one(problem, device, batch, points, sample, weights, config, seed, level, directory, init_path, checksums)
            torch.cuda.empty_cache()


def _train_one(problem, device, batch, points, sample, weights, config, seed: int, level: str, directory: Path, init_path: Path, checksums: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lambda_local = _lambda_of(level)
    state = torch.load(init_path, map_location="cpu", weights_only=False)
    model_1, model_2 = _fresh_pair(problem, device, state)
    start = _pair_fingerprint(model_1, model_2)
    if start != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с E4.10 B")
    set_seed(seed)
    if _pair_fingerprint(model_1, model_2) != start:
        raise RuntimeError("set_seed изменил стартовые веса")
    print(f"старт E4.19 seed {seed} {level} λ={lambda_local:.6e}", flush=True)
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
            lambda_local,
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
        raise RuntimeError(f"seed {seed} {level}: Adam не новый")
    if trained.lbfgs_error:
        raise RuntimeError(f"seed {seed} {level}: LBFGS остановился: {trained.lbfgs_error}")
    if len(trained.history.total) != FULL_ADAM_STEPS + FULL_LBFGS_STEPS:
        raise RuntimeError(f"seed {seed} {level}: длина истории {len(trained.history.total)}")
    best = expected_best_checkpoint(trained.history.total, float(trained.opening["total"]), FULL_ADAM_STEPS)
    if int(best["best_index"]) != int(trained.best_index):
        raise RuntimeError(f"seed {seed} {level}: best checkpoint не совпал с минимумом истории")
    if not trained.finite:
        raise RuntimeError(f"seed {seed} {level}: история не конечна")
    local_gap = abs(float(trained.opening["local"]) - OPENING_LOCAL) / OPENING_LOCAL
    if local_gap > 1e-4:
        raise RuntimeError(f"seed {seed} {level}: стартовый local не совпал с E4.15, зазор {local_gap:.3e}")
    temperature_gap = abs(float(trained.opening["temperature_weighted"]) - OPENING_TEMPERATURE) / OPENING_TEMPERATURE
    if temperature_gap > 1e-4:
        raise RuntimeError(f"seed {seed} {level}: стартовый temperature_weighted не совпал, зазор {temperature_gap:.3e}")
    if level == "new":
        balance = abs(float(trained.opening["local_weighted"]) - float(trained.opening["temperature_weighted"]))
        balance /= float(trained.opening["temperature_weighted"])
        if balance > 1e-4:
            raise RuntimeError(f"seed {seed}: на старте нового веса λL не равен temperature_weighted")
    final = state_fingerprint(trained.best_state[0]) + ":" + state_fingerprint(trained.best_state[1])
    payload = {
        "variant": "temperature",
        "seed": seed,
        "level": level,
        "source": "новый прогон E4.19",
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
            "lambda_local": lambda_local,
        },
        "optimizer_probe": {
            "class_name": created[0]["class_name"],
            "learning_rate": float(created[0]["learning_rate"]),
            "moments_loaded": False,
        },
        "best_check": best,
        "history_length": len(trained.history.total),
        "checksums": checksums,
    }
    _write_json(directory / "train.json", payload)
    np.savez_compressed(directory / "history.npz", **trained.history.as_arrays())
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "seed": seed,
            "level": level,
            "start_fingerprint": start,
            "final_fingerprint": final,
            "experiment": "E4.19",
        },
        directory / "checkpoint.pt",
    )
    _save_batch(_load_batch(_collocation_path(seed), torch.device("cpu")), directory / "base_points.pt")
    shutil.copy2(_e415() / "data" / "local_points_extended.pt", directory / "local_points.pt")
    index = int(trained.best_index)
    local_best = float(trained.opening["local"]) if index < 0 else float(trained.history.local[index])
    print(
        f"E4.19 seed {seed} {level}: {trained.best_stage} {index}, {seconds:.1f} с, "
        f"local {trained.opening['local']:.6g} → {local_best:.6g}",
        flush=True,
    )


def _rmse(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float64).ravel()
    return float(math.sqrt(np.mean(np.square(flat))))


def _band_rmse(residual: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float, time_bin: int) -> tuple[float, int]:
    mask_t = time_bin_index(t) == time_bin
    mask_x = distance_bin_index(np.abs(x - interface)) == 0
    block = residual[np.ix_(mask_t, mask_x)]
    return _rmse(block), int(block.size)


def evaluate(force: bool) -> None:
    config = _require_preflight()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _require_cuda()
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    reference = _load_reference(problem)
    x800 = uniform_cell_centers(800, problem.x_left, problem.x_right)
    t800 = uniform_times(4001, problem.t_min, problem.t_final)
    materials = (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )
    x1 = x800[x800 < problem.interface]
    x2 = x800[x800 > problem.interface]
    for seed in SEEDS:
        for level in LEVELS:
            destination = _artifact() / "evaluation" / f"seed_{seed}_{level}.json"
            if destination.is_file() and not force:
                print(f"оценка seed {seed} {level} уже есть", flush=True)
                continue
            directory = _run_dir(seed, level)
            train_meta = _read_json(directory / "train.json")
            model_1, model_2 = _fresh_pair(problem, device, torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False))
            model_1.eval()
            model_2.eval()
            fingerprint = _pair_fingerprint(model_1, model_2)
            if fingerprint != train_meta["final_fingerprint"]:
                raise RuntimeError(f"seed {seed} {level}: загружен не best checkpoint")
            before = _pair_fingerprint(model_1, model_2)
            residual_1 = _residual_block(model_1, materials[0], x1, t800, device, 65536)
            residual_2 = _residual_block(model_2, materials[1], x2, t800, device, 65536)
            target, target_count = _band_rmse(residual_1, x1, t800, problem.interface, 2)
            early, early_count = _band_rmse(residual_1, x1, t800, problem.interface, 1)
            if target_count != TARGET_COUNT or early_count != EARLY_COUNT:
                raise RuntimeError(f"размер ячеек {target_count}, {early_count}")
            strong = mean_layer_rmse(_rmse(residual_1), _rmse(residual_2))
            headline = _score_pair(model_1, model_2, problem, reference, device)
            if _pair_fingerprint(model_1, model_2) != before:
                raise RuntimeError(f"seed {seed} {level}: оценка изменила веса")
            history = np.load(directory / "history.npz")
            index = int(train_meta["best_index"])
            opening = train_meta["opening"]

            def best_of(name: str) -> float:
                if index < 0:
                    return float(opening[name])
                return float(history[name][index])

            payload = {
                "seed": seed,
                "level": level,
                "lambda_local": _lambda_of(level),
                "fingerprint": fingerprint,
                "opening_local": float(opening["local"]),
                "best_local": best_of("local"),
                "best_physics_1": best_of("physics_1"),
                "best_physics_2": best_of("physics_2"),
                "best_temperature": best_of("temperature"),
                "best_total": best_of("total"),
                "best_local_weighted": best_of("local_weighted"),
                "best_index": index,
                "best_stage": train_meta["best_stage"],
                "target_rmse": target,
                "early_rmse": early,
                "target_count": target_count,
                "early_count": early_count,
                "layer_1_rmse": _rmse(residual_1),
                "layer_2_rmse": _rmse(residual_2),
                "strong_form_rmse": strong,
                "relative_l2": float(headline["relative_l2"]),
            }
            _write_json(destination, payload)
            print(
                f"seed {seed} {level}: target {target:.6g}, early {early:.6g}, local {payload['best_local']:.6g}, physics_2 {payload['best_physics_2']:.6g}",
                flush=True,
            )
            del model_1, model_2, residual_1, residual_2
            torch.cuda.empty_cache()


def _classify(old: dict, new: dict) -> dict:
    opening = float(old["opening_local"])
    local_below = float(old["best_local"]) < opening
    target_rose = float(new["target_rmse"]) > float(old["target_rmse"])
    local_above = float(old["best_local"]) > opening
    target_fell = float(new["target_rmse"]) < float(old["target_rmse"])
    if local_below and target_rose:
        label = "saturated_then_worse"
    elif local_above and target_fell:
        label = "sacrificed_then_better"
    else:
        label = "other"
    return {
        "seed": int(old["seed"]),
        "class": label,
        "local_below_opening_at_old": local_below,
        "target_rose": target_rose,
        "opening_local": opening,
        "local_old": float(old["best_local"]),
        "local_new": float(new["best_local"]),
        "local_old_minus_opening": float(old["best_local"]) - opening,
        "local_new_minus_opening": float(new["best_local"]) - opening,
        "target_old": float(old["target_rmse"]),
        "target_new": float(new["target_rmse"]),
        "target_ratio": float(new["target_rmse"]) / float(old["target_rmse"]),
        "early_old": float(old["early_rmse"]),
        "early_new": float(new["early_rmse"]),
        "early_ratio": float(new["early_rmse"]) / float(old["early_rmse"]),
        "physics_2_old": float(old["best_physics_2"]),
        "physics_2_new": float(new["best_physics_2"]),
        "physics_2_ratio": float(new["best_physics_2"]) / float(old["best_physics_2"]),
        "strong_old": float(old["strong_form_rmse"]),
        "strong_new": float(new["strong_form_rmse"]),
        "strong_ratio": float(new["strong_form_rmse"]) / float(old["strong_form_rmse"]),
        "relative_l2_old": float(old["relative_l2"]),
        "relative_l2_new": float(new["relative_l2"]),
        "relative_l2_ratio": float(new["relative_l2"]) / float(old["relative_l2"]),
        "layer_1_old": float(old["layer_1_rmse"]),
        "layer_1_new": float(new["layer_1_rmse"]),
        "layer_2_old": float(old["layer_2_rmse"]),
        "layer_2_new": float(new["layer_2_rmse"]),
    }


def report() -> None:
    _require_preflight()
    rows = []
    for seed in SEEDS:
        old = _read_json(_artifact() / "evaluation" / f"seed_{seed}_old.json")
        new = _read_json(_artifact() / "evaluation" / f"seed_{seed}_new.json")
        rows.append(_classify(old, new))
    counts = {label: sum(row["class"] == label for row in rows) for label in ("saturated_then_worse", "sacrificed_then_better", "other")}
    _write_json(_artifact() / "statistics" / "classification.json", {"rule": _rule(), "counts": counts, "seeds": rows})
    path = _artifact() / "evaluation" / "paired.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.16g}" if isinstance(value, float) else value for key, value in row.items()})
    _plot(rows)
    print(
        f"режим seed 7: {counts['saturated_then_worse']} из {len(SEEDS)}; "
        f"режим seed 0/5: {counts['sacrificed_then_better']}; другое: {counts['other']}",
        flush=True,
    )
    for row in rows:
        print(
            f"  seed {row['seed']}: {row['class']}, local {row['local_old']:.4g} → {row['local_new']:.4g}, "
            f"ячейка {row['target_old']:.4g} → {row['target_new']:.4g} ({row['target_ratio']:.3f})",
            flush=True,
        )


def _plot(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    directory = _artifact() / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    seeds = [str(row["seed"]) for row in rows]
    index = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), constrained_layout=True)
    axes[0].bar(index - 0.18, [row["target_old"] for row in rows], width=0.36, label="старый λ")
    axes[0].bar(index + 0.18, [row["target_new"] for row in rows], width=0.36, label="новый λ")
    axes[0].set_xticks(index, seeds)
    axes[0].set_ylabel("RMSE ячейки X1×W3")
    axes[0].legend(fontsize=8)
    axes[1].bar(index - 0.18, [row["local_old"] for row in rows], width=0.36, label="старый λ")
    axes[1].bar(index + 0.18, [row["local_new"] for row in rows], width=0.36, label="новый λ")
    axes[1].axhline(OPENING_LOCAL, color="0.4", linewidth=0.8, linestyle="--", label="старт")
    axes[1].set_xticks(index, seeds)
    axes[1].set_ylabel("local MSE в лучшей точке")
    axes[1].legend(fontsize=8)
    figure.suptitle("E4.19. Новые seed. Пунктир — общий стартовый local MSE.")
    figure.savefig(directory / "paired_target_and_local.png", dpi=140)
    plt.close(figure)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parser = argparse.ArgumentParser(description="E4.19, пара замороженных весов на новых seed")
    parser.add_argument("--phase", default="all", choices=("all", "preflight", "train", "evaluate", "report"))
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase in {"all", "preflight"}:
        if not preflight():
            raise SystemExit(1)
    if arguments.phase in {"all", "train"}:
        train(arguments.force)
    if arguments.phase in {"all", "evaluate"}:
        evaluate(arguments.force)
    if arguments.phase in {"all", "report"}:
        report()


if __name__ == "__main__":
    main()
