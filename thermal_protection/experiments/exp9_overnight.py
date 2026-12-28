"""Серия 9: ночные проверки после неудачи PINN и совместного поиска в E8.

    python -m thermal_protection.experiments.exp9_overnight ident
    python -m thermal_protection.experiments.exp9_overnight classic
    python -m thermal_protection.experiments.exp9_overnight pinn --variant no_curvature --seed 0
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from thermal_protection.experiments.exp6_identifiability import FACE_PAD, MID_PAD, MID_TILE, NEAR_TILE, TIMES
from thermal_protection.experiments.exp8_identifiability import degree_ok, linear_report, sensors_ok
from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    START_FACTOR,
    TABLE_DEGREES,
    coefficient_sensitivities,
    fit_block,
    fit_finite_volume,
    fit_pinn,
    pack_coefficients,
    start_coefficients,
    synthetic_measurements,
    table_problem,
    with_conductivity,
)
from thermal_protection.inverse.contact_resistance import Grid
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate

ROOT = Path(__file__).resolve().parent / "E9"
SEEDS = (0, 1, 2)
SENSORS_2 = (NEAR_TILE, MID_PAD)
SENSORS_3 = (MID_TILE, NEAR_TILE, MID_PAD)
SENSORS_4 = (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD)
SENSOR_LAYOUTS = {"s2": SENSORS_2, "s3": SENSORS_3, "s4": SENSORS_4}
CURVATURE = 0.1
TRUTH = table_problem(CHOSEN_DEGREES)
TRUTH_TABLE = table_problem(TABLE_DEGREES)

PINN_VARIANTS = {
    "no_curvature": {
        "curvature_weight": 0.0,
        "sensor_scale": 1.0,
        "freeze_adam_epochs": 0,
        "adaptive_sensors": False,
    },
    "sensor20": {
        "curvature_weight": CURVATURE,
        "sensor_scale": 20.0,
        "freeze_adam_epochs": 0,
        "adaptive_sensors": False,
    },
    "two_stage": {
        "curvature_weight": CURVATURE,
        "sensor_scale": 1.0,
        "freeze_adam_epochs": 3000,
        "adaptive_sensors": False,
    },
    "curvature": {
        "curvature_weight": CURVATURE,
        "sensor_scale": 1.0,
        "freeze_adam_epochs": 0,
        "adaptive_sensors": False,
    },
    "adaptive": {
        "curvature_weight": 0.0,
        "sensor_scale": 1.0,
        "freeze_adam_epochs": 0,
        "adaptive_sensors": True,
    },
}


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def identifiability() -> None:
    rows = []
    for degrees, problem in ((TABLE_DEGREES, TRUTH_TABLE), (CHOSEN_DEGREES, TRUTH)):
        for resistance in (0.0, 1e-2):
            jacobian = coefficient_sensitivities(problem, resistance, SENSORS_4, TIMES, Grid())
            report = linear_report(problem, jacobian, 0.5)
            row = {
                "tile_degree": degrees.tile,
                "pad_degree": degrees.pad,
                "resistance": resistance,
                "degree_ok": degree_ok(report),
                "sensors_ok": sensors_ok(report),
                "condition_number": report["condition_number"],
                "leading": report["max_leading_relative_sigma"],
                "k_relative_rmse_sigma": report["k_relative_rmse_sigma"],
                "min_singular": report["singular_values"][-1],
            }
            rows.append(row)
            print(
                f"deg {degrees.tile}/{degrees.pad} R={resistance:.0e} "
                f"cond {row['condition_number']:.3g} "
                f"lead {row['leading']['tile']:.1%}/{row['leading']['pad']:.1%} "
                f"ok {row['degree_ok'] and row['sensors_ok']}",
                flush=True,
            )
    table_ok = all(
        row["degree_ok"] and row["sensors_ok"]
        for row in rows
        if row["tile_degree"] == 3 and row["resistance"] == 0.0
    )
    save(ROOT / "identifiability_4sensors.json", {"table_degrees_ok": table_ok, "rows": rows})


def classic_job(job: tuple[str, int]) -> str:
    name, seed = job
    path = ROOT / "classic" / name / f"seed_{seed}.json"
    if path.is_file():
        return f"{name} seed {seed} уже посчитан"
    if name.startswith("table_"):
        _, resistance_tag, noise_tag = name.split("_")
        resistance = 0.0 if resistance_tag == "R0" else 1e-2
        noise = 0.0 if noise_tag == "n0" else 0.5
        data = synthetic_measurements(TRUTH_TABLE, resistance, SENSORS_4, TIMES, noise, seed)
        fit = fit_finite_volume(data, TRUTH_TABLE, resistance, CURVATURE)
    elif name.startswith("block_"):
        noise = 0.0 if name.endswith("n0") else 0.5
        data = synthetic_measurements(TRUTH, 1e-2, SENSORS_2, TIMES, noise, seed)
        fit = fit_block(data, TRUTH, CURVATURE)
    elif name.startswith("multi_"):
        _, factor_tag, resistance_tag = name.split("_")
        factor = 0.8 if factor_tag == "k08" else 1.2
        start_resistance = 1e-3 if resistance_tag == "r1e3" else 1e-2
        data = synthetic_measurements(TRUTH, 1e-2, SENSORS_2, TIMES, 0.5, seed)
        fit = fit_finite_volume(
            data,
            TRUTH,
            None,
            CURVATURE,
            fit_resistance=True,
            start_k=factor * pack_coefficients(TRUTH),
            start_resistance=start_resistance,
        )
    else:
        raise ValueError(name)
    save(path, {"scenario": name, "seed": seed, "fit": fit})
    errors = fit["errors"]
    return (
        f"{name} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"R {fit['resistance']:.3e}, невязка {fit['misfit_rms_kelvin']:.3f} К, {fit['seconds']:.0f} с"
    )


def classic(workers: int) -> None:
    ident = json.loads((ROOT / "identifiability_4sensors.json").read_text(encoding="utf-8"))
    jobs = []
    if ident["table_degrees_ok"]:
        for resistance in ("R0", "R1e2"):
            for noise in ("n0", "n05"):
                for seed in SEEDS:
                    jobs.append((f"table_{resistance}_{noise}", seed))
    else:
        print("табличные степени на четырёх датчиках не определяются, восстановление не запускается", flush=True)
    for noise in ("n0", "n05"):
        for seed in SEEDS:
            jobs.append((f"block_{noise}", seed))
    for factor in ("k08", "k12"):
        for resistance in ("r1e3", "r1e2"):
            jobs.append((f"multi_{factor}_{resistance}", 0))
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(classic_job, jobs):
            print(line, flush=True)


def confirm_multistart(workers: int) -> None:
    rows = []
    for factor in ("k08", "k12"):
        for resistance in ("r1e3", "r1e2"):
            path = ROOT / "classic" / f"multi_{factor}_{resistance}" / "seed_0.json"
            fit = json.loads(path.read_text(encoding="utf-8"))["fit"]
            error = abs(fit["resistance"] / 1e-2 - 1.0)
            rows.append((error, f"multi_{factor}_{resistance}", fit))
    rows.sort(key=lambda item: item[0])
    best_error, best_name, _ = rows[0]
    print(f"лучший старт seed 0: {best_name}, ошибка R {best_error:.1%}", flush=True)
    if best_error > 0.2:
        print("ни один старт не удержал R_c в пределах 20 %, остальные seed не запускаются", flush=True)
        return
    jobs = [(best_name, seed) for seed in (1, 2)]
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(classic_job, jobs):
            print(line, flush=True)


def run_pinn(
    variant: str,
    seed: int,
    sensors: str,
    noise: float,
    resistance: float,
    joint: bool = False,
    train_seed: int | None = None,
) -> None:
    train_seed = seed if train_seed is None else train_seed
    tag = f"{variant}_{sensors}_R{resistance:.0e}_n{noise:g}"
    if joint:
        tag = f"joint_{tag}"
    if train_seed != seed:
        tag = f"{tag}_train{train_seed}"
    directory = ROOT / "pinn" / tag / f"seed_{seed}"
    if (directory / "metrics.json").is_file():
        print(f"{tag} seed {seed} уже посчитан", flush=True)
        return
    spec = PINN_VARIANTS[variant]
    chosen = SENSOR_LAYOUTS[sensors]
    truth = TRUTH
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    config = TrainConfig(lbfgs_steps=200)
    print(f"старт {tag} seed {seed}", flush=True)
    data = synthetic_measurements(truth, resistance, chosen, TIMES, noise, seed)
    layer_1, layer_2, history, trajectory, report, recovered = fit_pinn(
        data,
        truth,
        config,
        train_seed,
        device,
        None if joint else resistance,
        spec["curvature_weight"],
        joint,
        spec["sensor_scale"],
        spec["freeze_adam_epochs"],
        spec["adaptive_sensors"],
    )
    problem = with_conductivity(truth, pack_coefficients(truth), resistance)
    reference = solve_nonlinear_two_layer(problem, 540, 2001)
    metrics, arrays = evaluate(layer_1, layer_2, problem, reference, device, stride=5)
    kept = {
        key: metrics[key]
        for key in ("relative_l2", "rmse", "max_abs", "relative_l2_layer_1", "relative_l2_layer_2")
    }
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "fields.npz", history=history, trajectory=trajectory, **{
        key: arrays[key] for key in ("x", "t", "predicted", "target")
    })
    passed = (
        report["errors"]["tile_rmse"] <= 0.02
        and report["errors"]["pad_rmse"] <= 0.02
        and report["misfit_rms_kelvin"] <= 0.15
    )
    save(
        directory / "metrics.json",
        {
            "scenario": tag,
            "seed": seed,
            "train_seed": train_seed,
            "variant": spec,
            "config": asdict(config),
            "training": report,
            "metrics": kept,
            "pilot_passed": passed,
        },
    )
    errors = report["errors"]
    print(
        f"готово {tag} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"невязка {report['misfit_rms_kelvin']:.3f} К, пилот {passed}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 9")
    parser.add_argument("phase", choices=("ident", "classic", "confirm_multi", "pinn"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--variant", choices=tuple(PINN_VARIANTS), default="no_curvature")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sensors", choices=("s2", "s3", "s4"), default="s2")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--resistance", type=float, default=0.0)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--train-seed", type=int, default=None)
    arguments = parser.parse_args()
    if arguments.phase == "ident":
        identifiability()
    elif arguments.phase == "classic":
        classic(arguments.workers)
    elif arguments.phase == "confirm_multi":
        confirm_multistart(arguments.workers)
    else:
        run_pinn(
            arguments.variant,
            arguments.seed,
            arguments.sensors,
            arguments.noise,
            arguments.resistance,
            arguments.joint,
            arguments.train_seed,
        )


if __name__ == "__main__":
    main()
