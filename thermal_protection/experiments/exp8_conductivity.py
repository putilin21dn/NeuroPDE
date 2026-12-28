"""Серия 8: восстановление коэффициентов ``k_i(T)`` по двум термопарам.

    python -m thermal_protection.experiments.exp8_conductivity pilot
    python -m thermal_protection.experiments.exp8_conductivity classic
    python -m thermal_protection.experiments.exp8_conductivity pinn --seed 0
    python -m thermal_protection.experiments.exp8_conductivity summary

Готовые прогоны не пересчитываются, если не передан ``--force``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from thermal_protection.experiments.exp6_identifiability import MID_PAD, NEAR_TILE, TIMES
from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    fit_finite_volume,
    fit_pinn,
    pack_coefficients,
    synthetic_measurements,
    table_problem,
    with_conductivity,
)
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate

ROOT = Path(__file__).resolve().parent / "E8"
SEEDS = (0, 1, 2)
SENSORS = (NEAR_TILE, MID_PAD)
LBFGS_STEPS = 200
PILOT_WEIGHTS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
TRUTH = table_problem(CHOSEN_DEGREES)

SCENARIOS = {
    f"R{resistance:.0e}_noise{noise:g}": {"resistance": resistance, "noise_kelvin": noise, "joint": False}
    for resistance in (0.0, 1e-2)
    for noise in (0.0, 0.5, 2.0)
}
SCENARIOS["joint_R1e-02_noise0.5"] = {"resistance": 1e-2, "noise_kelvin": 0.5, "joint": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 8")
    parser.add_argument("phase", choices=("pilot", "classic", "pinn", "summary"))
    parser.add_argument("--scenario", action="append", choices=tuple(SCENARIOS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="pinn")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--lbfgs", type=int, default=LBFGS_STEPS)
    arguments = parser.parse_args()
    names = arguments.scenario or [name for name, item in SCENARIOS.items() if not item["joint"]]
    if arguments.phase == "pilot":
        run_pilot(arguments.force)
    elif arguments.phase == "classic":
        jobs = [(name, seed, arguments.force) for name in names for seed in SEEDS]
        with ProcessPoolExecutor(arguments.workers) as pool:
            for line in pool.map(run_classic, *zip(*jobs, strict=True)):
                print(line, flush=True)
    elif arguments.phase == "pinn":
        for name in names:
            run_pinn(name, arguments.seed, arguments.tag, arguments.force, arguments.lbfgs)
    else:
        summarize(arguments.tag)


def curvature_weight() -> float:
    path = ROOT / "pilot_curvature.json"
    if not path.is_file():
        raise FileNotFoundError("сначала нужен пробный выбор λ: python -m thermal_protection.experiments.exp8_conductivity pilot")
    return float(json.loads(path.read_text(encoding="utf-8"))["chosen"])


def measurements(name: str, seed: int):
    scenario = SCENARIOS[name]
    return synthetic_measurements(
        TRUTH, scenario["resistance"], SENSORS, TIMES, scenario["noise_kelvin"], seed
    )


def run_pilot(force: bool) -> None:
    path = ROOT / "pilot_curvature.json"
    if path.is_file() and not force:
        print(path.read_text(encoding="utf-8"))
        return
    data = synthetic_measurements(TRUTH, 0.0, SENSORS, TIMES, 0.5, 0)
    rows = []
    baseline = None
    for weight in PILOT_WEIGHTS:
        result = fit_finite_volume(data, TRUTH, 0.0, weight, fit_resistance=False)
        row = {
            "curvature_weight": weight,
            "misfit_rms_kelvin": result["misfit_rms_kelvin"],
            "positive": result["positive"],
            "converged": result["converged"],
            "seconds": result["seconds"],
        }
        rows.append(row)
        print(
            f"λ={weight:g}: невязка {row['misfit_rms_kelvin']:.4f} К, "
            f"положительна {row['positive']}, {row['seconds']:.0f} с",
            flush=True,
        )
        if weight == 0.0:
            baseline = row
    assert baseline is not None
    chosen = 0.0
    for row in rows:
        if (
            row["positive"]
            and row["converged"]
            and row["misfit_rms_kelvin"] <= baseline["misfit_rms_kelvin"] + 0.05
        ):
            chosen = float(row["curvature_weight"])
    payload = {
        "rule": "наибольшее λ, при котором k положительна и невязка не хуже λ=0 больше чем на 0.05 К",
        "scenario": "R0e+00_noise0.5",
        "seed": 0,
        "rows": rows,
        "chosen": chosen,
        "condition_number_choice": 466.31912060713154,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"выбрано λ = {chosen:g}", flush=True)


def run_classic(name: str, seed: int, force: bool) -> str:
    path = ROOT / "classic" / name / f"seed_{seed}.json"
    if path.is_file() and not force:
        return f"{name} seed {seed} уже посчитан"
    scenario = SCENARIOS[name]
    data = measurements(name, seed)
    weight = curvature_weight()
    result = fit_finite_volume(
        data, TRUTH, None if scenario["joint"] else scenario["resistance"], weight, scenario["joint"]
    )
    payload = {"scenario": name, "seed": seed, "truth": scenario, "fit": result}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    errors = result["errors"]
    extra = f", R {result['resistance']:.3e}" if scenario["joint"] else ""
    return (
        f"{name} seed {seed}: k плитки {errors['tile_rmse']:.2%}, SIP {errors['pad_rmse']:.2%}, "
        f"невязка {result['misfit_rms_kelvin']:.3f} К, {result['seconds']:.0f} с{extra}"
    )


def run_pinn(name: str, seed: int, tag: str, force: bool, lbfgs_steps: int) -> None:
    directory = ROOT / tag / name / f"seed_{seed}"
    if (directory / "metrics.json").is_file() and not force:
        print(f"{name} seed {seed} уже посчитан", flush=True)
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    scenario, config = SCENARIOS[name], TrainConfig(lbfgs_steps=lbfgs_steps)
    print(f"старт {name} seed {seed}", flush=True)
    data = measurements(name, seed)
    weight = curvature_weight()
    layer_1, layer_2, history, trajectory, report, recovered = fit_pinn(
        data,
        TRUTH,
        config,
        seed,
        device,
        None if scenario["joint"] else scenario["resistance"],
        weight,
        scenario["joint"],
    )
    problem = with_conductivity(TRUTH, pack_coefficients(TRUTH), scenario["resistance"])
    reference = solve_nonlinear_two_layer(problem, 540, 2001)
    metrics, arrays = evaluate(layer_1, layer_2, problem, reference, device, stride=5)
    kept = {
        key: metrics[key]
        for key in ("relative_l2", "rmse", "max_abs", "relative_l2_layer_1", "relative_l2_layer_2")
    }
    kept["coefficient_drift_last_20_steps"] = float(
        np.max(np.ptp(trajectory[-20:], axis=0) / np.maximum(np.abs(trajectory[-1]), 1e-12))
    )
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "fields.npz",
        history=history,
        trajectory=trajectory,
        measured=data.kelvin,
        times=data.times,
        **{key: arrays[key] for key in ("x", "t", "predicted", "target")},
    )
    payload = {
        "scenario": name,
        "seed": seed,
        "truth": scenario,
        "torch": torch.__version__,
        "config": asdict(config),
        "training": report,
        "metrics": kept,
        "recovered_problem": recovered.name,
    }
    (directory / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    errors = report["errors"]
    extra = f", R {report['resistance']:.3e}" if scenario["joint"] else ""
    print(
        f"готово {name} seed {seed}: k плитки {errors['tile_rmse']:.2%}, SIP {errors['pad_rmse']:.2%}, "
        f"L2 {kept['relative_l2']:.2e}, {report['seconds']:.0f} с{extra}",
        flush=True,
    )


def summarize(tag: str) -> None:
    summary = {}
    names = list(SCENARIOS)
    for name in names:
        row: dict[str, list] = {}
        seconds = {"classic": [], "pinn": []}
        for seed in SEEDS:
            classic = ROOT / "classic" / name / f"seed_{seed}.json"
            if classic.is_file():
                payload = json.loads(classic.read_text(encoding="utf-8"))
                fit = payload["fit"]
                for key, value in fit["errors"].items():
                    row.setdefault(f"classic_{key}", []).append(value)
                row.setdefault("classic_misfit", []).append(fit["misfit_rms_kelvin"])
                seconds["classic"].append(fit["seconds"])
                if SCENARIOS[name]["joint"]:
                    row.setdefault("classic_resistance", []).append(fit["resistance"] / 1e-2 - 1.0)
            pinn = ROOT / tag / name / f"seed_{seed}" / "metrics.json"
            if pinn.is_file():
                payload = json.loads(pinn.read_text(encoding="utf-8"))
                training = payload["training"]
                for key, value in training["errors"].items():
                    row.setdefault(f"pinn_{key}", []).append(value)
                row.setdefault("pinn_misfit", []).append(training["misfit_rms_kelvin"])
                row.setdefault("pinn_relative_l2", []).append(payload["metrics"]["relative_l2"])
                seconds["pinn"].append(training["seconds"])
                if SCENARIOS[name]["joint"]:
                    row.setdefault("pinn_resistance", []).append(training["resistance"] / 1e-2 - 1.0)
        if row:
            row["classic_seconds"] = seconds["classic"]
            row["pinn_seconds"] = seconds["pinn"]
            summary[name] = row
            parts = []
            for key in ("classic_tile_rmse", "classic_pad_rmse", "pinn_tile_rmse", "pinn_pad_rmse"):
                if key in row:
                    parts.append(
                        f"{key}: " + ", ".join(f"{value:.2%}" for value in row[key])
                        + f" (медиана {statistics.median(row[key]):.2%})"
                    )
            print(name, "|", " | ".join(parts), flush=True)
    (ROOT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
