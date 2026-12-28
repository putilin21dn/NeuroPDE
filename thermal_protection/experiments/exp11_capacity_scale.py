"""Серия 11: определяется ли множитель ``C`` вместе с ``k(T)``.

    python -m thermal_protection.experiments.exp11_capacity_scale ident
    python -m thermal_protection.experiments.exp11_capacity_scale classic
    python -m thermal_protection.experiments.exp11_capacity_scale pinn --kind common --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from thermal_protection.experiments.exp6_identifiability import FACE_PAD, MID_PAD, MID_TILE, NEAR_TILE, TIMES
from thermal_protection.experiments.exp8_identifiability import linear_report
from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    FIT_GRID,
    START_FACTOR,
    ZERO_NOISE_SIGMA,
    coefficient_sensitivities,
    conductivity_errors,
    curvature_penalty,
    pack_coefficients,
    physical_conductivity,
    positivity_violation,
    fit_pinn,
    start_coefficients,
    synthetic_measurements,
    table_problem,
    unpack_coefficients,
    with_capacity_scale,
    with_conductivity,
    with_layer_capacity_scales,
)
from thermal_protection.inverse.contact_resistance import Grid, sensor_readings
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate

ROOT = Path(__file__).resolve().parent / "E11"
SEEDS = (0, 1, 2)
SENSORS_4 = (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD)
NOISE_KELVIN = 0.5
CURVATURE = 0.1
CAPACITY_BIAS = 1.10
TRUTH = table_problem(CHOSEN_DEGREES)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def scale_sensitivity(
    problem,
    resistance: float,
    sensors,
    times: np.ndarray,
    tile: bool,
    pad: bool,
    step: float = 0.02,
) -> np.ndarray:
    known = with_conductivity(problem, pack_coefficients(problem), resistance)
    high = with_layer_capacity_scales(known, 1.0 + step if tile else 1.0, 1.0 + step if pad else 1.0)
    low = with_layer_capacity_scales(known, 1.0 - step if tile else 1.0, 1.0 - step if pad else 1.0)
    return ((sensor_readings(high, sensors, times, Grid()) - sensor_readings(low, sensors, times, Grid())) / (2.0 * step)).reshape(
        -1
    )


def joint_report(problem, jacobian: np.ndarray, n_scales: int, noise: float) -> dict[str, object]:
    scaled = jacobian / noise
    covariance = np.linalg.pinv(scaled.T @ scaled)
    sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    k_coeff = pack_coefficients(problem)
    n_k = k_coeff.size
    n_tile = len(problem.material_1.conductivity)
    k_relative = sigma[:n_k] / np.maximum(np.abs(k_coeff), 1e-12)
    scale_relative = sigma[n_k:]
    singular = np.linalg.svd(scaled, compute_uv=False)
    k_covariance = covariance[:n_k, :n_k]
    k_sigma = {}
    for layer, material, index in (
        ("tile", problem.material_1, slice(0, n_tile)),
        ("pad", problem.material_2, slice(n_tile, n_k)),
    ):
        kelvin = np.linspace(300.0, 540.0 if layer == "tile" else 386.0, 25)
        theta = (kelvin - 300.0) / 1000.0
        design = np.vander(theta, N=len(material.conductivity), increasing=True)
        variance = np.einsum("ij,jk,ik->i", design, k_covariance[index, index], design)
        values = physical_conductivity(problem, material, kelvin)
        diffusion = float(problem.info["duration_seconds"]) / (
            144.0 * 1150.0 * float(problem.info["length_m"]) ** 2
        )
        k_sigma[layer] = float(np.sqrt(np.mean(variance)) / np.mean(values) / diffusion)
    return {
        "condition_number": float(singular[0] / max(singular[-1], 1e-30)),
        "singular_values": singular.tolist(),
        "max_leading_k_sigma": {
            "tile": float(k_relative[n_tile - 1]),
            "pad": float(k_relative[-1]),
        },
        "scale_relative_sigma": scale_relative.tolist(),
        "max_scale_relative_sigma": float(np.max(scale_relative)) if n_scales else 0.0,
        "k_relative_rmse_sigma": k_sigma,
    }


def allowed(report: dict[str, object]) -> bool:
    leading = report["max_leading_k_sigma"]
    k_rmse = report["k_relative_rmse_sigma"]
    return (
        report["condition_number"] <= 1e4
        and leading["tile"] <= 0.50
        and leading["pad"] <= 0.50
        and report["max_scale_relative_sigma"] <= 0.20
        and k_rmse["tile"] <= 0.05
        and k_rmse["pad"] <= 0.05
    )


def identifiability() -> None:
    rows = []
    for resistance in (0.0, 1e-2):
        k_jacobian = coefficient_sensitivities(TRUTH, resistance, SENSORS_4, TIMES, Grid())
        k_only = linear_report(TRUTH, k_jacobian, NOISE_KELVIN)
        common = scale_sensitivity(TRUTH, resistance, SENSORS_4, TIMES, True, True)
        tile = scale_sensitivity(TRUTH, resistance, SENSORS_4, TIMES, True, False)
        pad = scale_sensitivity(TRUTH, resistance, SENSORS_4, TIMES, False, True)
        reports = {
            "k_only": {
                "condition_number": k_only["condition_number"],
                "max_leading_k_sigma": k_only["max_leading_relative_sigma"],
                "max_scale_relative_sigma": 0.0,
                "k_relative_rmse_sigma": k_only["k_relative_rmse_sigma"],
            },
            "common_scale": joint_report(TRUTH, np.column_stack((k_jacobian, common)), 1, NOISE_KELVIN),
            "layer_scales": joint_report(TRUTH, np.column_stack((k_jacobian, tile, pad)), 2, NOISE_KELVIN),
        }
        row = {
            "resistance": resistance,
            "reports": reports,
            "allowed": {name: allowed(report) if name != "k_only" else True for name, report in reports.items()},
        }
        rows.append(row)
        for name, report in reports.items():
            print(
                f"R={resistance:.0e} {name}: κ {report['condition_number']:.3g} "
                f"k lead {report['max_leading_k_sigma']['tile']:.1%}/{report['max_leading_k_sigma']['pad']:.1%} "
                f"scale {report['max_scale_relative_sigma']:.1%} "
                f"k {report['k_relative_rmse_sigma']['tile']:.1%}/{report['k_relative_rmse_sigma']['pad']:.1%} "
                f"allowed {row['allowed'][name]}",
                flush=True,
            )
    payload = {
        "noise_kelvin": NOISE_KELVIN,
        "rows": rows,
        "any_scale_allowed": any(
            row["allowed"]["common_scale"] or row["allowed"]["layer_scales"] for row in rows
        ),
    }
    save(ROOT / "identifiability.json", payload)
    print("хотя бы один набор с множителем C разрешён:", payload["any_scale_allowed"], flush=True)


def apply_scales(problem, coefficients: np.ndarray, resistance: float, scales: np.ndarray, layer_scales: bool):
    scaled = with_conductivity(problem, coefficients, resistance)
    if layer_scales:
        return with_layer_capacity_scales(scaled, float(scales[0]), float(scales[1]))
    return with_layer_capacity_scales(scaled, float(scales[0]), float(scales[0]))


def fit_k_and_scales(data, model, resistance: float, layer_scales: bool) -> dict[str, object]:
    started = time.perf_counter()
    sigma = data.noise_kelvin or ZERO_NOISE_SIGMA
    n_tile = len(model.material_1.conductivity)
    start_k = start_coefficients(model)
    n_scales = 2 if layer_scales else 1
    start = np.concatenate((start_k, np.zeros(n_scales)))
    calls = 0

    def split(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return parameters[: start_k.size], np.exp(parameters[start_k.size :])

    def residuals(parameters: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        coefficients, scales = split(parameters)
        problem = apply_scales(model, coefficients, resistance, scales, layer_scales)
        misfit = (sensor_readings(problem, data.sensors, data.times, FIT_GRID) - data.kelvin).reshape(-1) / sigma
        pieces = [misfit]
        if CURVATURE > 0.0:
            pieces.append(np.array([math.sqrt(CURVATURE) * math.sqrt(max(curvature_penalty(coefficients, n_tile), 0.0))]))
        violation = positivity_violation(model, coefficients)
        if violation > 0.0:
            pieces.append(np.array([1e3 * violation]))
        return np.concatenate(pieces)

    result = least_squares(residuals, start, xtol=1e-8, ftol=1e-10)
    coefficients, scales = split(result.x)
    recovered = apply_scales(model, coefficients, resistance, scales, layer_scales)
    misfit = sensor_readings(recovered, data.sensors, data.times, FIT_GRID) - data.kelvin
    tile, pad = unpack_coefficients(model, coefficients)
    return {
        "coefficients": {"tile": list(tile), "pad": list(pad)},
        "capacity_scales": scales.tolist(),
        "resistance": resistance,
        "misfit_rms_kelvin": float(np.sqrt(np.mean(misfit**2))),
        "converged": bool(result.success),
        "solver_calls": calls,
        "seconds": time.perf_counter() - started,
        "positive": positivity_violation(model, coefficients) == 0.0,
        "errors": conductivity_errors(model, with_conductivity(model, coefficients, resistance)),
        "start_factor": START_FACTOR,
    }


def classic_job(job: tuple[str, int]) -> str:
    name, seed = job
    path = ROOT / "classic" / name / f"seed_{seed}.json"
    if path.is_file():
        return f"{name} seed {seed} уже посчитан"
    kind, noise_tag = name.split("_")
    noise = {"n0": 0.0, "n05": 0.5, "n2": 2.0}[noise_tag]
    data_truth = with_capacity_scale(TRUTH, CAPACITY_BIAS)
    data = synthetic_measurements(data_truth, 1e-2, SENSORS_4, TIMES, noise, seed)
    fit = fit_k_and_scales(data, TRUTH, 1e-2, layer_scales=(kind == "layers"))
    scale_errors = [abs(value / CAPACITY_BIAS - 1.0) for value in fit["capacity_scales"]]
    payload = {
        "scenario": name,
        "seed": seed,
        "fit": fit,
        "scale_relative_errors": scale_errors,
        "max_scale_relative_error": max(scale_errors),
    }
    save(path, payload)
    errors = fit["errors"]
    scales = ", ".join(f"{value:.4f}" for value in fit["capacity_scales"])
    return (
        f"{name} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"C {scales}, невязка {fit['misfit_rms_kelvin']:.3f} К, {fit['seconds']:.0f} с"
    )


def classic_passes_zero_noise() -> bool:
    ident = json.loads((ROOT / "identifiability.json").read_text(encoding="utf-8"))
    row = next(item for item in ident["rows"] if item["resistance"] == 0.01)
    kinds = []
    if row["allowed"]["common_scale"]:
        kinds.append("common")
    if row["allowed"]["layer_scales"]:
        kinds.append("layers")
    for kind in kinds:
        for seed in SEEDS:
            path = ROOT / "classic" / f"{kind}_n0" / f"seed_{seed}.json"
            if not path.is_file():
                return False
            payload = json.loads(path.read_text(encoding="utf-8"))
            errors = payload["fit"]["errors"]
            if errors["tile_rmse"] > 0.05 or errors["pad_rmse"] > 0.05:
                return False
            if payload["max_scale_relative_error"] > 0.05:
                return False
    return True


def classic(workers: int) -> None:
    ident = json.loads((ROOT / "identifiability.json").read_text(encoding="utf-8"))
    if not ident["any_scale_allowed"]:
        print("множитель C вместе с k не определяется, восстановление не запускается", flush=True)
        save(ROOT / "classic_summary.json", {"ran": False, "reason": "identifiability"})
        return
    row = next(item for item in ident["rows"] if item["resistance"] == 0.01)
    jobs = []
    for kind, key in (("common", "common_scale"), ("layers", "layer_scales")):
        if not row["allowed"][key]:
            print(f"{kind}: идентифицируемость при R_c=1e-2 не разрешила набор", flush=True)
            continue
        for noise in ("n0", "n05"):
            for seed in SEEDS:
                jobs.append((f"{kind}_{noise}", seed))
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(classic_job, jobs):
            print(line, flush=True)
    passed = classic_passes_zero_noise()
    print("классика без шума проходит 5 % по k и множителю C:", passed, flush=True)
    extra = []
    if passed:
        for kind, key in (("common", "common_scale"), ("layers", "layer_scales")):
            if row["allowed"][key]:
                for seed in SEEDS:
                    extra.append((f"{kind}_n2", seed))
        with ProcessPoolExecutor(workers) as pool:
            for line in pool.map(classic_job, extra):
                print(line, flush=True)
    save(ROOT / "classic_summary.json", {"ran": True, "zero_noise_ok": passed})


def run_pinn(kind: str, seed: int, noise: float) -> None:
    tag = f"{kind}_R1e-02_n{noise:g}"
    directory = ROOT / "pinn" / tag / f"seed_{seed}"
    if (directory / "metrics.json").is_file():
        print(f"{tag} seed {seed} уже посчитан", flush=True)
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    config = TrainConfig(lbfgs_steps=200)
    data_truth = with_capacity_scale(TRUTH, CAPACITY_BIAS)
    print(f"старт {tag} seed {seed}", flush=True)
    data = synthetic_measurements(data_truth, 1e-2, SENSORS_4, TIMES, noise, seed)
    layer_1, layer_2, history, trajectory, report, recovered = fit_pinn(
        data,
        TRUTH,
        config,
        seed,
        device,
        1e-2,
        0.0,
        capacity_scales=kind,
    )
    problem = with_conductivity(data_truth, pack_coefficients(data_truth), 1e-2)
    reference = solve_nonlinear_two_layer(problem, 540, 2001)
    metrics, arrays = evaluate(layer_1, layer_2, problem, reference, device, stride=5)
    kept = {
        key: metrics[key]
        for key in ("relative_l2", "rmse", "max_abs", "relative_l2_layer_1", "relative_l2_layer_2")
    }
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "fields.npz",
        history=history,
        trajectory=trajectory,
        **{key: arrays[key] for key in ("x", "t", "predicted", "target")},
    )
    scale_errors = [abs(value / CAPACITY_BIAS - 1.0) for value in report["capacity_scales"]]
    save(
        directory / "metrics.json",
        {
            "scenario": tag,
            "seed": seed,
            "config": asdict(config),
            "training": report,
            "scale_relative_errors": scale_errors,
            "metrics": kept,
        },
    )
    errors = report["errors"]
    scales = ", ".join(f"{value:.4f}" for value in report["capacity_scales"])
    print(
        f"готово {tag} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"C {scales}, невязка {report['misfit_rms_kelvin']:.3f} К",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 11")
    parser.add_argument("phase", choices=("ident", "classic", "pinn"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--kind", choices=("common", "layers"), default="common")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", type=float, default=0.0)
    arguments = parser.parse_args()
    if arguments.phase == "ident":
        identifiability()
    elif arguments.phase == "classic":
        classic(arguments.workers)
    else:
        run_pinn(arguments.kind, arguments.seed, arguments.noise)


if __name__ == "__main__":
    main()
