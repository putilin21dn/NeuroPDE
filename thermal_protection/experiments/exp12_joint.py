"""Серия 12: определяются ли сразу ``k(T)``, ``R_c`` и множитель ``C``.

    python -m thermal_protection.experiments.exp12_joint ident
    python -m thermal_protection.experiments.exp12_joint classic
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
from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    FIT_GRID,
    START_FACTOR,
    START_RESISTANCE,
    ZERO_NOISE_SIGMA,
    coefficient_sensitivities,
    conductivity_errors,
    curvature_penalty,
    pack_coefficients,
    physical_conductivity,
    positivity_violation,
    resistance_sensitivity,
    scaled_readings,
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
from thermal_protection.inverse.conductivity import fit_pinn

ROOT = Path(__file__).resolve().parent / "E12"
SEEDS = (0, 1, 2)
SENSORS_4 = (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD)
NOISE_KELVIN = 0.5
CURVATURE = 0.1
CAPACITY_BIAS = 1.10
TRUE_RESISTANCE = 1e-2
TRUTH = table_problem(CHOSEN_DEGREES)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def scale_sensitivity(problem, resistance: float, tile: bool, pad: bool, step: float = 0.02) -> np.ndarray:
    known = with_conductivity(problem, pack_coefficients(problem), resistance)
    high = with_layer_capacity_scales(known, 1.0 + step if tile else 1.0, 1.0 + step if pad else 1.0)
    low = with_layer_capacity_scales(known, 1.0 - step if tile else 1.0, 1.0 - step if pad else 1.0)
    high_t = sensor_readings(high, SENSORS_4, TIMES, Grid())
    low_t = sensor_readings(low, SENSORS_4, TIMES, Grid())
    return ((high_t - low_t) / (2.0 * step)).reshape(-1)


def joint_report(problem, jacobian: np.ndarray, n_extra: int, noise: float) -> dict[str, object]:
    scaled = jacobian / noise
    covariance = np.linalg.pinv(scaled.T @ scaled)
    sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    k_coeff = pack_coefficients(problem)
    n_k = k_coeff.size
    n_tile = len(problem.material_1.conductivity)
    k_relative = sigma[:n_k] / np.maximum(np.abs(k_coeff), 1e-12)
    extra = sigma[n_k:]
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
        "extra_relative_sigma": extra.tolist(),
        "max_extra_relative_sigma": float(np.max(extra)) if n_extra else 0.0,
        "k_relative_rmse_sigma": k_sigma,
        "n_extra": n_extra,
    }


def allowed(report: dict[str, object]) -> bool:
    leading = report["max_leading_k_sigma"]
    k_rmse = report["k_relative_rmse_sigma"]
    extra_ok = report["max_extra_relative_sigma"] <= 0.20
    return (
        report["condition_number"] <= 1e4
        and leading["tile"] <= 0.50
        and leading["pad"] <= 0.50
        and extra_ok
        and k_rmse["tile"] <= 0.05
        and k_rmse["pad"] <= 0.05
    )


def identifiability() -> None:
    resistance = TRUE_RESISTANCE
    k_jacobian = coefficient_sensitivities(TRUTH, resistance, SENSORS_4, TIMES, Grid())
    r_column = resistance_sensitivity(TRUTH, resistance, SENSORS_4, TIMES, Grid()).reshape(-1, 1)
    common = scale_sensitivity(TRUTH, resistance, True, True).reshape(-1, 1)
    tile = scale_sensitivity(TRUTH, resistance, True, False).reshape(-1, 1)
    pad = scale_sensitivity(TRUTH, resistance, False, True).reshape(-1, 1)
    reports = {
        "k_and_r": joint_report(TRUTH, np.column_stack((k_jacobian, r_column)), 1, NOISE_KELVIN),
        "k_and_c": joint_report(TRUTH, np.column_stack((k_jacobian, common)), 1, NOISE_KELVIN),
        "k_r_c": joint_report(TRUTH, np.column_stack((k_jacobian, r_column, common)), 2, NOISE_KELVIN),
        "k_r_layers": joint_report(TRUTH, np.column_stack((k_jacobian, r_column, tile, pad)), 3, NOISE_KELVIN),
    }
    scale = 1.10
    base = sensor_readings(with_conductivity(TRUTH, pack_coefficients(TRUTH), resistance), SENSORS_4, TIMES)
    invariant = scaled_readings(
        TRUTH,
        resistance,
        SENSORS_4,
        TIMES,
        conductivity_scale=scale,
        capacity_scale=scale,
    )
    payload = {
        "noise_kelvin": NOISE_KELVIN,
        "resistance": resistance,
        "scale_invariance_max_abs_kelvin": float(np.max(np.abs(invariant - base))),
        "reports": reports,
        "allowed": {name: allowed(report) for name, report in reports.items()},
        "joint_rc_allowed": allowed(reports["k_r_c"]) or allowed(reports["k_r_layers"]),
    }
    save(ROOT / "identifiability.json", payload)
    print(
        f"масштаб k, C и R_c вместе меняет показания на {payload['scale_invariance_max_abs_kelvin']:.3e} К",
        flush=True,
    )
    for name, report in reports.items():
        extra = report["extra_relative_sigma"]
        extra_text = "/".join(f"{value:.1%}" for value in extra) if extra else "—"
        print(
            f"{name}: κ {report['condition_number']:.3g} "
            f"k lead {report['max_leading_k_sigma']['tile']:.1%}/{report['max_leading_k_sigma']['pad']:.1%} "
            f"extra {extra_text} "
            f"k {report['k_relative_rmse_sigma']['tile']:.1%}/{report['k_relative_rmse_sigma']['pad']:.1%} "
            f"allowed {payload['allowed'][name]}",
            flush=True,
        )
    print("совместный R_c и множитель C разрешён:", payload["joint_rc_allowed"], flush=True)


def apply_state(model, coefficients, resistance, scales, layer_scales: bool):
    scaled = with_conductivity(model, coefficients, resistance)
    if layer_scales:
        return with_layer_capacity_scales(scaled, float(scales[0]), float(scales[1]))
    return with_layer_capacity_scales(scaled, float(scales[0]), float(scales[0]))


def fit_joint(data, model, layer_scales: bool) -> dict[str, object]:
    started = time.perf_counter()
    sigma = data.noise_kelvin or ZERO_NOISE_SIGMA
    n_tile = len(model.material_1.conductivity)
    start_k = start_coefficients(model)
    n_scales = 2 if layer_scales else 1
    start = np.concatenate((start_k, [math.log(START_RESISTANCE)], np.zeros(n_scales)))
    calls = 0

    def split(parameters: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        coefficients = parameters[: start_k.size]
        resistance = math.exp(float(parameters[start_k.size]))
        scales = np.exp(parameters[start_k.size + 1 :])
        return coefficients, resistance, scales

    def residuals(parameters: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        coefficients, resistance, scales = split(parameters)
        problem = apply_state(model, coefficients, resistance, scales, layer_scales)
        misfit = (sensor_readings(problem, data.sensors, data.times, FIT_GRID) - data.kelvin).reshape(-1) / sigma
        pieces = [misfit]
        if CURVATURE > 0.0:
            pieces.append(
                np.array([math.sqrt(CURVATURE) * math.sqrt(max(curvature_penalty(coefficients, n_tile), 0.0))])
            )
        violation = positivity_violation(model, coefficients)
        if violation > 0.0:
            pieces.append(np.array([1e3 * violation]))
        return np.concatenate(pieces)

    low = [-np.inf] * start_k.size + [math.log(1e-5)] + [-np.inf] * n_scales
    high = [np.inf] * start_k.size + [math.log(1.0)] + [np.inf] * n_scales
    result = least_squares(residuals, start, bounds=(low, high), xtol=1e-8, ftol=1e-10)
    coefficients, resistance, scales = split(result.x)
    recovered = apply_state(model, coefficients, resistance, scales, layer_scales)
    misfit = sensor_readings(recovered, data.sensors, data.times, FIT_GRID) - data.kelvin
    tile, pad = unpack_coefficients(model, coefficients)
    return {
        "coefficients": {"tile": list(tile), "pad": list(pad)},
        "resistance": resistance,
        "capacity_scales": scales.tolist(),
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
    data = synthetic_measurements(data_truth, TRUE_RESISTANCE, SENSORS_4, TIMES, noise, seed)
    fit = fit_joint(data, TRUTH, layer_scales=(kind == "layers"))
    payload = {
        "scenario": name,
        "seed": seed,
        "fit": fit,
        "resistance_relative_error": abs(fit["resistance"] / TRUE_RESISTANCE - 1.0),
        "max_scale_relative_error": max(abs(value / CAPACITY_BIAS - 1.0) for value in fit["capacity_scales"]),
    }
    save(path, payload)
    errors = fit["errors"]
    scales = ", ".join(f"{value:.4f}" for value in fit["capacity_scales"])
    return (
        f"{name} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"R {fit['resistance']:.3e}, C {scales}, невязка {fit['misfit_rms_kelvin']:.3f} К, {fit['seconds']:.0f} с"
    )


def classic_passes_zero_noise() -> bool:
    ident = json.loads((ROOT / "identifiability.json").read_text(encoding="utf-8"))
    kinds = []
    if ident["allowed"]["k_r_c"]:
        kinds.append("common")
    if ident["allowed"]["k_r_layers"]:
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
            if payload["resistance_relative_error"] > 0.05 or payload["max_scale_relative_error"] > 0.05:
                return False
    return bool(kinds)


def classic(workers: int) -> None:
    ident = json.loads((ROOT / "identifiability.json").read_text(encoding="utf-8"))
    if not ident["joint_rc_allowed"]:
        print("совместный поиск R_c и множителя C не определяется, восстановление не запускается", flush=True)
        save(ROOT / "classic_summary.json", {"ran": False, "reason": "identifiability"})
        return
    jobs = []
    for kind, key in (("common", "k_r_c"), ("layers", "k_r_layers")):
        if not ident["allowed"][key]:
            print(f"{kind}: идентифицируемость не разрешила набор", flush=True)
            continue
        for noise in ("n0", "n05"):
            for seed in SEEDS:
                jobs.append((f"{kind}_{noise}", seed))
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(classic_job, jobs):
            print(line, flush=True)
    passed = classic_passes_zero_noise()
    print("классика без шума проходит 5 %:", passed, flush=True)
    if passed:
        extra = []
        for kind, key in (("common", "k_r_c"), ("layers", "k_r_layers")):
            if ident["allowed"][key]:
                for seed in SEEDS:
                    extra.append((f"{kind}_n2", seed))
        with ProcessPoolExecutor(workers) as pool:
            for line in pool.map(classic_job, extra):
                print(line, flush=True)
    save(ROOT / "classic_summary.json", {"ran": True, "zero_noise_ok": passed})


def run_pinn(kind: str, seed: int, noise: float) -> None:
    tag = f"{kind}_n{noise:g}"
    directory = ROOT / "pinn" / tag / f"seed_{seed}"
    if (directory / "metrics.json").is_file():
        print(f"{tag} seed {seed} уже посчитан", flush=True)
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    config = TrainConfig(lbfgs_steps=200)
    data_truth = with_capacity_scale(TRUTH, CAPACITY_BIAS)
    print(f"старт {tag} seed {seed}", flush=True)
    data = synthetic_measurements(data_truth, TRUE_RESISTANCE, SENSORS_4, TIMES, noise, seed)
    layer_1, layer_2, history, trajectory, report, recovered = fit_pinn(
        data,
        TRUTH,
        config,
        seed,
        device,
        None,
        0.0,
        True,
        capacity_scales=kind,
    )
    problem = with_conductivity(data_truth, pack_coefficients(data_truth), TRUE_RESISTANCE)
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
    save(
        directory / "metrics.json",
        {"scenario": tag, "seed": seed, "config": asdict(config), "training": report, "metrics": kept},
    )
    errors = report["errors"]
    scales = ", ".join(f"{value:.4f}" for value in report["capacity_scales"])
    print(
        f"готово {tag} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"R {report['resistance']:.3e}, C {scales}, невязка {report['misfit_rms_kelvin']:.3f} К",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 12")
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
