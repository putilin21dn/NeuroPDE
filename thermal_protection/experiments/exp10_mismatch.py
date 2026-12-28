"""Серия 10: модельная ошибка ``k(T)`` и неточная ``C(T)``.

    python -m thermal_protection.experiments.exp10_mismatch ident
    python -m thermal_protection.experiments.exp10_mismatch classic
    python -m thermal_protection.experiments.exp10_mismatch pinn --case mismatch --seed 0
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
from thermal_protection.experiments.exp8_identifiability import linear_report
from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    TABLE_DEGREES,
    capacity_sensitivities,
    coefficient_sensitivities,
    conductivity_errors,
    fit_finite_volume,
    fit_pinn,
    pack_capacity,
    pack_coefficients,
    physical_conductivity,
    scaled_readings,
    synthetic_measurements,
    table_problem,
    with_capacity_scale,
    with_conductivity,
)
from thermal_protection.inverse.contact_resistance import Grid, sensor_readings
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate

ROOT = Path(__file__).resolve().parent / "E10"
SEEDS = (0, 1, 2)
SENSORS_2 = (NEAR_TILE, MID_PAD)
SENSORS_4 = (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD)
CURVATURE = 0.1
CAPACITY_BIAS = 1.10
NOISE_KELVIN = 0.5
TRUTH = table_problem(CHOSEN_DEGREES)
TRUTH_TABLE = table_problem(TABLE_DEGREES)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def curve_rmse(truth, estimate) -> dict[str, float]:
    return conductivity_errors(truth, estimate)


def irreducible_model_error() -> dict[str, float]:
    report = {}
    for layer, source, reduced in (
        ("tile", TRUTH_TABLE.material_1, TRUTH.material_1),
        ("pad", TRUTH_TABLE.material_2, TRUTH.material_2),
    ):
        kelvin = np.arange(300.0, 1300.1, 10.0) if layer == "tile" else np.arange(300.0, 457.1, 1.0)
        target = physical_conductivity(TRUTH_TABLE, source, kelvin)
        predicted = physical_conductivity(TRUTH, reduced, kelvin)
        relative = predicted / target - 1.0
        report[f"{layer}_rmse"] = float(np.sqrt(np.mean(relative**2)))
        report[f"{layer}_max"] = float(np.max(np.abs(relative)))
    return report


def joint_kc_report(problem, jacobian: np.ndarray, noise: float) -> dict[str, object]:
    scaled = jacobian / noise
    gram = scaled.T @ scaled
    covariance = np.linalg.pinv(gram)
    sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    k_coeff = pack_coefficients(problem)
    c_coeff = pack_capacity(problem)
    n_k = k_coeff.size
    n_tile_k = len(problem.material_1.conductivity)
    n_tile_c = len(problem.material_1.capacity)
    k_relative = sigma[:n_k] / np.maximum(np.abs(k_coeff), 1e-12)
    c_relative = sigma[n_k:] / np.maximum(np.abs(c_coeff), 1e-12)
    singular = np.linalg.svd(scaled, compute_uv=False)
    k_sigma = {}
    k_covariance = covariance[:n_k, :n_k]
    for layer, material, index in (
        ("tile", problem.material_1, slice(0, n_tile_k)),
        ("pad", problem.material_2, slice(n_tile_k, n_k)),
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
        "k_relative_sigma": k_relative.tolist(),
        "c_relative_sigma": c_relative.tolist(),
        "max_leading_k_sigma": {
            "tile": float(k_relative[n_tile_k - 1]),
            "pad": float(k_relative[-1]),
        },
        "max_leading_c_sigma": {
            "tile": float(c_relative[n_tile_c - 1]),
            "pad": float(c_relative[-1]),
        },
        "k_relative_rmse_sigma": k_sigma,
    }


def joint_allowed(report: dict[str, object]) -> bool:
    leading_k = report["max_leading_k_sigma"]
    leading_c = report["max_leading_c_sigma"]
    k_rmse = report["k_relative_rmse_sigma"]
    return (
        report["condition_number"] <= 1e4
        and leading_k["tile"] <= 0.50
        and leading_k["pad"] <= 0.50
        and leading_c["tile"] <= 0.50
        and leading_c["pad"] <= 0.50
        and k_rmse["tile"] <= 0.05
        and k_rmse["pad"] <= 0.05
    )


def identifiability() -> None:
    rows = []
    for resistance in (0.0, 1e-2):
        k_jacobian = coefficient_sensitivities(TRUTH, resistance, SENSORS_4, TIMES, Grid())
        c_jacobian = capacity_sensitivities(TRUTH, resistance, SENSORS_4, TIMES, Grid())
        joint = np.column_stack((k_jacobian, c_jacobian))
        k_only = linear_report(TRUTH, k_jacobian, NOISE_KELVIN)
        report = joint_kc_report(TRUTH, joint, NOISE_KELVIN)
        row = {
            "resistance": resistance,
            "k_only": {
                "condition_number": k_only["condition_number"],
                "leading": k_only["max_leading_relative_sigma"],
                "k_relative_rmse_sigma": k_only["k_relative_rmse_sigma"],
            },
            "joint_k_c": report,
            "joint_allowed": joint_allowed(report),
        }
        rows.append(row)
        print(
            f"R={resistance:.0e} joint κ {report['condition_number']:.3g} "
            f"k lead {report['max_leading_k_sigma']['tile']:.1%}/{report['max_leading_k_sigma']['pad']:.1%} "
            f"C lead {report['max_leading_c_sigma']['tile']:.1%}/{report['max_leading_c_sigma']['pad']:.1%} "
            f"k {report['k_relative_rmse_sigma']['tile']:.1%}/{report['k_relative_rmse_sigma']['pad']:.1%} "
            f"allowed {row['joint_allowed']}",
            flush=True,
        )

    scale = 1.1
    base = sensor_readings(with_conductivity(TRUTH, pack_coefficients(TRUTH), 0.0), SENSORS_4, TIMES)
    only_k = scaled_readings(TRUTH, 0.0, SENSORS_4, TIMES, conductivity_scale=scale, capacity_scale=1.0)
    only_c = sensor_readings(with_capacity_scale(with_conductivity(TRUTH, pack_coefficients(TRUTH), 0.0), scale), SENSORS_4, TIMES)
    both = scaled_readings(TRUTH, 0.0, SENSORS_4, TIMES, conductivity_scale=scale, capacity_scale=scale)
    table_readings = sensor_readings(
        with_conductivity(TRUTH_TABLE, pack_coefficients(TRUTH_TABLE), 0.0), SENSORS_4, TIMES
    )
    chosen_readings = sensor_readings(with_conductivity(TRUTH, pack_coefficients(TRUTH), 0.0), SENSORS_4, TIMES)
    biased_readings = sensor_readings(
        with_capacity_scale(with_conductivity(TRUTH, pack_coefficients(TRUTH), 0.0), CAPACITY_BIAS),
        SENSORS_4,
        TIMES,
    )
    payload = {
        "noise_kelvin": NOISE_KELVIN,
        "capacity_bias": CAPACITY_BIAS,
        "irreducible_model_error": irreducible_model_error(),
        "scale": {
            "k_only_max_abs_kelvin": float(np.max(np.abs(only_k - base))),
            "c_only_max_abs_kelvin": float(np.max(np.abs(only_c - base))),
            "k_and_c_max_abs_kelvin": float(np.max(np.abs(both - base))),
        },
        "table_vs_chosen_max_abs_kelvin": float(np.max(np.abs(table_readings - chosen_readings))),
        "capacity_bias_max_abs_kelvin": float(np.max(np.abs(biased_readings - chosen_readings))),
        "joint_allowed": all(row["joint_allowed"] for row in rows),
        "rows": rows,
    }
    save(ROOT / "identifiability.json", payload)
    print("модельная ошибка k:", json.dumps(payload["irreducible_model_error"], ensure_ascii=False), flush=True)
    print(
        f"табличные степени меняют датчики на {payload['table_vs_chosen_max_abs_kelvin']:.3f} К, "
        f"C×{CAPACITY_BIAS:.2f} — на {payload['capacity_bias_max_abs_kelvin']:.3f} К",
        flush=True,
    )
    print("совместный k и C разрешён:", payload["joint_allowed"], flush=True)


def recovered_problem(model, fit: dict) -> object:
    coefficients = np.concatenate((fit["coefficients"]["tile"], fit["coefficients"]["pad"]))
    return with_conductivity(model, coefficients, float(fit["resistance"]))


def classic_job(job: tuple[str, int]) -> str:
    name, seed = job
    path = ROOT / "classic" / name / f"seed_{seed}.json"
    if path.is_file():
        return f"{name} seed {seed} уже посчитан"
    kind, layout, resistance_tag, noise_tag = name.split("_")
    resistance = 0.0 if resistance_tag == "R0" else 1e-2
    noise = {"n0": 0.0, "n05": 0.5, "n2": 2.0}[noise_tag]
    sensors = SENSORS_4 if layout == "s4" else SENSORS_2
    if kind == "mismatch":
        data_truth = TRUTH_TABLE
        model = TRUTH
    elif kind == "capacity":
        data_truth = with_capacity_scale(TRUTH, CAPACITY_BIAS)
        model = TRUTH
    else:
        raise ValueError(name)
    data = synthetic_measurements(data_truth, resistance, sensors, TIMES, noise, seed)
    fit = fit_finite_volume(data, model, resistance, CURVATURE)
    recovered = recovered_problem(model, fit)
    errors = curve_rmse(data_truth if kind == "mismatch" else TRUTH, recovered)
    payload = {
        "scenario": name,
        "seed": seed,
        "fit": fit,
        "errors_against_data_k": errors,
        "irreducible_model_error": irreducible_model_error() if kind == "mismatch" else None,
    }
    save(path, payload)
    return (
        f"{name} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"невязка {fit['misfit_rms_kelvin']:.3f} К, {fit['seconds']:.0f} с"
    )


def mismatch_passes_zero_noise() -> bool:
    for resistance in ("R0", "R1e2"):
        for seed in SEEDS:
            path = ROOT / "classic" / f"mismatch_s4_{resistance}_n0" / f"seed_{seed}.json"
            if not path.is_file():
                return False
            errors = json.loads(path.read_text(encoding="utf-8"))["errors_against_data_k"]
            if errors["tile_rmse"] > 0.05 or errors["pad_rmse"] > 0.05:
                return False
    return True


def classic(workers: int) -> None:
    ident = json.loads((ROOT / "identifiability.json").read_text(encoding="utf-8"))
    jobs = [("mismatch_s2_R0_n0", 0)]
    for kind in ("mismatch", "capacity"):
        for resistance in ("R0", "R1e2"):
            for noise in ("n0", "n05"):
                for seed in SEEDS:
                    jobs.append((f"{kind}_s4_{resistance}_{noise}", seed))
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(classic_job, jobs):
            print(line, flush=True)

    passed = mismatch_passes_zero_noise()
    print("классика без шума на чужой k проходит 5 %:", passed, flush=True)
    extra = []
    if passed:
        for kind in ("mismatch", "capacity"):
            for resistance in ("R0", "R1e2"):
                for seed in SEEDS:
                    extra.append((f"{kind}_s4_{resistance}_n2", seed))
    if ident["joint_allowed"]:
        print("совместный k и C разрешён идентифицируемостью, но подбор C в этом скрипте ещё не реализован", flush=True)
    if extra:
        with ProcessPoolExecutor(workers) as pool:
            for line in pool.map(classic_job, extra):
                print(line, flush=True)
    save(
        ROOT / "classic_summary.json",
        {"mismatch_zero_noise_ok": passed, "joint_allowed": ident["joint_allowed"]},
    )


def run_pinn(case: str, seed: int, noise: float, resistance: float) -> None:
    tag = f"{case}_s4_R{resistance:.0e}_n{noise:g}"
    directory = ROOT / "pinn" / tag / f"seed_{seed}"
    if (directory / "metrics.json").is_file():
        print(f"{tag} seed {seed} уже посчитан", flush=True)
        return
    if case == "mismatch":
        data_truth = TRUTH_TABLE
    elif case == "capacity":
        data_truth = with_capacity_scale(TRUTH, CAPACITY_BIAS)
    else:
        raise ValueError(case)
    model = TRUTH
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    config = TrainConfig(lbfgs_steps=200)
    print(f"старт {tag} seed {seed}", flush=True)
    data = synthetic_measurements(data_truth, resistance, SENSORS_4, TIMES, noise, seed)
    layer_1, layer_2, history, trajectory, report, recovered = fit_pinn(
        data,
        model,
        config,
        seed,
        device,
        resistance,
        0.0,
    )
    errors = curve_rmse(data_truth if case == "mismatch" else TRUTH, recovered)
    problem = with_conductivity(data_truth, pack_coefficients(data_truth), resistance)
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
        {
            "scenario": tag,
            "seed": seed,
            "config": asdict(config),
            "training": report,
            "errors_against_data_k": errors,
            "metrics": kept,
        },
    )
    print(
        f"готово {tag} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"невязка {report['misfit_rms_kelvin']:.3f} К",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 10")
    parser.add_argument("phase", choices=("ident", "classic", "pinn"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case", choices=("mismatch", "capacity"), default="mismatch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--resistance", type=float, default=0.0)
    arguments = parser.parse_args()
    if arguments.phase == "ident":
        identifiability()
    elif arguments.phase == "classic":
        classic(arguments.workers)
    else:
        run_pinn(arguments.case, arguments.seed, arguments.noise, arguments.resistance)


if __name__ == "__main__":
    main()
