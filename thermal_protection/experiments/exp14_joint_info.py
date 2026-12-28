"""Серия 14: снимают ли приор NASA или тыльный поток запрет совместного поиска.

    python -m thermal_protection.experiments.exp14_joint_info ident
    python -m thermal_protection.experiments.exp14_joint_info classic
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
    DATA_GRID,
    FIT_GRID,
    START_FACTOR,
    START_RESISTANCE,
    ZERO_NOISE_SIGMA,
    conductivity_errors,
    curvature_penalty,
    pack_coefficients,
    physical_conductivity,
    positivity_violation,
    start_coefficients,
    table_problem,
    unpack_coefficients,
    with_capacity_scale,
    with_conductivity,
    with_layer_capacity_scales,
)
from thermal_protection.inverse.contact_resistance import (
    PROPERTY_PRIOR,
    Grid,
    back_flux_readings,
    sensor_readings,
)
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate
from thermal_protection.inverse.conductivity import fit_pinn

ROOT = Path(__file__).resolve().parent / "E14"
SEEDS = (0, 1, 2)
SENSORS_4 = (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD)
NOISE_KELVIN = 0.5
FLUX_NOISE_FRACTION = 0.05
CURVATURE = 0.1
CAPACITY_BIAS = 1.10
TRUE_RESISTANCE = 1e-2
CAPACITY_PRIOR = PROPERTY_PRIOR["tile_c"]
TRUTH = table_problem(CHOSEN_DEGREES)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def apply_state(model, coefficients, resistance, scales, layer_scales: bool):
    scaled = with_conductivity(model, coefficients, resistance)
    if layer_scales:
        return with_layer_capacity_scales(scaled, float(scales[0]), float(scales[1]))
    return with_layer_capacity_scales(scaled, float(scales[0]), float(scales[0]))


def observations(problem, sensors, times, grid: Grid, with_flux: bool) -> np.ndarray:
    temperature = sensor_readings(problem, sensors, times, grid).reshape(-1)
    if not with_flux:
        return temperature
    return np.concatenate((temperature, back_flux_readings(problem, times, grid)))


def flux_sigma(problem, resistance: float) -> float:
    known = with_conductivity(problem, pack_coefficients(problem), resistance)
    flux = back_flux_readings(known, TIMES, Grid())
    return FLUX_NOISE_FRACTION * float(np.sqrt(np.mean(flux**2)))


def whitened_column(high: np.ndarray, low: np.ndarray, step: float, n_temperature: int, flux_noise: float) -> np.ndarray:
    delta = (high - low) / (2.0 * step)
    temperature = delta[:n_temperature] / NOISE_KELVIN
    if delta.size == n_temperature:
        return temperature
    return np.concatenate((temperature, delta[n_temperature:] / flux_noise))


def coefficient_columns(problem, resistance: float, with_flux: bool, flux_noise: float) -> np.ndarray:
    base = pack_coefficients(problem)
    n_temperature = TIMES.size * len(SENSORS_4)
    columns = []
    for index, value in enumerate(base):
        step = 0.02 * max(abs(value), 1e-6)
        plus, minus = base.copy(), base.copy()
        plus[index] += step
        minus[index] -= step
        high = observations(with_conductivity(problem, plus, resistance), SENSORS_4, TIMES, Grid(), with_flux)
        low = observations(with_conductivity(problem, minus, resistance), SENSORS_4, TIMES, Grid(), with_flux)
        columns.append(whitened_column(high, low, step, n_temperature, flux_noise))
    return np.column_stack(columns)


def resistance_column(problem, resistance: float, with_flux: bool, flux_noise: float) -> np.ndarray:
    coefficients = pack_coefficients(problem)
    n_temperature = TIMES.size * len(SENSORS_4)
    high = observations(
        with_conductivity(problem, coefficients, resistance * math.exp(0.02)),
        SENSORS_4,
        TIMES,
        Grid(),
        with_flux,
    )
    low = observations(
        with_conductivity(problem, coefficients, resistance * math.exp(-0.02)),
        SENSORS_4,
        TIMES,
        Grid(),
        with_flux,
    )
    return whitened_column(high, low, 0.02, n_temperature, flux_noise).reshape(-1, 1)


def scale_column(problem, resistance: float, tile: bool, pad: bool, with_flux: bool, flux_noise: float) -> np.ndarray:
    known = with_conductivity(problem, pack_coefficients(problem), resistance)
    n_temperature = TIMES.size * len(SENSORS_4)
    if tile and pad:
        high = with_layer_capacity_scales(known, 1.02, 1.02)
        low = with_layer_capacity_scales(known, 0.98, 0.98)
    elif tile:
        high = with_layer_capacity_scales(known, 1.02, 1.0)
        low = with_layer_capacity_scales(known, 0.98, 1.0)
    elif pad:
        high = with_layer_capacity_scales(known, 1.0, 1.02)
        low = with_layer_capacity_scales(known, 1.0, 0.98)
    else:
        raise ValueError("нужен хотя бы один слой")
    return whitened_column(
        observations(high, SENSORS_4, TIMES, Grid(), with_flux),
        observations(low, SENSORS_4, TIMES, Grid(), with_flux),
        0.02,
        n_temperature,
        flux_noise,
    ).reshape(-1, 1)


def joint_report(problem, jacobian: np.ndarray, n_extra: int, prior_c: tuple[float, ...] = ()) -> dict[str, object]:
    gram = jacobian.T @ jacobian
    prior = np.zeros_like(gram)
    if prior_c:
        extra = jacobian.shape[1] - len(prior_c)
        for offset, sigma in enumerate(prior_c):
            prior[extra + offset, extra + offset] = 1.0 / sigma**2
    covariance = np.linalg.pinv(gram + prior)
    sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    k_coeff = pack_coefficients(problem)
    n_k = k_coeff.size
    n_tile = len(problem.material_1.conductivity)
    k_relative = sigma[:n_k] / np.maximum(np.abs(k_coeff), 1e-12)
    extra = sigma[n_k:]
    singular = np.linalg.svd(jacobian, compute_uv=False)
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
    data_covariance = np.linalg.pinv(gram)
    data_sigma = np.sqrt(np.clip(np.diag(data_covariance), 0.0, None))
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
        "data_extra_relative_sigma": data_sigma[n_k:].tolist(),
        "prior_c": list(prior_c),
    }


def allowed(report: dict[str, object], use_condition: bool) -> bool:
    leading = report["max_leading_k_sigma"]
    k_rmse = report["k_relative_rmse_sigma"]
    extra_ok = report["max_extra_relative_sigma"] <= 0.20
    condition_ok = (not use_condition) or report["condition_number"] <= 1e4
    return (
        condition_ok
        and leading["tile"] <= 0.50
        and leading["pad"] <= 0.50
        and extra_ok
        and k_rmse["tile"] <= 0.05
        and k_rmse["pad"] <= 0.05
    )


def identifiability() -> None:
    resistance = TRUE_RESISTANCE
    flux_noise = flux_sigma(TRUTH, resistance)
    known = with_conductivity(TRUTH, pack_coefficients(TRUTH), resistance)
    base_t = sensor_readings(known, SENSORS_4, TIMES)
    base_q = back_flux_readings(known, TIMES)
    scale = 1.10
    scaled = with_conductivity(TRUTH, scale * pack_coefficients(TRUTH), resistance / scale)
    scaled = with_capacity_scale(scaled, scale)
    scaled_t = sensor_readings(scaled, SENSORS_4, TIMES)
    scaled_q = back_flux_readings(scaled, TIMES)

    reports = {}
    allowed_map = {}
    setups = (
        ("k_r_c_temp", False, (), True, False),
        ("k_r_c_prior", False, (CAPACITY_PRIOR,), False, False),
        ("k_r_layers_prior", False, (CAPACITY_PRIOR, CAPACITY_PRIOR), False, True),
        ("k_r_c_flux", True, (), True, False),
        ("k_r_layers_flux", True, (), True, True),
    )
    cache: dict[tuple[bool, bool], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, with_flux, prior_c, use_condition, layer_scales in setups:
        key = (with_flux, layer_scales)
        if key not in cache:
            k_jacobian = coefficient_columns(TRUTH, resistance, with_flux, flux_noise)
            r_column = resistance_column(TRUTH, resistance, with_flux, flux_noise)
            if layer_scales:
                extra = np.column_stack(
                    (
                        scale_column(TRUTH, resistance, True, False, with_flux, flux_noise),
                        scale_column(TRUTH, resistance, False, True, with_flux, flux_noise),
                    )
                )
            else:
                extra = scale_column(TRUTH, resistance, True, True, with_flux, flux_noise)
            cache[key] = (k_jacobian, r_column, extra)
        k_jacobian, r_column, extra = cache[key]
        jacobian = np.column_stack((k_jacobian, r_column, extra))
        report = joint_report(TRUTH, jacobian, extra.shape[1] + 1, prior_c)
        reports[name] = report
        allowed_map[name] = allowed(report, use_condition)
        extra_text = "/".join(f"{value:.1%}" for value in report["extra_relative_sigma"])
        print(
            f"{name}: κ {report['condition_number']:.3g} "
            f"k lead {report['max_leading_k_sigma']['tile']:.1%}/{report['max_leading_k_sigma']['pad']:.1%} "
            f"extra {extra_text} "
            f"k {report['k_relative_rmse_sigma']['tile']:.1%}/{report['k_relative_rmse_sigma']['pad']:.1%} "
            f"allowed {allowed_map[name]}",
            flush=True,
        )

    payload = {
        "noise_kelvin": NOISE_KELVIN,
        "flux_noise_w_m2": flux_noise,
        "flux_noise_fraction": FLUX_NOISE_FRACTION,
        "capacity_prior": CAPACITY_PRIOR,
        "resistance": resistance,
        "scale_invariance_temperature_max_abs_kelvin": float(np.max(np.abs(scaled_t - base_t))),
        "scale_invariance_flux_max_abs_w_m2": float(np.max(np.abs(scaled_q - base_q))),
        "scale_invariance_flux_relative": float(
            np.max(np.abs(scaled_q - base_q)) / max(float(np.max(np.abs(base_q))), 1e-12)
        ),
        "reports": reports,
        "allowed": allowed_map,
        "joint_rc_allowed": any(allowed_map[name] for name in allowed_map if name != "k_r_c_temp"),
    }
    save(ROOT / "identifiability.json", payload)
    print(
        f"масштаб: температура {payload['scale_invariance_temperature_max_abs_kelvin']:.3e} К, "
        f"поток {payload['scale_invariance_flux_relative']:.1%}",
        flush=True,
    )
    print("совместный R_c и множитель C разрешён:", payload["joint_rc_allowed"], flush=True)


def fit_joint(
    data_kelvin,
    data_flux,
    flux_noise: float,
    model,
    layer_scales: bool,
    use_flux: bool,
    use_prior: bool,
    noise_kelvin: float,
):
    started = time.perf_counter()
    sigma = noise_kelvin or ZERO_NOISE_SIGMA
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
        misfit = (sensor_readings(problem, SENSORS_4, TIMES, FIT_GRID) - data_kelvin).reshape(-1) / sigma
        pieces = [misfit]
        if use_flux:
            pieces.append((back_flux_readings(problem, TIMES, FIT_GRID) - data_flux) / flux_noise)
        if use_prior:
            pieces.append(np.log(scales) / CAPACITY_PRIOR)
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
    misfit = sensor_readings(recovered, SENSORS_4, TIMES, FIT_GRID) - data_kelvin
    tile, pad = unpack_coefficients(model, coefficients)
    flux_misfit = None
    if use_flux:
        flux_misfit = float(np.sqrt(np.mean((back_flux_readings(recovered, TIMES, FIT_GRID) - data_flux) ** 2)))
    return {
        "coefficients": {"tile": list(tile), "pad": list(pad)},
        "resistance": resistance,
        "capacity_scales": scales.tolist(),
        "misfit_rms_kelvin": float(np.sqrt(np.mean(misfit**2))),
        "flux_misfit_rms_w_m2": flux_misfit,
        "converged": bool(result.success),
        "solver_calls": calls,
        "seconds": time.perf_counter() - started,
        "positive": positivity_violation(model, coefficients) == 0.0,
        "errors": conductivity_errors(model, with_conductivity(model, coefficients, resistance)),
        "start_factor": START_FACTOR,
    }


def allowed_jobs(ident: dict) -> list[str]:
    mapping = {
        "k_r_c_prior": "prior_common",
        "k_r_layers_prior": "prior_layers",
        "k_r_c_flux": "flux_common",
        "k_r_layers_flux": "flux_layers",
    }
    return [mapping[name] for name, ok in ident["allowed"].items() if ok and name in mapping]


def classic_job(job: tuple[str, int]) -> str:
    name, seed = job
    path = ROOT / "classic" / name / f"seed_{seed}.json"
    if path.is_file():
        return f"{name} seed {seed} уже посчитан"
    kind, noise_tag = name.rsplit("_", 1)
    noise = {"n0": 0.0, "n05": 0.5, "n2": 2.0}[noise_tag]
    data_truth = with_capacity_scale(TRUTH, CAPACITY_BIAS)
    known = with_conductivity(data_truth, pack_coefficients(data_truth), TRUE_RESISTANCE)
    clean = sensor_readings(known, SENSORS_4, TIMES, DATA_GRID)
    rng = np.random.default_rng(seed)
    kelvin = clean + rng.normal(0.0, 1.0, clean.shape) * noise
    flux_clean = back_flux_readings(known, TIMES, DATA_GRID)
    flux_noise = FLUX_NOISE_FRACTION * float(np.sqrt(np.mean(flux_clean**2)))
    use_flux = kind.startswith("flux")
    flux = flux_clean + (rng.normal(0.0, 1.0, flux_clean.shape) * flux_noise if use_flux else 0.0)
    fit = fit_joint(
        kelvin,
        flux,
        flux_noise,
        TRUTH,
        layer_scales=kind.endswith("layers"),
        use_flux=use_flux,
        use_prior=kind.startswith("prior"),
        noise_kelvin=noise,
    )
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


def classic_passes_zero_noise(kinds: list[str]) -> bool:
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
    kinds = allowed_jobs(ident)
    if not kinds:
        print("совместный поиск R_c и множителя C не определяется, восстановление не запускается", flush=True)
        save(ROOT / "classic_summary.json", {"ran": False, "reason": "identifiability"})
        return
    jobs = [(f"{kind}_{noise}", seed) for kind in kinds for noise in ("n0", "n05") for seed in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(classic_job, jobs):
            print(line, flush=True)
    passed = classic_passes_zero_noise(kinds)
    print("классика без шума проходит 5 %:", passed, flush=True)
    if passed:
        extra = [(f"{kind}_n2", seed) for kind in kinds for seed in SEEDS]
        with ProcessPoolExecutor(workers) as pool:
            for line in pool.map(classic_job, extra):
                print(line, flush=True)
    save(ROOT / "classic_summary.json", {"ran": True, "kinds": kinds, "zero_noise_ok": passed})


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
    known = with_conductivity(data_truth, pack_coefficients(data_truth), TRUE_RESISTANCE)
    clean = sensor_readings(known, SENSORS_4, TIMES, DATA_GRID)
    rng = np.random.default_rng(seed)
    kelvin = clean + rng.normal(0.0, 1.0, clean.shape) * noise
    from thermal_protection.inverse.conductivity import Measurements
    from thermal_protection.inverse.contact_resistance import back_flux_readings

    data = Measurements(SENSORS_4, TIMES, kelvin, noise)
    flux_clean = back_flux_readings(known, TIMES, DATA_GRID)
    flux_noise = FLUX_NOISE_FRACTION * float(np.sqrt(np.mean(flux_clean**2)))
    use_flux = kind.startswith("flux")
    flux = flux_clean + (rng.normal(0.0, 1.0, flux_clean.shape) * flux_noise if use_flux else 0.0)
    layer_1, layer_2, history, trajectory, report, recovered = fit_pinn(
        data,
        TRUTH,
        config,
        seed,
        device,
        None,
        0.0,
        True,
        capacity_scales="layers" if kind.endswith("layers") else "common",
        back_flux=flux if use_flux else None,
        flux_noise=flux_noise if use_flux else None,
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
    flux_text = (
        f", поток {report['flux_misfit_rms_w_m2']:.1f} Вт/м²" if report.get("flux_misfit_rms_w_m2") is not None else ""
    )
    print(
        f"готово {tag} seed {seed}: k {errors['tile_rmse']:.2%}/{errors['pad_rmse']:.2%}, "
        f"R {report['resistance']:.3e}, C {scales}, невязка {report['misfit_rms_kelvin']:.3f} К{flux_text}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 14")
    parser.add_argument("phase", choices=("ident", "classic", "pinn"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--kind", default="flux_common")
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
