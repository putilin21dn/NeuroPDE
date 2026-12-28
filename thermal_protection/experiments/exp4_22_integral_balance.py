"""E4.22. Интегральный баланс слоя 1 на сохранённых моделях.

Обучения нет. Checkpoint, lambda, архитектура и FD-эталон не изменяются.
Новые файлы пишутся только в experiments/E4.22.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from thermal_protection.evaluation.residual_localization import (
    distance_bin_index,
    layer_balance_rows,
)
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import harmonic_face_conductivity
from thermal_protection.training.local_physics import state_fingerprint

PAIRS = (
    {"seed": 2, "old_experiment": "E4.19", "new_experiment": "E4.19", "role": "primary"},
    {"seed": 4, "old_experiment": "E4.19", "new_experiment": "E4.19", "role": "primary"},
    {"seed": 3, "old_experiment": "E4.19", "new_experiment": "E4.19", "role": "contrast"},
    {"seed": 7, "old_experiment": "E4.15", "new_experiment": "E4.17", "role": "separate"},
)
LATE_WINDOWS = tuple((round(0.01 * index, 2), round(0.01 * (index + 1), 2)) for index in range(1, 10))
BANDS = ("X1", "X2", "X3", "X4", "X5")
SOURCE_FILES = (
    "evaluation/residual_localization.py",
    "losses/conservative.py",
    "losses/transient_two_layer.py",
    "solvers/finite_difference.py",
    "numerics/quadrature.py",
    "physics/derivatives.py",
    "physics/materials.py",
    "physics/multilayer.py",
)
SCHEME_RMSE_LIMIT = 1e-8
W5_RMSE_GAP_LIMIT = 1e-6
FORMULA_ATOL = 1e-5
GAUSS_ORDER = 8
BATCH = 65536


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _artifact() -> Path:
    return _package_root() / "experiments" / "E4.22"


def _fd_path() -> Path:
    return _package_root() / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _jsonify(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in keys})


def _cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return "" if not math.isfinite(number) else f"{number:.16g}"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def _disable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _checkpoint(experiment: str, seed: int, level: str) -> Path:
    base = _package_root() / "experiments" / experiment / "seeds" / f"seed_{seed}"
    if experiment == "E4.19":
        return base / level / "checkpoint.pt"
    return base / "checkpoint.pt"


def _tag(experiment: str, seed: int, level: str) -> str:
    return f"{experiment}_seed_{seed}_{level}"


def _models() -> list[dict]:
    rows = []
    for pair in PAIRS:
        for level, experiment in (("old", pair["old_experiment"]), ("new", pair["new_experiment"])):
            path = _checkpoint(experiment, int(pair["seed"]), level)
            train_path = path.with_name("train.json")
            train = _read_json(train_path)
            rows.append(
                {
                    "seed": int(pair["seed"]),
                    "level": level,
                    "role": pair["role"],
                    "experiment": experiment,
                    "lambda_local": float(train["coefficients"]["lambda_local"]),
                    "checkpoint": path,
                    "train": train_path,
                    "tag": _tag(experiment, int(pair["seed"]), level),
                    "config": path.parents[3] / "config" / "experiment_config.json"
                    if experiment == "E4.19"
                    else path.parents[2] / "config" / "experiment_config.json",
                }
            )
    return rows


def _materials(problem: TwoLayerTransient) -> tuple[ConstantMaterial, ConstantMaterial]:
    return (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )


def _finite(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _summary(values: np.ndarray) -> dict[str, float]:
    array = _finite(values)
    if array.size == 0:
        return {"count": 0.0, "mean_signed": math.nan, "mean_abs": math.nan, "rmse": math.nan, "p95_abs": math.nan, "max_abs": math.nan}
    return {
        "count": float(array.size),
        "mean_signed": float(np.mean(array)),
        "mean_abs": float(np.mean(np.abs(array))),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "p95_abs": float(np.percentile(np.abs(array), 95)),
        "max_abs": float(np.max(np.abs(array))),
    }


def _backward(values: np.ndarray, dt: float) -> np.ndarray:
    rate = np.full(values.shape, np.nan, dtype=np.float64)
    rate[1:] = (values[1:] - values[:-1]) / dt
    return rate


def _central(values: np.ndarray, dt: float) -> np.ndarray:
    rate = np.full(values.shape, np.nan, dtype=np.float64)
    rate[1:-1] = (values[2:] - values[:-2]) / (2.0 * dt)
    return rate


def _trap(values: np.ndarray, dt: float, start: int, stop: int) -> float:
    segment = np.asarray(values[start : stop + 1], dtype=np.float64)
    if segment.size < 2 or not np.all(np.isfinite(segment)):
        return math.nan
    return float(np.trapezoid(segment, dx=dt))


def _right(values: np.ndarray, dt: float, start: int, stop: int) -> float:
    segment = np.asarray(values[start + 1 : stop + 1], dtype=np.float64)
    if segment.size == 0 or not np.all(np.isfinite(segment)):
        return math.nan
    return float(np.sum(segment) * dt)


def _integrate(values: np.ndarray, dt: float, start: int, stop: int, method: str) -> float:
    if method == "trapezoid":
        return _trap(values, dt, start, stop)
    if method == "right_riemann":
        return _right(values, dt, start, stop)
    raise ValueError(method)


def _index_at(time: np.ndarray, moment: float) -> int:
    index = int(np.searchsorted(time, moment, side="left"))
    if index >= time.size or abs(float(time[index]) - moment) > 1e-12:
        raise RuntimeError(f"момент {moment} не лежит на сетке FD")
    return index


def _window_indices(time: np.ndarray, start: float, stop: float, right_closed: bool) -> np.ndarray:
    if right_closed:
        return np.flatnonzero((time >= start - 1e-15) & (time <= stop + 1e-15))
    return np.flatnonzero((time >= start - 1e-15) & (time < stop - 1e-15))


def _field_block(
    model: torch.nn.Module,
    material: ConstantMaterial,
    x: np.ndarray,
    time: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Температура, ρ c T_t и потоковая невязка. Формула совпадает с layer_residual."""
    model.eval()
    temperature = np.empty((time.size, x.size), dtype=np.float64)
    rate = np.empty_like(temperature)
    residual = np.empty_like(temperature)
    rows = max(1, BATCH // max(int(x.size), 1))
    for start in range(0, time.size, rows):
        stop = min(start + rows, time.size)
        mesh_t, mesh_x = np.meshgrid(time[start:stop], x, indexing="ij")
        flat_x = torch.tensor(mesh_x.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)
        flat_t = torch.tensor(mesh_t.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)
        values = model(flat_x, flat_t)
        values_t = partial(values, flat_t)
        values_x = partial(values, flat_x)
        flux = material.thermal_conductivity(values) * values_x
        divergence = partial(flux, flat_x)
        capacity = material.volumetric_heat_capacity(values)
        rate_values = capacity * values_t
        residual_values = rate_values - divergence
        shape = (stop - start, x.size)
        temperature[start:stop] = values.detach().cpu().numpy().reshape(shape)
        rate[start:stop] = rate_values.detach().cpu().numpy().reshape(shape)
        residual[start:stop] = residual_values.detach().cpu().numpy().reshape(shape)
        del values, values_t, values_x, flux, divergence, capacity, rate_values, residual_values, flat_x, flat_t
    return temperature, rate, residual


def _boundary_flux(
    model: torch.nn.Module,
    material: ConstantMaterial,
    x_value: float,
    time: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = torch.full((time.size, 1), float(x_value), dtype=torch.float32, device=device, requires_grad=True)
    t = torch.tensor(time.reshape(-1, 1), dtype=torch.float32, device=device)
    values = model(x, t)
    flux = material.thermal_conductivity(values) * partial(values, x)
    return flux.detach().cpu().numpy().reshape(-1), values.detach().cpu().numpy().reshape(-1)


def _gauss_nodes(length: float) -> tuple[np.ndarray, np.ndarray, float]:
    nodes, weights = np.polynomial.legendre.leggauss(GAUSS_ORDER)
    coordinates = 0.5 * length + 0.5 * length * nodes
    scale = 0.5 * length
    return coordinates.astype(np.float64), weights.astype(np.float64), float(scale)


def _integrate_gauss(values: np.ndarray, weights: np.ndarray, scale: float) -> np.ndarray:
    return scale * (values * weights.reshape(1, -1)).sum(axis=1)


def _load_fd(problem: TwoLayerTransient) -> dict[str, np.ndarray | float]:
    data = np.load(_fd_path())
    x = np.asarray(data["x"], dtype=np.float64)
    t = np.asarray(data["t"], dtype=np.float64)
    temperature = np.asarray(data["temperature"], dtype=np.float64)
    if x.shape != (800,) or t.shape != (4001,) or temperature.shape != (4001, 800):
        raise RuntimeError(f"FD shape {x.shape} x {t.shape}, temperature {temperature.shape}")
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    if abs(dx - 1.0 / 800.0) > 1e-15 or abs(dt - 2.5e-5) > 1e-15:
        raise RuntimeError(f"шаги FD dx={dx}, dt={dt}")
    if abs(float(x[0]) - 0.5 * dx) > 1e-12 or abs(float(t[-1]) - problem.t_final) > 1e-12:
        raise RuntimeError("оси FD не совпали с постановкой")
    if np.max(np.abs(np.diff(x) - dx)) > 1e-12 or np.max(np.abs(np.diff(t) - dt)) > 1e-12:
        raise RuntimeError("сетка FD не равномерна")
    left = x < problem.interface
    right = x > problem.interface
    if int(np.count_nonzero(left)) != 400 or int(np.count_nonzero(right)) != 400:
        raise RuntimeError("интерфейс не делит 800 ячеек пополам")
    if np.any(np.abs(x - problem.interface) <= 1e-12):
        raise RuntimeError("центр ячейки попал на интерфейс")
    n_left = 400
    k_face = float(harmonic_face_conductivity(problem.conductivity_1, problem.conductivity_2, 0.5 * dx, 0.5 * dx))
    q_interface = k_face * (temperature[:, n_left] - temperature[:, n_left - 1]) / dx
    stored_interface = np.asarray(data["interface_flux"], dtype=np.float64)
    q0 = 2.0 * problem.conductivity_1 * (temperature[:, 0] - problem.temperature_left) / dx
    q_right = 2.0 * problem.conductivity_2 * (problem.temperature_right - temperature[:, -1]) / dx
    capacity = problem.density_1 * problem.specific_heat_1
    if abs(capacity - problem.density_2 * problem.specific_heat_2) > 0.0:
        raise RuntimeError("слои имеют разную объёмную теплоёмкость, сумма энергии это не учитывает одной константой")
    energy = temperature.sum(axis=1) * dx * capacity
    energy_1 = temperature[:, left].sum(axis=1) * dx * capacity
    stored_energy = np.asarray(data["energy"], dtype=np.float64)
    stored_from_flux = np.asarray(data["energy_from_flux"], dtype=np.float64)
    stored_error = np.asarray(data["energy_balance_error"], dtype=np.float64)
    reconstructed = np.empty_like(energy)
    reconstructed[0] = energy[0]
    reconstructed[1:] = energy[0] + np.cumsum(dt * (q_right[1:] - q0[1:]))
    layer_increment = dt * (q_interface[1:] - q0[1:])
    layer_from_flux = np.empty_like(energy_1)
    layer_from_flux[0] = energy_1[0]
    layer_from_flux[1:] = energy_1[0] + np.cumsum(layer_increment)
    scheme = _backward(energy_1, dt) - q_interface + q0
    initial_gap = float(np.max(np.abs(temperature[0] - problem.initial_numpy(x))))
    exact_layer = (1.0 - math.cos(math.pi * problem.interface)) / math.pi
    return {
        "x": x,
        "t": t,
        "temperature": temperature,
        "dx": dx,
        "dt": dt,
        "left": left,
        "k_face": k_face,
        "q_interface": q_interface,
        "q_interface_stored": stored_interface,
        "q0": q0,
        "q_right": q_right,
        "energy": energy,
        "energy_1": energy_1,
        "stored_energy": stored_energy,
        "stored_from_flux": stored_from_flux,
        "stored_error": stored_error,
        "reconstructed_global": reconstructed,
        "layer_from_flux": layer_from_flux,
        "scheme_residual": scheme,
        "initial_gap": initial_gap,
        "exact_layer_integral": exact_layer,
        "midpoint_initial_gap": float(energy_1[0] / capacity - exact_layer),
        "interface_flux_gap": float(np.max(np.abs(q_interface - stored_interface))),
        "global_energy_gap": float(np.max(np.abs(energy - stored_energy))),
        "global_flux_reconstruction_gap": float(np.max(np.abs(reconstructed - stored_from_flux))),
        "stored_balance_max": float(np.max(np.abs(stored_error))),
        "layer_scheme_rmse": float(np.sqrt(np.mean(np.square(scheme[1:])))),
        "layer_scheme_max": float(np.max(np.abs(scheme[1:]))),
        "central_minus_scheme_rmse": float(
            np.sqrt(np.mean(np.square(_central(energy_1, dt)[1:-1] - (q_interface - q0)[1:-1])))
        ),
    }


def _formula_check(model, material: ConstantMaterial, x: np.ndarray, time: np.ndarray, device: torch.device) -> dict[str, float]:
    rng = np.random.default_rng(422)
    pick_t = time[rng.choice(time.size, size=128, replace=False)]
    pick_x = x[rng.choice(x.size, size=128, replace=False)]
    flat_x = torch.tensor(pick_x.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)
    flat_t = torch.tensor(pick_t.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True)
    values = model(flat_x, flat_t)
    values_t = partial(values, flat_t)
    values_x = partial(values, flat_x)
    flux = material.thermal_conductivity(values) * values_x
    divergence = partial(flux, flat_x)
    curvature = partial(values_x, flat_x)
    capacity = material.volumetric_heat_capacity(values)
    manual = capacity * values_t - divergence
    reference = layer_residual(model, flat_x, flat_t, material)
    constant_k = material.conductivity * curvature
    return {
        "residual_vs_layer_residual": float((manual - reference).detach().abs().max()),
        "divergence_vs_k_Txx": float((divergence - constant_k).detach().abs().max()),
        "samples": 128.0,
    }


def _spot_saved(tag: str, x_full: np.ndarray, left: np.ndarray, temperature: np.ndarray, rate: np.ndarray, residual: np.ndarray, fd_temperature: np.ndarray) -> dict[str, float]:
    path = _package_root() / "experiments" / "E4.21" / "evaluation" / "arrays" / f"{tag}.npz"
    if not path.is_file():
        return {"available": 0.0}
    stored = np.load(path)
    columns = np.flatnonzero(left)
    rng = np.random.default_rng(422)
    ti = rng.integers(0, temperature.shape[0], size=4096)
    xi = rng.integers(0, temperature.shape[1], size=4096)
    saved_residual = np.asarray(stored["residual"], dtype=np.float64)[ti, columns[xi]]
    saved_rate = np.asarray(stored["A"], dtype=np.float64)[ti, columns[xi]]
    saved_error = np.asarray(stored["error"], dtype=np.float64)[ti, columns[xi]]
    fresh_error = temperature[ti, xi] - fd_temperature[ti, xi]
    return {
        "available": 1.0,
        "residual_max_abs": float(np.max(np.abs(residual[ti, xi] - saved_residual))),
        "rate_max_abs": float(np.max(np.abs(rate[ti, xi] - saved_rate))),
        "error_max_abs": float(np.max(np.abs(fresh_error - saved_error))),
        "x_gap": float(np.max(np.abs(np.asarray(stored["x"], dtype=np.float64) - x_full))),
        "t_gap": float(np.max(np.abs(np.asarray(stored["t"], dtype=np.float64) - np.linspace(0.0, 0.1, temperature.shape[0])))),
    }


def _published_w5(tag: str) -> float | None:
    path = _package_root() / "experiments" / "E4.21" / "evaluation" / "models" / f"{tag}.json"
    if not path.is_file():
        return None
    payload = _read_json(path)
    for row in payload.get("field_rows", []):
        if row.get("layer") == "layer_1" and row.get("window") == "W5" and row.get("band") == "all":
            return float(row["rmse"])
    return None


def _evaluate_model(spec: dict, problem: TwoLayerTransient, fd: dict, device: torch.device) -> dict:
    material_1, material_2 = _materials(problem)
    sha_before = _sha256(spec["checkpoint"])
    state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
    model_1, model_2 = _fresh_pair(problem, device, state)
    model_1.eval()
    model_2.eval()
    fingerprint = state_fingerprint(model_1.state_dict()) + ":" + state_fingerprint(model_2.state_dict())
    snap_1 = {key: value.detach().cpu().clone() for key, value in model_1.state_dict().items()}
    snap_2 = {key: value.detach().cpu().clone() for key, value in model_2.state_dict().items()}
    x = np.asarray(fd["x"])
    t = np.asarray(fd["t"])
    left = np.asarray(fd["left"])
    x1 = x[left]
    dx = float(fd["dx"])
    temperature, rate, residual = _field_block(model_1, material_1, x1, t, device)
    gauss_x, gauss_w, gauss_scale = _gauss_nodes(problem.interface - problem.x_left)
    g_temperature, g_rate, g_residual = _field_block(model_1, material_1, gauss_x, t, device)
    q0, t0 = _boundary_flux(model_1, material_1, problem.x_left, t, device)
    q_xi_1, t_xi_1 = _boundary_flux(model_1, material_1, problem.interface, t, device)
    q_xi_2, t_xi_2 = _boundary_flux(model_2, material_2, problem.interface, t, device)
    fd_temperature = np.asarray(fd["temperature"])[:, left]
    error = temperature - fd_temperature
    band_id = distance_bin_index(np.abs(x1 - problem.interface))
    band_count = np.array([float(np.count_nonzero(band_id == index)) for index in range(5)], dtype=np.float64)
    if float(band_count.sum()) != float(x1.size):
        raise RuntimeError(f"{spec['tag']}: полосы не покрывают слой 1")
    band_e = np.column_stack([error[:, band_id == index].sum(axis=1) * dx for index in range(5)])
    band_temperature = np.column_stack([temperature[:, band_id == index].sum(axis=1) * dx for index in range(5)])
    band_residual = np.column_stack([residual[:, band_id == index].sum(axis=1) * dx for index in range(5)])
    band_sse = np.column_stack([np.sum(np.square(error[:, band_id == index]), axis=1) for index in range(5)])
    energy = temperature.sum(axis=1) * dx
    if float(np.max(np.abs(energy - band_temperature.sum(axis=1)))) > 1e-9:
        raise RuntimeError(f"{spec['tag']}: сумма полос не равна интегралу слоя")
    series = {
        "t": t,
        "E_mid": energy,
        "E_gauss": _integrate_gauss(g_temperature, gauss_w, gauss_scale),
        "R_mid": residual.sum(axis=1) * dx,
        "R_gauss": _integrate_gauss(g_residual, gauss_w, gauss_scale),
        "Edot_mid": rate.sum(axis=1) * dx,
        "Edot_gauss": _integrate_gauss(g_rate, gauss_w, gauss_scale),
        "q0": q0,
        "q_xi_1": q_xi_1,
        "q_xi_2": q_xi_2,
        "T0": t0,
        "T_xi_1": t_xi_1,
        "T_xi_2": t_xi_2,
        "rmse_temperature": np.sqrt(np.mean(np.square(error), axis=1)),
        "mean_signed_temperature": np.mean(error, axis=1),
        "rmse_residual": np.sqrt(np.mean(np.square(residual), axis=1)),
        "band_temperature": band_temperature,
        "band_error": band_e,
        "band_residual": band_residual,
        "band_sse": band_sse,
        "band_count": band_count,
    }
    if float(np.max(np.abs(series["R_mid"] - band_residual.sum(axis=1)))) > 1e-8:
        raise RuntimeError(f"{spec['tag']}: интеграл невязки по полосам не сошёлся")
    parameter_gap = 0.0
    for key, value in snap_1.items():
        parameter_gap = max(parameter_gap, float((value - model_1.state_dict()[key].detach().cpu()).abs().max()))
    for key, value in snap_2.items():
        parameter_gap = max(parameter_gap, float((value - model_2.state_dict()[key].detach().cpu()).abs().max()))
    fingerprint_after = state_fingerprint(model_1.state_dict()) + ":" + state_fingerprint(model_2.state_dict())
    sha_after = _sha256(spec["checkpoint"])
    if sha_after != sha_before or parameter_gap != 0.0 or fingerprint_after != fingerprint:
        raise RuntimeError(f"{spec['tag']}: оценка изменила модель или файл")
    spot = _spot_saved(spec["tag"], x, left, temperature, rate, residual, fd_temperature)
    published = _published_w5(spec["tag"])
    mask = (t >= 0.01) & (t <= 0.1)
    w5 = float(np.sqrt(np.mean(np.square(error[mask]))))
    if published is not None and abs(w5 - published) > W5_RMSE_GAP_LIMIT:
        raise RuntimeError(f"{spec['tag']}: RMSE W5 {w5:.6e} против E4.21 {published:.6e}")
    energy_rows = layer_balance_rows(model_1, model_2, problem, device, order=GAUSS_ORDER)
    array_path = _artifact() / "evaluation" / "arrays" / f"{spec['tag']}.npz"
    array_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(array_path, **series)
    del temperature, rate, residual, g_temperature, g_rate, g_residual, model_1, model_2
    torch.cuda.empty_cache()
    print(f"{spec['tag']}: W5 RMSE {w5:.6e}, SHA без изменений", flush=True)
    return {
        "tag": spec["tag"],
        "experiment": spec["experiment"],
        "seed": spec["seed"],
        "level": spec["level"],
        "role": spec["role"],
        "lambda_local": spec["lambda_local"],
        "checkpoint": str(spec["checkpoint"]),
        "checkpoint_sha256": sha_after,
        "config_sha256": _sha256(spec["config"]),
        "fingerprint": fingerprint,
        "parameter_gap": parameter_gap,
        "spot": spot,
        "w5_rmse": w5,
        "w5_published": published,
        "w5_gap": None if published is None else abs(w5 - published),
        "energy": energy_rows,
        "series_path": str(array_path),
    }


def _load_series(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {key: np.asarray(data[key]) for key in data.files}


def _balance_arrays(series: dict[str, np.ndarray], dt: float) -> dict[str, np.ndarray]:
    edot_b = _backward(series["E_mid"], dt)
    edot_c = _central(series["E_mid"], dt)
    return {
        "Edot_backward": edot_b,
        "Edot_central": edot_c,
        "B1_mid": series["Edot_mid"] - series["q_xi_1"] + series["q0"] - series["R_mid"],
        "B1_backward": edot_b - series["q_xi_1"] + series["q0"] - series["R_mid"],
        "B1_gauss": series["Edot_gauss"] - series["q_xi_1"] + series["q0"] - series["R_gauss"],
    }


def _fd_balance(fd: dict) -> dict[str, np.ndarray]:
    energy = np.asarray(fd["energy_1"])
    dt = float(fd["dt"])
    q_xi = np.asarray(fd["q_interface"])
    q0 = np.asarray(fd["q0"])
    edot_b = _backward(energy, dt)
    scheme = np.asarray(fd["scheme_residual"])
    return {
        "E_mid": energy,
        "q_xi_1": q_xi,
        "q0": q0,
        "R_scheme": scheme,
        "Edot_backward": edot_b,
        "Edot_central": _central(energy, dt),
        "B1_scheme": scheme,
    }


def _pair_components(old: dict[str, np.ndarray], new: dict[str, np.ndarray], kind: str) -> dict[str, np.ndarray]:
    residual_key = "R_mid" if kind == "mid" else "R_gauss"
    energy_key = "E_mid" if kind == "mid" else "E_gauss"
    return {
        "energy": new[energy_key] - old[energy_key],
        "interface": new["q_xi_1"] - old["q_xi_1"],
        "boundary": -(new["q0"] - old["q0"]),
        "residual": new[residual_key] - old[residual_key],
    }


def _fd_components(series: dict[str, np.ndarray], fd_series: dict[str, np.ndarray], kind: str) -> dict[str, np.ndarray]:
    residual = series["R_mid"] if kind == "mid" else series["R_gauss"]
    energy = series["E_mid"] if kind == "mid" else series["E_gauss"]
    return {
        "energy": energy - fd_series["E_mid"],
        "interface": series["q_xi_1"] - fd_series["q_xi_1"],
        "boundary": -(series["q0"] - fd_series["q0"]),
        "residual": residual - fd_series["R_scheme"],
    }


def _interval_account(components: dict[str, np.ndarray], dt: float, start: int, stop: int, method: str) -> dict[str, float]:
    delta = float(components["energy"][stop] - components["energy"][start])
    interface = _integrate(components["interface"], dt, start, stop, method)
    boundary = _integrate(components["boundary"], dt, start, stop, method)
    residual = _integrate(components["residual"], dt, start, stop, method)
    predicted = interface + boundary + residual
    return {
        "delta_e": delta,
        "interface": interface,
        "boundary": boundary,
        "residual": residual,
        "predicted": predicted,
        "closure": delta - predicted,
    }


def _best_account(components: dict[str, np.ndarray], dt: float, start: int, stop: int) -> dict[str, float | str]:
    rows = {}
    for method in ("trapezoid", "right_riemann"):
        account = _interval_account(components, dt, start, stop, method)
        scale = max(abs(account["delta_e"]), 1e-15)
        account["closure_fraction"] = abs(account["closure"]) / scale
        rows[method] = account
    choice = min(rows, key=lambda name: rows[name]["closure_fraction"])
    payload = dict(rows[choice])
    payload["integrator"] = choice
    payload["trapezoid_closure_fraction"] = rows["trapezoid"]["closure_fraction"]
    payload["right_riemann_closure_fraction"] = rows["right_riemann"]["closure_fraction"]
    return payload


def _classify(account: dict, mean_gap: float, rmse_gap: float, rule: dict) -> dict:
    delta = float(account["delta_e"])
    closure_fraction = float(account["closure_fraction"])
    fractions = {
        name: (float(account[name]) / delta) if abs(delta) > float(rule["delta_e_floor"]) else math.nan
        for name in ("interface", "boundary", "residual")
    }
    carries = rmse_gap > 0.0 and abs(mean_gap) >= float(rule["mean_must_carry_rmse_fraction"]) * rmse_gap
    label = "inconclusive"
    reason = "остаток не попал ни в одно правило"
    if rmse_gap <= 0.0:
        label = "inconclusive"
        reason = "на выбранном срезе RMSE температуры не выросла"
    elif not carries:
        label = "not_explained_by_integral_balance"
        reason = "прирост RMSE не переносится пространственным средним, то есть интегралом температуры"
    elif abs(delta) <= float(rule["delta_e_floor"]):
        label = "inconclusive"
        reason = "изменение интегральной ошибки ниже численного порога"
    elif closure_fraction > float(rule["closure_fail_fraction"]):
        label = "not_explained_by_integral_balance"
        reason = "сумма трёх компонентов не закрывает изменение интегральной ошибки"
    else:
        large = [name for name, fraction in fractions.items() if abs(fraction) >= float(rule["mixed_min_fraction_of_delta_e"])]
        dominant = [
            name
            for name, fraction in fractions.items()
            if fraction >= float(rule["dominance_fraction_of_delta_e"])
            and all(
                abs(other) <= float(rule["other_component_max_fraction_for_dominance"])
                for key, other in fractions.items()
                if key != name
            )
        ]
        if len(dominant) == 1:
            label = rule["component_to_label"][dominant[0]]
            reason = "один компонент даёт основной вклад того же знака, тождество сходится"
        elif len(large) >= 2:
            label = "mixed_balance_contribution"
            reason = "два или больше компонентов дают сопоставимый вклад"
        else:
            label = "inconclusive"
            reason = "тождество сходится, но ни один компонент не проходит порог"
    return {"label": label, "reason": reason, "fractions_of_delta_e": fractions, "mean_carries_rmse": carries, "rmse_gap": rmse_gap, "mean_gap": mean_gap}


def _hump(time: np.ndarray, rmse_old: np.ndarray, rmse_new: np.ndarray) -> dict:
    ratio = rmse_new / np.maximum(rmse_old, 1e-30)
    late = np.flatnonzero(time >= 0.01 - 1e-15)
    late_ratio = ratio[late]
    peak_offset = int(np.argmax(late_ratio))
    peak = int(late[peak_offset])
    crossed = np.flatnonzero(late_ratio >= 1.05)
    if crossed.size == 0:
        start = _index_at(time, 0.01)
        mode = "fallback_late_window"
    else:
        start = int(late[int(crossed[0])])
        mode = "hump_growth"
        if peak < start:
            start = peak
    if peak <= start:
        start = _index_at(time, 0.01)
        peak = int(np.flatnonzero(time <= 0.1 + 1e-15)[-1])
        mode = "fallback_late_window"
    return {
        "mode": mode,
        "start_index": start,
        "stop_index": peak,
        "t_cross": float(time[start]) if mode == "hump_growth" else 0.01,
        "t_peak": float(time[peak]),
        "ratio_peak": float(ratio[peak]),
        "ratio_at_0_01": float(ratio[_index_at(time, 0.01)]),
        "ratio_at_0_1": float(ratio[-1]),
        "ratio": ratio,
    }


def _onset(time: np.ndarray, delta: np.ndarray, start: int) -> float | None:
    base = delta - delta[start]
    target = base[-1]
    if not math.isfinite(target) or abs(target) <= 1e-15:
        return None
    reached = np.flatnonzero(np.abs(base[start:]) >= 0.1 * abs(target))
    if reached.size == 0:
        return None
    return float(time[start + int(reached[0])])


def _write_tables(fd: dict, meta: list[dict], series_map: dict[str, dict[str, np.ndarray]]) -> None:
    t = np.asarray(fd["t"])
    dt = float(fd["dt"])
    evaluation = _artifact() / "evaluation"
    temperature_rows = []
    boundary_rows = []
    interface_rows = []
    residual_rows = []
    balance_rows = []
    error_rows = []
    weight_rows = []
    fd_balance = _fd_balance(fd)
    for index, moment in enumerate(t):
        temperature_rows.append({"tag": "fd_reference", "experiment": "FD", "seed": "", "level": "fd", "t": moment, "E1_midpoint": fd_balance["E_mid"][index], "E1_gauss8": "", "e_E": 0.0})
        boundary_rows.append({"tag": "fd_reference", "experiment": "FD", "seed": "", "level": "fd", "t": moment, "q0": fd_balance["q0"][index], "T_at_0": 0.0, "q0_minus_fd": 0.0})
        interface_rows.append(
            {
                "tag": "fd_reference",
                "experiment": "FD",
                "seed": "",
                "level": "fd",
                "t": moment,
                "q_xi_layer1": fd_balance["q_xi_1"][index],
                "q_xi_layer2": fd_balance["q_xi_1"][index],
                "q_xi_fd": fd_balance["q_xi_1"][index],
                "layer_mismatch": 0.0,
                "layer1_minus_fd": 0.0,
                "layer2_minus_fd": 0.0,
                "note": "scheme stores one face flux; both FD sides are that flux",
            }
        )
        residual_rows.append({"tag": "fd_reference", "experiment": "FD", "seed": "", "level": "fd", "t": moment, "R1_midpoint": "", "R1_gauss8": "", "R1_scheme_backward": fd_balance["R_scheme"][index]})
        balance_rows.append(
            {
                "tag": "fd_reference",
                "experiment": "FD",
                "seed": "",
                "level": "fd",
                "t": moment,
                "Edot_autograd_mid": "",
                "Edot_backward": fd_balance["Edot_backward"][index],
                "Edot_central": fd_balance["Edot_central"][index],
                "Edot_gauss8": "",
                "q_xi": fd_balance["q_xi_1"][index],
                "q0": fd_balance["q0"][index],
                "R_mid": "",
                "R_gauss8": "",
                "R_scheme": fd_balance["R_scheme"][index],
                "B1_autograd_mid": "",
                "B1_backward": "",
                "B1_gauss8": "",
                "B1_scheme": fd_balance["B1_scheme"][index],
            }
        )
    for spec in meta:
        series = series_map[spec["tag"]]
        balance = _balance_arrays(series, dt)
        components = _fd_components(series, fd_balance, "mid")
        de = _backward(components["energy"], dt)
        for index, moment in enumerate(t):
            common = {"tag": spec["tag"], "experiment": spec["experiment"], "seed": spec["seed"], "level": spec["level"], "t": moment}
            temperature_rows.append({**common, "E1_midpoint": series["E_mid"][index], "E1_gauss8": series["E_gauss"][index], "e_E": components["energy"][index]})
            boundary_rows.append({**common, "q0": series["q0"][index], "T_at_0": series["T0"][index], "q0_minus_fd": series["q0"][index] - fd_balance["q0"][index]})
            interface_rows.append(
                {
                    **common,
                    "q_xi_layer1": series["q_xi_1"][index],
                    "q_xi_layer2": series["q_xi_2"][index],
                    "q_xi_fd": fd_balance["q_xi_1"][index],
                    "layer_mismatch": series["q_xi_1"][index] - series["q_xi_2"][index],
                    "layer1_minus_fd": series["q_xi_1"][index] - fd_balance["q_xi_1"][index],
                    "layer2_minus_fd": series["q_xi_2"][index] - fd_balance["q_xi_1"][index],
                    "note": "",
                }
            )
            residual_rows.append({**common, "R1_midpoint": series["R_mid"][index], "R1_gauss8": series["R_gauss"][index], "R1_scheme_backward": ""})
            balance_rows.append(
                {
                    **common,
                    "Edot_autograd_mid": series["Edot_mid"][index],
                    "Edot_backward": balance["Edot_backward"][index],
                    "Edot_central": balance["Edot_central"][index],
                    "Edot_gauss8": series["Edot_gauss"][index],
                    "q_xi": series["q_xi_1"][index],
                    "q0": series["q0"][index],
                    "R_mid": series["R_mid"][index],
                    "R_gauss8": series["R_gauss"][index],
                    "R_scheme": "",
                    "B1_autograd_mid": balance["B1_mid"][index],
                    "B1_backward": balance["B1_backward"][index],
                    "B1_gauss8": balance["B1_gauss"][index],
                    "B1_scheme": "",
                }
            )
            error_rows.append(
                {
                    **common,
                    "e_E": components["energy"][index],
                    "de_E_backward": de[index],
                    "de_E_central": _central(components["energy"], dt)[index],
                    "component_interface": components["interface"][index],
                    "component_boundary": components["boundary"][index],
                    "component_residual": components["residual"][index],
                    "component_sum": components["interface"][index] + components["boundary"][index] + components["residual"][index],
                    "closure_backward": de[index] - (components["interface"][index] + components["boundary"][index] + components["residual"][index]),
                }
            )
    grouped: dict[int, dict[str, dict]] = {}
    for spec in meta:
        grouped.setdefault(int(spec["seed"]), {})[spec["level"]] = spec
    for seed, levels in grouped.items():
        old = series_map[levels["old"]["tag"]]
        new = series_map[levels["new"]["tag"]]
        components = _pair_components(old, new, "mid")
        gauss = _pair_components(old, new, "gauss")
        for index, moment in enumerate(t):
            weight_rows.append(
                {
                    "seed": seed,
                    "role": levels["old"]["role"],
                    "t": moment,
                    "delta_E_mid": components["energy"][index],
                    "delta_E_gauss8": gauss["energy"][index],
                    "delta_q_xi": new["q_xi_1"][index] - old["q_xi_1"][index],
                    "delta_q0": new["q0"][index] - old["q0"][index],
                    "delta_q_xi_layer2": new["q_xi_2"][index] - old["q_xi_2"][index],
                    "delta_R_mid": new["R_mid"][index] - old["R_mid"][index],
                    "delta_R_gauss8": new["R_gauss"][index] - old["R_gauss"][index],
                    "component_interface": components["interface"][index],
                    "component_boundary": components["boundary"][index],
                    "component_residual_mid": components["residual"][index],
                    "component_residual_gauss8": gauss["residual"][index],
                }
            )
    _csv(evaluation / "layer_integral_temperature.csv", temperature_rows)
    _csv(evaluation / "boundary_fluxes.csv", boundary_rows)
    _csv(evaluation / "interface_fluxes.csv", interface_rows)
    _csv(evaluation / "integrated_residual.csv", residual_rows)
    _csv(evaluation / "balance_identity.csv", balance_rows)
    _csv(evaluation / "error_balance.csv", error_rows)
    _csv(evaluation / "weight_increment.csv", weight_rows)


def _temporal_rows(fd: dict, meta: list[dict], series_map: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    t = np.asarray(fd["t"])
    dt = float(fd["dt"])
    fd_series = _fd_balance(fd)
    rows = []
    windows = [(f"[{left:.2f}, {right:.2f})" if right < 0.1 else "[0.09, 0.10]", left, right, right == 0.1) for left, right in LATE_WINDOWS]
    windows.insert(0, ("[0.01, 0.10]", 0.01, 0.1, True))
    for spec in meta:
        series = series_map[spec["tag"]]
        balance = _balance_arrays(series, dt)
        components = _fd_components(series, fd_series, "mid")
        for name, left, right, closed in windows:
            nodes = _window_indices(t, left, right, closed)
            start = _index_at(t, left)
            stop = _index_at(t, right)
            account = _interval_account(components, dt, start, stop, "trapezoid")
            sse = float(np.sum(series["band_sse"][nodes]))
            count = float(series["band_count"].sum() * nodes.size)
            rows.append(
                {
                    "tag": spec["tag"],
                    "seed": spec["seed"],
                    "level": spec["level"],
                    "window": name,
                    "t_left": left,
                    "t_right": right,
                    "rmse_temperature": math.sqrt(sse / count),
                    "mean_of_slice_rmse": float(np.mean(series["rmse_temperature"][nodes])),
                    "mean_signed_temperature": float(np.mean(series["mean_signed_temperature"][nodes])),
                    "mean_e_E": float(np.mean(components["energy"][nodes])),
                    "delta_e_E": account["delta_e"],
                    "integrated_residual": account["residual"],
                    "integrated_interface_difference": account["interface"],
                    "integrated_left_flux_difference": -account["boundary"],
                    "integrated_balance_discrepancy": _trap(balance["B1_mid"], dt, start, stop),
                    "trapezoid_closure": account["closure"],
                }
            )
    return rows


def _spatial_rows(fd: dict, meta: list[dict], series_map: dict[str, dict[str, np.ndarray]], humps: dict[int, dict]) -> list[dict]:
    t = np.asarray(fd["t"])
    rows = []
    scopes = [("late", 0.01, 0.1, True), ("full", 0.0, 0.1, True)]
    for seed, hump in humps.items():
        scopes.append((f"hump_seed_{seed}", float(t[hump["start_index"]]), float(t[hump["stop_index"]]), True))
    for left, right in LATE_WINDOWS:
        scopes.append((f"[{left:.2f}, {right:.2f})", left, right, right == 0.1))
    for spec in meta:
        series = series_map[spec["tag"]]
        counts = series["band_count"]
        for name, left, right, closed in scopes:
            if name.startswith("hump_seed_") and not name.endswith(str(spec["seed"])):
                continue
            nodes = _window_indices(t, left, right, closed)
            for band_index, band in enumerate(BANDS):
                count = float(counts[band_index] * nodes.size)
                sse = float(np.sum(series["band_sse"][nodes, band_index]))
                rows.append(
                    {
                        "tag": spec["tag"],
                        "seed": spec["seed"],
                        "level": spec["level"],
                        "window": name,
                        "band": band,
                        "temperature_integral_mean": float(np.mean(series["band_temperature"][nodes, band_index])),
                        "error_integral_mean": float(np.mean(series["band_error"][nodes, band_index])),
                        "error_integral_end_minus_start": float(series["band_error"][nodes[-1], band_index] - series["band_error"][nodes[0], band_index]),
                        "residual_integral_mean": float(np.mean(series["band_residual"][nodes, band_index])),
                        "residual_time_integral": _trap(series["band_residual"][:, band_index], float(fd["dt"]), int(nodes[0]), int(nodes[-1])),
                        "rmse_temperature": math.sqrt(sse / count),
                        "cell_count": float(counts[band_index]),
                        "time_count": float(nodes.size),
                    }
                )
    return rows


def _facts(fd: dict, meta: list[dict], series_map: dict[str, dict[str, np.ndarray]], rule: dict) -> dict:
    t = np.asarray(fd["t"])
    dt = float(fd["dt"])
    fd_series = _fd_balance(fd)
    grouped: dict[int, dict[str, dict]] = {}
    for spec in meta:
        grouped.setdefault(int(spec["seed"]), {})[spec["level"]] = spec
    seeds = []
    humps = {}
    for seed, levels in grouped.items():
        old_spec = levels["old"]
        new_spec = levels["new"]
        old = series_map[old_spec["tag"]]
        new = series_map[new_spec["tag"]]
        hump = _hump(t, old["rmse_temperature"], new["rmse_temperature"])
        humps[seed] = hump
        start = int(hump["start_index"])
        stop = int(hump["stop_index"])
        late_start = _index_at(t, 0.01)
        late_stop = _index_at(t, 0.1)
        peak = int(np.flatnonzero(np.abs(t - hump["t_peak"]) <= 1e-15)[0])
        mean_gap = float(new["mean_signed_temperature"][peak] - old["mean_signed_temperature"][peak])
        rmse_gap = float(new["rmse_temperature"][peak] - old["rmse_temperature"][peak])
        pair_mid = _pair_components(old, new, "mid")
        pair_gauss = _pair_components(old, new, "gauss")
        account = _best_account(pair_mid, dt, start, stop)
        account_late = _best_account(pair_mid, dt, late_start, late_stop)
        gauss_account = _best_account(pair_gauss, dt, start, stop)
        classification = _classify(account, mean_gap, rmse_gap, rule) if old_spec["role"] == "primary" else {
            "label": "not_applied",
            "reason": "классификация заранее ограничена seed 2 и seed 4",
        }
        gauss_audit = _classify(gauss_account, mean_gap, rmse_gap, rule) if old_spec["role"] == "primary" else {"label": "not_applied"}
        models = {}
        for level, spec in levels.items():
            series = series_map[spec["tag"]]
            balance = _balance_arrays(series, dt)
            versus_fd = _fd_components(series, fd_series, "mid")
            # Энергия ошибки остаётся на центрах FD. Меняется только интеграл невязки.
            hybrid = {
                "energy": versus_fd["energy"],
                "interface": versus_fd["interface"],
                "boundary": versus_fd["boundary"],
                "residual": series["R_gauss"] - fd_series["R_scheme"],
            }
            late = (t >= 0.01) & (t <= 0.1)
            models[level] = {
                "tag": spec["tag"],
                "lambda_local": spec["lambda_local"],
                "checkpoint_sha256": spec["checkpoint_sha256"],
                "w5_rmse": spec["w5_rmse"],
                "w5_gap_vs_e421": spec["w5_gap"],
                "B1_autograd_mid_all": _summary(balance["B1_mid"]),
                "B1_autograd_mid_late": _summary(balance["B1_mid"][late]),
                "B1_backward_late": _summary(balance["B1_backward"][late]),
                "B1_gauss_all": _summary(balance["B1_gauss"]),
                "B1_gauss_late": _summary(balance["B1_gauss"][late]),
                "E_mid_minus_gauss_max": float(np.max(np.abs(series["E_mid"] - series["E_gauss"]))),
                "Edot_central_minus_autograd_rmse": float(np.sqrt(np.mean(np.square(_central(series["E_mid"], dt)[1:-1] - series["Edot_mid"][1:-1])))),
                "versus_fd_hump": _best_account(versus_fd, dt, start, stop),
                "versus_fd_late": _best_account(versus_fd, dt, late_start, late_stop),
                "versus_fd_midpoint_energy_gauss_residual_hump": _best_account(hybrid, dt, start, stop),
                "e_E_at_0_01": float(versus_fd["energy"][late_start]),
                "e_E_at_peak": float(versus_fd["energy"][peak]),
                "e_E_at_0_1": float(versus_fd["energy"][-1]),
                "e_E_sign_late_mean": float(np.mean(versus_fd["energy"][late])),
                "e_E_argmax_abs_time": float(t[int(np.argmax(np.abs(versus_fd["energy"])))]),
                "interface_vs_fd": _flux_report(series["q_xi_1"], fd_series["q_xi_1"], dt, late),
                "left_vs_fd": _flux_report(series["q0"], fd_series["q0"], dt, late),
                "layer_mismatch": _flux_report(series["q_xi_1"] - series["q_xi_2"], np.zeros_like(series["q_xi_1"]), dt, late),
                "T0_rmse": float(np.sqrt(np.mean(np.square(series["T0"])))),
                "T_xi_jump_rmse": float(np.sqrt(np.mean(np.square(series["T_xi_1"] - series["T_xi_2"])))),
            }
        delta = pair_mid["energy"]
        seeds.append(
            {
                "seed": seed,
                "role": old_spec["role"],
                "hump": {key: value for key, value in hump.items() if key != "ratio"},
                "onset_10pct_new_minus_old": _onset(t, delta, late_start),
                "mean_gap_at_peak": mean_gap,
                "rmse_gap_at_peak": rmse_gap,
                "new_minus_old_hump_midpoint": account,
                "new_minus_old_late_midpoint": account_late,
                "new_minus_old_hump_gauss8": gauss_account,
                "gauss_minus_midpoint_delta_e_hump": float(pair_gauss["energy"][stop] - pair_gauss["energy"][start] - (pair_mid["energy"][stop] - pair_mid["energy"][start])),
                "classification": classification,
                "gauss8_audit_classification": gauss_audit,
                "models": models,
                "e_E_new_minus_old_at_0_01": float(delta[late_start]),
                "e_E_new_minus_old_at_peak": float(delta[peak]),
                "e_E_new_minus_old_at_0_1": float(delta[-1]),
            }
        )
    return {"seeds": seeds, "humps": humps}


def _flux_report(values: np.ndarray, reference: np.ndarray, dt: float, mask: np.ndarray) -> dict[str, float]:
    gap = values - reference
    return {
        "rmse_all": float(np.sqrt(np.mean(np.square(gap)))),
        "rmse_late": float(np.sqrt(np.mean(np.square(gap[mask])))),
        "mean_signed_late": float(np.mean(gap[mask])),
        "max_abs": float(np.max(np.abs(gap))),
        "time_integral_all": float(np.trapezoid(gap, dx=dt)),
        "time_integral_late": _trap(gap, dt, int(np.flatnonzero(mask)[0]), int(np.flatnonzero(mask)[-1])),
    }


def _style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 140, "font.size": 9, "axes.grid": False, "axes.unicode_minus": False})


def _limits(groups: list[list[np.ndarray]], include_zero: bool = False) -> tuple[float, float]:
    values = np.concatenate([_finite(array) for group in groups for array in group])
    low = float(np.min(values))
    high = float(np.max(values))
    if include_zero:
        low = min(low, 0.0)
        high = max(high, 0.0)
    span = max(high - low, 1e-12)
    return low - 0.06 * span, high + 0.06 * span


def _mark(axis, hump: dict) -> None:
    axis.axvline(0.01, color="0.45", linestyle=":", linewidth=0.8, label="t = 0.01")
    axis.axvline(hump["t_peak"], color="tab:red", linestyle="--", linewidth=0.8, label="максимум отношения RMSE")
    if hump["mode"] == "hump_growth":
        axis.axvline(hump["t_cross"], color="tab:purple", linestyle="--", linewidth=0.8, label="отношение RMSE = 1.05")


def _plots(fd: dict, meta: list[dict], series_map: dict[str, dict[str, np.ndarray]], facts: dict) -> None:
    import matplotlib.pyplot as plt

    _style()
    t = np.asarray(fd["t"])
    dt = float(fd["dt"])
    fd_series = _fd_balance(fd)
    by_seed = {}
    for spec in meta:
        if spec["role"] != "primary":
            continue
        by_seed.setdefault(int(spec["seed"]), {})[spec["level"]] = series_map[spec["tag"]]
    humps = {int(item["seed"]): item["hump"] for item in facts["seeds"] if item["role"] == "primary"}
    scales = {}
    seeds = sorted(by_seed)
    colors = {"old": "tab:blue", "new": "tab:orange", "fd": "black"}

    def both(selector):
        return [[selector(by_seed[seed]["old"]), selector(by_seed[seed]["new"])] for seed in seeds]

    scales["E"] = _limits(both(lambda series: series["E_mid"]) + [[fd_series["E_mid"]]])
    scales["e"] = _limits([[series["E_mid"] - fd_series["E_mid"] for series in by_seed[seed].values()] for seed in seeds], include_zero=True)
    scales["de"] = _limits([[_central(series["E_mid"] - fd_series["E_mid"], dt) for series in by_seed[seed].values()] for seed in seeds], include_zero=True)
    scales["qxi"] = _limits(both(lambda series: series["q_xi_1"]) + both(lambda series: series["q_xi_2"]) + [[fd_series["q_xi_1"]]])
    scales["q0"] = _limits(both(lambda series: series["q0"]) + [[fd_series["q0"]]])
    scales["R"] = _limits(both(lambda series: series["R_mid"]), include_zero=True)
    scales["B"] = _limits(both(lambda series: _balance_arrays(series, dt)["B1_mid"]), include_zero=True)
    scales["rmse_t"] = _limits(both(lambda series: series["rmse_temperature"]))
    scales["rmse_r"] = _limits(both(lambda series: series["rmse_residual"]))
    scales["cumulative"] = _cumulative_limits(by_seed, seeds, dt)
    scales["spatial_rmse"], scales["spatial_integral"] = _spatial_limits(by_seed, seeds, t)
    scales["decomposition"] = _decomposition_limits(by_seed, seeds)
    for seed in seeds:
        hump = humps[seed]
        old = by_seed[seed]["old"]
        new = by_seed[seed]["new"]
        folder = _artifact() / "plots" / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        e_old = old["E_mid"] - fd_series["E_mid"]
        e_new = new["E_mid"] - fd_series["E_mid"]
        _line(folder / "integral_temperature.png", t, [("старый вес", old["E_mid"], colors["old"]), ("новый вес", new["E_mid"], colors["new"]), ("FD", fd_series["E_mid"], colors["fd"])], "t", r"$E_1(t)$", "Интегральная температура слоя 1", scales["E"], hump)
        _line(folder / "integral_temperature_error.png", t, [("старый вес", e_old, colors["old"]), ("новый вес", e_new, colors["new"])], "t", r"$e_E(t)$", "Ошибка интегральной температуры", scales["e"], hump)
        _line(folder / "integral_temperature_error_rate.png", t, [("старый вес, центральная", _central(e_old, dt), colors["old"]), ("новый вес, центральная", _central(e_new, dt), colors["new"])], "t", r"$de_E/dt$", "Центральная разность ошибки интеграла", scales["de"], hump)
        _line(
            folder / "interface_flux.png",
            t,
            [
                ("слой 1, старый", old["q_xi_1"], colors["old"]),
                ("слой 1, новый", new["q_xi_1"], colors["new"]),
                ("слой 2, старый", old["q_xi_2"], "tab:cyan"),
                ("слой 2, новый", new["q_xi_2"], "tab:red"),
                ("FD, грань схемы", fd_series["q_xi_1"], colors["fd"]),
            ],
            "t",
            r"$q_\xi(t)$",
            "Поток на интерфейсе",
            scales["qxi"],
            hump,
        )
        _line(folder / "left_boundary_flux.png", t, [("старый вес", old["q0"], colors["old"]), ("новый вес", new["q0"], colors["new"]), ("FD, грань схемы", fd_series["q0"], colors["fd"])], "t", r"$q_0(t)$", "Поток на левой границе", scales["q0"], hump)
        _line(folder / "integrated_residual.png", t, [("старый вес", old["R_mid"], colors["old"]), ("новый вес", new["R_mid"], colors["new"])], "t", r"$R_1(t)$", "Интеграл невязки слоя 1, середины ячеек", scales["R"], hump)
        _line(folder / "balance_identity.png", t, [("старый вес", _balance_arrays(old, dt)["B1_mid"], colors["old"]), ("новый вес", _balance_arrays(new, dt)["B1_mid"], colors["new"])], "t", r"$B_1(t)$", "Невязка тождества, autograd и середины ячеек", scales["B"], hump)
        _decomposition(folder / "error_decomposition.png", t, old, new, hump, scales["decomposition"])
        _line(
            folder / "temporal_rmse_temperature.png",
            t,
            [("старый вес", old["rmse_temperature"], colors["old"]), ("новый вес", new["rmse_temperature"], colors["new"])],
            "t",
            "RMSE",
            "RMSE температуры слоя 1 по срезу",
            scales["rmse_t"],
            hump,
        )
        _line(
            folder / "temporal_rmse_residual.png",
            t,
            [("старый вес", old["rmse_residual"], colors["old"]), ("новый вес", new["rmse_residual"], colors["new"])],
            "t",
            "RMSE",
            "RMSE невязки слоя 1 по срезу",
            scales["rmse_r"],
            hump,
        )
        _spatial(folder / "spatial_late_temperature.png", old, new, t, scales["spatial_rmse"], scales["spatial_integral"])
        _cumulative(folder / "cumulative_components.png", t, old, new, dt, hump, scales["cumulative"])
    _write_json(_artifact() / "plots" / "scales.json", scales)
    plt.close("all")


def _line(path: Path, time: np.ndarray, curves: list[tuple[str, np.ndarray, str]], xlabel: str, ylabel: str, title: str, ylim: tuple[float, float], hump: dict) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    for label, values, color in curves:
        style = "--" if label.startswith("FD") else "-"
        axis.plot(time, values, label=label, color=color, linewidth=1.0, linestyle=style)
    _mark(axis, hump)
    axis.set_xlim(0.0, 0.1)
    axis.set_ylim(*ylim)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _pair_rates(old: dict, new: dict) -> list[np.ndarray]:
    components = _pair_components(old, new, "mid")
    autograd = new["Edot_mid"] - old["Edot_mid"]
    return [components["interface"], components["boundary"], components["residual"], autograd]


def _decomposition_limits(by_seed: dict, seeds: list[int]) -> tuple[float, float]:
    rows = []
    for seed in seeds:
        time = np.asarray(by_seed[seed]["old"]["t"])
        late = time >= 0.01
        rows.append([values[late] for values in _pair_rates(by_seed[seed]["old"], by_seed[seed]["new"])])
    return _limits(rows, include_zero=True)


def _decomposition(path: Path, time: np.ndarray, old: dict, new: dict, hump: dict, ylim: tuple[float, float]) -> None:
    import matplotlib.pyplot as plt

    components = _pair_components(old, new, "mid")
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    axis.plot(time, components["interface"], label=r"$\Delta q_\xi$", linewidth=1.0)
    axis.plot(time, components["boundary"], label=r"$-\Delta q_0$", linewidth=1.0)
    axis.plot(time, components["residual"], label=r"$\Delta R_1$", linewidth=1.0)
    axis.plot(time, new["Edot_mid"] - old["Edot_mid"], label=r"autograd $\Delta \dot E_1$", color="black", linewidth=1.15)
    _mark(axis, hump)
    axis.set_xlim(0.01, 0.1)
    axis.set_ylim(*ylim)
    axis.set_xlabel("t")
    axis.set_ylabel("скорость")
    axis.set_title("Новый вес минус старый, t от 0.01")
    axis.legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _spatial(path: Path, old: dict, new: dict, time: np.ndarray, rmse_ylim: tuple[float, float], integral_ylim: tuple[float, float]) -> None:
    import matplotlib.pyplot as plt

    nodes = np.flatnonzero((time >= 0.01) & (time <= 0.1))
    labels = ["X1", "X2", "X3", "X4", "X5"]
    rmse_old = []
    rmse_new = []
    error_old = []
    error_new = []
    for index in range(5):
        count_old = float(old["band_count"][index] * nodes.size)
        count_new = float(new["band_count"][index] * nodes.size)
        rmse_old.append(math.sqrt(float(np.sum(old["band_sse"][nodes, index])) / count_old))
        rmse_new.append(math.sqrt(float(np.sum(new["band_sse"][nodes, index])) / count_new))
        error_old.append(float(np.mean(old["band_error"][nodes, index])))
        error_new.append(float(np.mean(new["band_error"][nodes, index])))
    positions = np.arange(5)
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 4.0))
    axes[0].bar(positions - 0.18, rmse_old, width=0.36, label="старый", color="tab:blue")
    axes[0].bar(positions + 0.18, rmse_new, width=0.36, label="новый", color="tab:orange")
    axes[0].set_ylim(*rmse_ylim)
    axes[0].set_title(r"RMSE температуры, $[0.01, 0.1]$")
    axes[1].bar(positions - 0.18, error_old, width=0.36, label="старый", color="tab:blue")
    axes[1].bar(positions + 0.18, error_new, width=0.36, label="новый", color="tab:orange")
    axes[1].set_ylim(*integral_ylim)
    axes[1].set_title("Средний интеграл ошибки по полосе")
    for axis in axes:
        axis.set_xticks(positions, labels)
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _band_levels(series: dict, time: np.ndarray) -> tuple[list[float], list[float]]:
    nodes = np.flatnonzero((time >= 0.01) & (time <= 0.1))
    rmse = []
    integral = []
    for index in range(5):
        count = float(series["band_count"][index] * nodes.size)
        rmse.append(math.sqrt(float(np.sum(series["band_sse"][nodes, index])) / count))
        integral.append(float(np.mean(series["band_error"][nodes, index])))
    return rmse, integral


def _spatial_limits(by_seed: dict, seeds: list[int], time: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    rmse_rows = []
    integral_rows = []
    for seed in seeds:
        for level in ("old", "new"):
            rmse, integral = _band_levels(by_seed[seed][level], time)
            rmse_rows.append(np.asarray(rmse))
            integral_rows.append(np.asarray(integral))
    return _limits([rmse_rows]), _limits([integral_rows], include_zero=True)


def _cumulative_curves(old: dict, new: dict, dt: float, start: int) -> list[np.ndarray]:
    components = _pair_components(old, new, "mid")
    return [
        components["energy"] - components["energy"][start],
        _running_trap(components["interface"], dt, start),
        _running_trap(components["boundary"], dt, start),
        _running_trap(components["residual"], dt, start),
        _running_trap(components["interface"] + components["boundary"] + components["residual"], dt, start),
    ]


def _cumulative_limits(by_seed: dict, seeds: list[int], dt: float) -> tuple[float, float]:
    start = _index_at(np.asarray(by_seed[seeds[0]]["old"]["t"]), 0.01)
    return _limits([_cumulative_curves(by_seed[seed]["old"], by_seed[seed]["new"], dt, start) for seed in seeds], include_zero=True)


def _cumulative(path: Path, time: np.ndarray, old: dict, new: dict, dt: float, hump: dict, ylim: tuple[float, float]) -> None:
    import matplotlib.pyplot as plt

    start = _index_at(time, 0.01)
    components = _pair_components(old, new, "mid")
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    curves = {
        r"$\Delta e_E$": components["energy"] - components["energy"][start],
        r"$\int \Delta q_\xi$": _running_trap(components["interface"], dt, start),
        r"$\int -\Delta q_0$": _running_trap(components["boundary"], dt, start),
        r"$\int \Delta R_1$": _running_trap(components["residual"], dt, start),
    }
    predicted = _running_trap(components["interface"] + components["boundary"] + components["residual"], dt, start)
    curves["сумма компонентов"] = predicted
    for label, values in curves.items():
        axis.plot(time, values, label=label, linewidth=1.1)
    _mark(axis, hump)
    axis.set_xlim(0.01, 0.1)
    axis.set_ylim(*ylim)
    axis.set_xlabel("t")
    axis.set_ylabel("накопление от t = 0.01")
    axis.set_title("Новый вес минус старый, середины ячеек")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _running_trap(values: np.ndarray, dt: float, start: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    segment = values[start:]
    increments = 0.5 * dt * (segment[:-1] + segment[1:])
    out[start:] = np.concatenate(([0.0], np.cumsum(increments)))
    return out


def _preflight_text(problem: TwoLayerTransient, fd: dict, formula: dict, meta: list[dict], source_hashes: dict[str, str]) -> str:
    scheme = fd["layer_scheme_rmse"]
    return "\n".join(
        [
            "# E4.22. Preflight",
            "",
            "Обучения не было. Checkpoint не перезаписывались.",
            "",
            "Статус: pass." if scheme <= SCHEME_RMSE_LIMIT and formula["residual_vs_layer_residual"] <= FORMULA_ATOL else "Статус: stop.",
            "",
            f"Постановка: k1={problem.conductivity_1}, k2={problem.conductivity_2}, rho={problem.density_1}, c={problem.specific_heat_1}, xi={problem.interface}, t в [{problem.t_min}, {problem.t_final}].",
            "Все восемь моделей собраны в этом же объекте TwoLayerTransient. Проводимость не хранится в checkpoint: она входит только в невязку и в поток при оценке.",
            "",
            "Сетка FD 800×4001, центры ячеек, dx=1/800, dt=2.5e-5. Интерфейс лежит на грани между ячейками 399 и 400, ни один центр на стык не попадает. Дополнительных значений FD интерполяцией нет.",
            "",
            "Поток проекта — q = k T_x. layer_balance_rows задаёт поток слоя 1 как интеграл q(xi) - q(0), сырой остаток как запас минус этот интеграл, flux_sign = 1. Знак в этом прогоне не переворачивался.",
            "Отсюда dE1/dt = q(xi-) - q(0+) + R1, где R1 — интеграл потоковой невязки.",
            "",
            f"Левый поток FD в файле не сохранён. Он восстановлен формулой схемы: q0 = 2 k1 (T_0 - T_L) / dx. Поток стыка пересчитан гармонической гранью и сравнён с сохранённым interface_flux: зазор {fd['interface_flux_gap']:.3e}.",
            f"Глобальная энергия из температуры совпала с полем energy: зазор {fd['global_energy_gap']:.3e}. Восстановленный интеграл торцевых потоков совпал с energy_from_flux: зазор {fd['global_flux_reconstruction_gap']:.3e}.",
            f"Сохранённый global energy_balance_error имеет максимум {fd['stored_balance_max']:.3e}.",
            f"Баланс слоя 1 по backward Euler: RMSE остатка схемы {fd['layer_scheme_rmse']:.3e}, максимум {fd['layer_scheme_max']:.3e}. Это и есть R1 схемы. Центральная разность той же энергии против тех же потоков имеет RMSE {fd['central_minus_scheme_rmse']:.3e}; она не используется как эталон производной.",
            f"Начальное поле FD совпало с sin(pi x) с зазором {fd['initial_gap']:.3e}. Квадратура середин на точном интеграле слоя 1 даёт зазор {fd['midpoint_initial_gap']:.3e}; в ошибке PINN−FD этот зазор сокращается, потому что обе энергии считаются на тех же центрах.",
            "",
            f"Формула на 128 точках: зазор к layer_residual {formula['residual_vs_layer_residual']:.3e}, зазор дивергенции к k T_xx {formula['divergence_vs_k_Txx']:.3e}.",
            "",
            "Основная квадратура сравнения с FD — сумма по центрам ячеек, умноженная на dx. Гаусс порядка 8 считается отдельно и в эту сумму не подмешивается. Исторический layer_balance_rows тоже порядка 8, по интервалам, а не по узлам 4001.",
            "",
            "Модели:",
            *[
                f"- {item['tag']}: SHA256 {item['checkpoint_sha256']}, config {item['config_sha256']}, lambda {item['lambda_local']:.16e}, W5 RMSE {item['w5_rmse']:.6e}, зазор к E4.21 {item['w5_gap']}"
                for item in meta
            ],
            "",
            "Хеши исходных файлов до оценки записаны в fingerprints.json и сверены после неё.",
            "",
            "Исходные файлы:",
            *[f"- {name}: {digest}" for name, digest in source_hashes.items()],
            "",
        ]
    )


def main() -> None:
    _disable_tf32()
    if not torch.cuda.is_available():
        raise RuntimeError("нужна CUDA: предыдущие невязки E4.21 считались на GPU")
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    config = _read_json(_artifact() / "config" / "experiment_config.json")
    if not config["classification_rule"]["locked_before_evaluation"]:
        raise RuntimeError("правило классификации не зафиксировано")
    source_before = {name: _sha256(_package_root() / name) for name in SOURCE_FILES}
    fd_before = _sha256(_fd_path())
    specs = _models()
    checkpoint_before = {spec["tag"]: _sha256(spec["checkpoint"]) for spec in specs}
    fd = _load_fd(problem)
    if fd["layer_scheme_rmse"] > SCHEME_RMSE_LIMIT or fd["interface_flux_gap"] > 1e-8 or fd["global_energy_gap"] > 1e-8:
        raise RuntimeError("FD-схема не сошлась с восстановленными потоками, оценка моделей остановлена")
    fd_array = _artifact() / "evaluation" / "arrays" / "fd_layer1.npz"
    fd_array.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        fd_array,
        t=fd["t"],
        x=fd["x"],
        E1=fd["energy_1"],
        q0=fd["q0"],
        q_interface=fd["q_interface"],
        q_right=fd["q_right"],
        scheme_residual=fd["scheme_residual"],
        energy=fd["energy"],
    )
    meta = []
    formula = None
    for spec in specs:
        if formula is None:
            material_1, _material_2 = _materials(problem)
            state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
            model_1, _model_2 = _fresh_pair(problem, device, state)
            x1 = np.asarray(fd["x"])[np.asarray(fd["left"])]
            formula = _formula_check(model_1, material_1, x1, np.asarray(fd["t"]), device)
            del model_1
            torch.cuda.empty_cache()
            if formula["residual_vs_layer_residual"] > FORMULA_ATOL:
                raise RuntimeError("ручная невязка не совпала с layer_residual")
        meta.append(_evaluate_model(spec, problem, fd, device))
    source_after = {name: _sha256(_package_root() / name) for name in SOURCE_FILES}
    fd_after = _sha256(_fd_path())
    checkpoint_after = {spec["tag"]: _sha256(spec["checkpoint"]) for spec in specs}
    if source_before != source_after or fd_before != fd_after or checkpoint_before != checkpoint_after:
        raise RuntimeError("исходный файл, FD или checkpoint изменились во время оценки")
    series_map = {item["tag"]: _load_series(Path(item["series_path"])) for item in meta}
    _write_tables(fd, meta, series_map)
    fact_payload = _facts(fd, meta, series_map, config["classification_rule"])
    temporal = _temporal_rows(fd, meta, series_map)
    spatial = _spatial_rows(fd, meta, series_map, fact_payload["humps"])
    _csv(_artifact() / "evaluation" / "temporal_breakdown.csv", temporal)
    _csv(_artifact() / "evaluation" / "spatial_breakdown.csv", spatial)
    audit = {
        "dx": fd["dx"],
        "dt": fd["dt"],
        "k_face": fd["k_face"],
        "interface_flux_gap": fd["interface_flux_gap"],
        "global_energy_gap": fd["global_energy_gap"],
        "global_flux_reconstruction_gap": fd["global_flux_reconstruction_gap"],
        "stored_balance_max": fd["stored_balance_max"],
        "layer_scheme_rmse": fd["layer_scheme_rmse"],
        "layer_scheme_max": fd["layer_scheme_max"],
        "central_minus_scheme_rmse": fd["central_minus_scheme_rmse"],
        "initial_gap": fd["initial_gap"],
        "midpoint_initial_gap": fd["midpoint_initial_gap"],
        "exact_layer_integral": fd["exact_layer_integral"],
        "formula": formula,
    }
    _write_json(_artifact() / "evaluation" / "fd_audit.json", audit)
    _write_json(
        _artifact() / "evaluation" / "facts.json",
        {"fd": audit, "models": meta, "analysis": fact_payload["seeds"]},
    )
    _write_json(
        _artifact() / "preflight" / "fingerprints.json",
        {
            "fd_reference_sha256_before": fd_before,
            "fd_reference_sha256_after": fd_after,
            "sources_before": source_before,
            "sources_after": source_after,
            "models": meta,
            "grid": {"n_x": 800, "n_t": 4001, "dx": fd["dx"], "dt": fd["dt"]},
            "problem": {
                "conductivity_1": problem.conductivity_1,
                "conductivity_2": problem.conductivity_2,
                "density": problem.density_1,
                "specific_heat": problem.specific_heat_1,
                "interface": problem.interface,
                "t_final": problem.t_final,
            },
        },
    )
    (_artifact() / "preflight" / "preflight.md").write_text(_preflight_text(problem, fd, formula, meta, source_before), encoding="utf-8")
    _plots(fd, meta, series_map, {"seeds": fact_payload["seeds"]})
    for item in fact_payload["seeds"]:
        if item["role"] == "primary":
            print(f"seed {item['seed']}: {item['classification']['label']}", flush=True)
    print("E4.22 evaluation завершена", flush=True)


if __name__ == "__main__":
    main()
