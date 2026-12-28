"""E4.21. Связь strong-form residual и ошибки температуры.

Обучения нет. Checkpoint, точки коллокации и FD-эталон не изменяются.
Новые файлы пишутся только в experiments/E4.21.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from thermal_protection.evaluation import field_metrics
from thermal_protection.evaluation.residual_localization import (
    distance_bin_index,
    interface_coupling,
    layer_balance_rows,
    mean_layer_rmse,
    time_bin_index,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair
from thermal_protection.experiments.exp4_15_local_time import _pair_fingerprint
from thermal_protection.experiments.exp4_18_local_weight_diagnostic import BANDS, WINDOWS, _stats
from thermal_protection.experiments.exp4_9_residual_localization import _load_reference
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import harmonic_face_conductivity

LAMBDA_OLD = 2.0567476913410404e-08
LAMBDA_NEW = 1.440700661333798e-07
UNCHANGED_LOW = 0.95
UNCHANGED_HIGH = 1.05
COVERAGE_MIN = 0.5
PROXY_FRACTION = 0.1
SCHEME_RMSE_LIMIT = 1e-6
FORMULA_ATOL = 1e-5
TARGET_GAP_LIMIT = 1e-4
STRONG_GAP_LIMIT = 1e-4
FIELD_GAP_LIMIT = 1e-5
BATCH = 65536
PAIRS = (
    {"seed": 2, "old_experiment": "E4.19", "new_experiment": "E4.19"},
    {"seed": 3, "old_experiment": "E4.19", "new_experiment": "E4.19"},
    {"seed": 4, "old_experiment": "E4.19", "new_experiment": "E4.19"},
    {"seed": 7, "old_experiment": "E4.15", "new_experiment": "E4.17"},
)


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _experiments() -> Path:
    return Path(__file__).resolve().parent


def _artifact() -> Path:
    return _experiments() / "E4.21"


def _fd_path() -> Path:
    return _root() / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"


def _points_path() -> Path:
    return _experiments() / "E4.15" / "data" / "local_points_extended.pt"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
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
        if not math.isfinite(number):
            return ""
        return f"{number:.16g}"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def _disable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _checkpoint(experiment: str, seed: int, level: str) -> Path:
    base = _experiments() / experiment / "seeds" / f"seed_{seed}"
    if experiment == "E4.19":
        return base / level / "checkpoint.pt"
    return base / "checkpoint.pt"


def _tag(experiment: str, seed: int, level: str) -> str:
    return f"{experiment}_seed_{seed}_{level}"


def _models() -> list[dict]:
    rows = []
    for pair in PAIRS:
        for level, experiment, lam in (
            ("old", pair["old_experiment"], LAMBDA_OLD),
            ("new", pair["new_experiment"], LAMBDA_NEW),
        ):
            rows.append(
                {
                    "seed": int(pair["seed"]),
                    "level": level,
                    "experiment": experiment,
                    "lambda_local": lam,
                    "checkpoint": _checkpoint(experiment, int(pair["seed"]), level),
                    "tag": _tag(experiment, int(pair["seed"]), level),
                }
            )
    return rows


def _materials(problem: TwoLayerTransient) -> tuple[ConstantMaterial, ConstantMaterial]:
    return (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )


def _shapes(model_1, model_2) -> list[list]:
    rows = []
    for label, model in (("layer_1", model_1), ("layer_2", model_2)):
        for name, value in model.state_dict().items():
            rows.append([label, name, list(value.shape)])
    return rows


def _state_gap(before: dict, model) -> float:
    current = model.state_dict()
    gap = 0.0
    for name, tensor in before.items():
        gap = max(gap, float((tensor - current[name].detach().cpu()).abs().max()))
    return gap


def _snapshot(model_1, model_2) -> tuple[dict, dict]:
    left = {name: value.detach().cpu().clone() for name, value in model_1.state_dict().items()}
    right = {name: value.detach().cpu().clone() for name, value in model_2.state_dict().items()}
    return left, right


def component_values(model, x: torch.Tensor, t: torch.Tensor, material: ConstantMaterial):
    """Те же операции и тот же порядок, что в ``layer_residual``, плюс ``k T_xx``."""
    temperature = model(x, t)
    temperature_t = partial(temperature, t)
    temperature_x = partial(temperature, x)
    conductivity = material.thermal_conductivity(temperature)
    flux = conductivity * temperature_x
    divergence = partial(flux, x)
    capacity = material.volumetric_heat_capacity(temperature)
    amplitude = capacity * temperature_t
    residual = amplitude - divergence
    curvature = conductivity * partial(temperature_x, x)
    return temperature, residual, amplitude, divergence, curvature, temperature_x


def _formula_gap(model, material: ConstantMaterial, device: torch.device) -> dict[str, float]:
    x_np = np.linspace(0.05, 0.45, 128, dtype=np.float64)
    t_np = np.linspace(0.0, 0.05, 128, dtype=np.float64)
    x = torch.tensor(x_np[:, None], dtype=torch.float32, device=device, requires_grad=True)
    t = torch.tensor(t_np[:, None], dtype=torch.float32, device=device, requires_grad=True)
    temperature, residual, amplitude, divergence, curvature, _slope = component_values(model, x, t, material)
    x2 = torch.tensor(x_np[:, None], dtype=torch.float32, device=device, requires_grad=True)
    t2 = torch.tensor(t_np[:, None], dtype=torch.float32, device=device, requires_grad=True)
    reference = layer_residual(model, x2, t2, material)
    residual_gap = float((residual - reference).abs().max().detach())
    split_gap = float((residual - (amplitude - divergence)).abs().max().detach())
    curvature_gap = float((divergence - curvature).abs().max().detach())
    del temperature
    return {
        "residual_vs_layer_residual": residual_gap,
        "residual_vs_A_minus_B": split_gap,
        "divergence_vs_k_Txx": curvature_gap,
    }


def _column_sets(x: np.ndarray, interface: float) -> dict[str, np.ndarray]:
    n_left = int(np.sum(x < interface))
    if n_left < 5 or x.size - n_left < 5:
        raise RuntimeError("в каждом слое нужно не меньше пяти ячеек для пятиточечного шаблона")
    return {
        "n_left": np.asarray([n_left]),
        "scheme_3": np.concatenate((np.arange(1, n_left - 1), np.arange(n_left + 1, x.size - 1))),
        "wide_5": np.concatenate((np.arange(2, n_left - 2), np.arange(n_left + 2, x.size - 2))),
        "layer_1": np.flatnonzero(x < interface),
        "layer_2": np.flatnonzero(x > interface),
    }


def _fill_stencil(temperature: np.ndarray, columns: np.ndarray, dx: float, kind: str) -> np.ndarray:
    if columns.size == 0 or np.any(np.diff(columns) != 1):
        raise RuntimeError("шаблон ожидался на сплошном наборе столбцов; слои обрабатываются отдельно")
    out = np.full(temperature.shape, np.nan, dtype=np.float64)
    j0 = int(columns[0])
    j1 = int(columns[-1]) + 1
    if kind == "xx3":
        out[:, j0:j1] = (temperature[:, j0 - 1 : j1 - 1] - 2.0 * temperature[:, j0:j1] + temperature[:, j0 + 1 : j1 + 1]) / dx**2
    elif kind == "xx5":
        out[:, j0:j1] = (
            -temperature[:, j0 - 2 : j1 - 2]
            + 16.0 * temperature[:, j0 - 1 : j1 - 1]
            - 30.0 * temperature[:, j0:j1]
            + 16.0 * temperature[:, j0 + 1 : j1 + 1]
            - temperature[:, j0 + 2 : j1 + 2]
        ) / (12.0 * dx**2)
    elif kind == "x2":
        out[:, j0:j1] = (temperature[:, j0 + 1 : j1 + 1] - temperature[:, j0 - 1 : j1 - 1]) / (2.0 * dx)
    elif kind == "x4":
        out[:, j0:j1] = (
            temperature[:, j0 - 2 : j1 - 2]
            - 8.0 * temperature[:, j0 - 1 : j1 - 1]
            + 8.0 * temperature[:, j0 + 1 : j1 + 1]
            - temperature[:, j0 + 2 : j1 + 2]
        ) / (12.0 * dx)
    else:
        raise ValueError(kind)
    return out


def finite_difference_operators(reference, problem: TwoLayerTransient) -> dict[str, np.ndarray]:
    """Производные сохранённого поля FD. NaN там, где шаблон выходит из слоя."""
    temperature = np.asarray(reference.temperature, dtype=np.float64)
    x = np.asarray(reference.x, dtype=np.float64)
    t = np.asarray(reference.t, dtype=np.float64)
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    columns = _column_sets(x, problem.interface)
    n_left = int(columns["n_left"][0])
    backward = np.full(temperature.shape, np.nan, dtype=np.float64)
    central = np.full(temperature.shape, np.nan, dtype=np.float64)
    bdf2 = np.full(temperature.shape, np.nan, dtype=np.float64)
    backward[1:] = (temperature[1:] - temperature[:-1]) / dt
    central[1:-1] = (temperature[2:] - temperature[:-2]) / (2.0 * dt)
    bdf2[2:] = (1.5 * temperature[2:] - 2.0 * temperature[1:-1] + 0.5 * temperature[:-2]) / dt
    xx3 = np.full(temperature.shape, np.nan, dtype=np.float64)
    xx5 = np.full(temperature.shape, np.nan, dtype=np.float64)
    tx4 = np.full(temperature.shape, np.nan, dtype=np.float64)
    for name in ("layer_1", "layer_2"):
        local = columns[name]
        if name == "layer_1":
            scheme = local[(local >= 1) & (local <= n_left - 2)]
            wide = local[(local >= 2) & (local + 2 <= n_left - 1)]
        else:
            scheme = local[(local >= n_left + 1) & (local <= x.size - 2)]
            wide = local[(local - 2 >= n_left) & (local + 2 <= x.size - 1)]
        xx3 = np.where(np.isnan(xx3), _fill_stencil(temperature, scheme, dx, "xx3"), xx3)
        xx5 = np.where(np.isnan(xx5), _fill_stencil(temperature, wide, dx, "xx5"), xx5)
        tx4 = np.where(np.isnan(tx4), _fill_stencil(temperature, wide, dx, "x4"), tx4)
    conductivity = np.where(x < problem.interface, problem.conductivity_1, problem.conductivity_2).astype(np.float64)
    return {
        "backward": backward,
        "central": central,
        "bdf2": bdf2,
        "xx3": xx3,
        "xx5": xx5,
        "tx4": tx4,
        "conductivity": conductivity,
        "n_left": np.asarray([n_left]),
    }


def _scheme_audit(reference, problem: TwoLayerTransient, operators: dict[str, np.ndarray]) -> dict[str, float]:
    temperature = np.asarray(reference.temperature, dtype=np.float64)
    x = np.asarray(reference.x, dtype=np.float64)
    dx = float(reference.dx)
    dt = float(reference.dt)
    n_left = int(operators["n_left"][0])
    k = operators["conductivity"]
    interior = np.isfinite(operators["xx3"][0])
    scheme = operators["backward"][:, interior] - operators["xx3"][:, interior] * k[interior]
    scheme = scheme[1:]
    j = n_left - 1
    k_face = float(harmonic_face_conductivity(problem.conductivity_1, problem.conductivity_2, 0.5 * dx, 0.5 * dx))
    q_right = k_face * (temperature[:, j + 1] - temperature[:, j]) / dx
    q_left = problem.conductivity_1 * (temperature[:, j] - temperature[:, j - 1]) / dx
    divergence = (q_right - q_left) / dx
    face_gap = (temperature[1:, j] - temperature[:-1, j]) / dt - divergence[1:]
    crossed = (temperature[:, j + 1] - 2.0 * temperature[:, j] + temperature[:, j - 1]) / dx**2
    crossed_gap = divergence - problem.conductivity_1 * crossed
    return {
        "dx": dx,
        "dt": dt,
        "n_left": float(n_left),
        "interface_face_conductivity": k_face,
        "scheme_interior_rmse": float(np.sqrt(np.mean(np.square(scheme)))),
        "scheme_interior_max": float(np.max(np.abs(scheme))),
        "interface_cell_x": float(x[j]),
        "interface_cell_scheme_rmse": float(np.sqrt(np.mean(np.square(face_gap)))),
        "interface_cell_scheme_max": float(np.max(np.abs(face_gap))),
        "crossed_stencil_vs_flux_rmse": float(np.sqrt(np.mean(np.square(crossed_gap[1:])))),
        "valid_xx5_count": float(np.count_nonzero(np.isfinite(operators["xx5"][0]))),
        "valid_xx3_count": float(np.count_nonzero(interior)),
    }


def _region_mask(x: np.ndarray, t: np.ndarray, interface: float, *, layer: str | None, window: str | None, band: str | None) -> np.ndarray:
    time_ids = time_bin_index(t)
    distance_ids = distance_bin_index(np.abs(x - interface))
    mask = np.ones((t.size, x.size), dtype=bool)
    if layer == "layer_1":
        mask[:, x >= interface] = False
    elif layer == "layer_2":
        mask[:, x <= interface] = False
    if window is not None:
        bins = dict((name, ids) for name, ids, _label in WINDOWS)[window]
        mask[~np.isin(time_ids, bins), :] = False
    if band is not None:
        bins = dict((name, ids) for name, ids, _label in BANDS)[band]
        mask[:, ~np.isin(distance_ids, bins)] = False
    return mask


def _proxy_row(operators: dict[str, np.ndarray], x: np.ndarray, t: np.ndarray, interface: float, scope: str, mask: np.ndarray) -> dict:
    k = operators["conductivity"]
    higher = operators["central"] - operators["xx5"] * k
    proxy_time = np.abs(operators["central"] - operators["backward"])
    proxy_orders = np.abs(operators["central"] - operators["bdf2"])
    proxy_space = np.abs((operators["xx5"] - operators["xx3"]) * k)
    usable = mask & np.isfinite(operators["central"]) & np.isfinite(operators["bdf2"]) & np.isfinite(operators["xx5"]) & np.isfinite(operators["xx3"])
    count = int(np.count_nonzero(mask))
    used = int(np.count_nonzero(usable))
    def rmse(values: np.ndarray) -> float:
        if used == 0:
            return math.nan
        return float(np.sqrt(np.mean(np.square(values[usable]))))
    return {
        "scope": scope,
        "count": count,
        "usable": used,
        "coverage": float(used / count) if count else math.nan,
        "fd_higher_order_residual_rmse": rmse(higher),
        "proxy_time_backward_vs_central_rmse": rmse(proxy_time),
        "proxy_time_central_vs_bdf2_rmse": rmse(proxy_orders),
        "proxy_space_xx5_vs_xx3_rmse": rmse(proxy_space),
    }


def fd_audit(problem: TwoLayerTransient, reference) -> dict:
    operators = finite_difference_operators(reference, problem)
    scheme = _scheme_audit(reference, problem, operators)
    x = np.asarray(reference.x, dtype=np.float64)
    t = np.asarray(reference.t, dtype=np.float64)
    rows = []
    scopes = [("domain", None, None, None)]
    for layer in ("layer_1", "layer_2"):
        scopes.append((layer, layer, None, None))
        for window, _bins, _label in WINDOWS:
            scopes.append((f"{layer}_{window}", layer, window, None))
        for band, _bins, _label in BANDS:
            scopes.append((f"{layer}_{band}", layer, None, band))
    scopes.append(("layer_1_X1_W3", "layer_1", "W3", "X1"))
    for scope, layer, window, band in scopes:
        mask = _region_mask(x, t, problem.interface, layer=layer, window=window, band=band)
        rows.append(_proxy_row(operators, x, t, problem.interface, scope, mask))
    x1 = x[(x < problem.interface) & (np.abs(x - problem.interface) < 0.005)]
    wide = x[np.isfinite(operators["xx5"][0])]
    x1_wide = [float(value) for value in x1 if np.any(np.isclose(wide, value, atol=1e-12, rtol=0.0))]
    audit = {
        "scheme": "conservative backward Euler, cell centers, flux q = k_face (T_right - T_left) / dx",
        "time_order": "backward difference is first order at t_n; central and BDF2 are the independent second-order estimates",
        "space_order": "3-point second derivative is the operator the scheme enforces inside a layer; 5-point is the independent estimate",
        "interface": "a stencil that crosses x=0.5 is not used; the interface-adjacent cell has no 3-point or 5-point reference",
        "acceptance_rule": {
            "coverage_min": COVERAGE_MIN,
            "proxy_fraction_of_pinn_gap": PROXY_FRACTION,
            "text": "эталон принимается, если покрытие не меньше 0.5, strong-form остаток FD на центральной и пятиточечной оценках меньше 0.1 RMSE невязки PINN, расхождение central и BDF2 меньше 0.1 разности A, а расхождение 5- и 3-точечных T_xx меньше 0.1 разности B. Разность backward и central в порог не входит: это погрешность схемы, а не выбранной оценки.",
        },
        "scheme_check": scheme,
        "x1_layer_1": [float(value) for value in x1],
        "x1_with_5_point": x1_wide,
        "regions": rows,
    }
    return audit


def _published_targets(spec: dict) -> dict[str, float]:
    seed = int(spec["seed"])
    level = spec["level"]
    if spec["experiment"] == "E4.19":
        payload = _read_json(_experiments() / "E4.19" / "evaluation" / f"seed_{seed}_{level}.json")
        extra = _read_json(_experiments() / "E4.20" / "evaluation" / f"seed_{seed}_{level}.json")
        temperature = math.nan
        for row in extra["temperature_regions"]:
            if row.get("partition") == "layer_1_W3_band" and row.get("name") == "X1":
                temperature = float(row["rmse"])
        return {
            "target_rmse": float(payload["target_rmse"]),
            "strong_form_rmse": float(payload["strong_form_rmse"]),
            "layer_1_rmse": float(payload["layer_1_rmse"]),
            "layer_2_rmse": float(payload["layer_2_rmse"]),
            "headline_relative_l2": float(payload["relative_l2"]),
            "full_grid_relative_l2": float(extra["full_grid_relative_l2"]),
            "temperature_target_rmse": temperature,
            "fingerprint": str(payload["fingerprint"]),
        }
    payload = _read_json(_experiments() / "E4.18" / "evaluation" / "models" / f"{spec['experiment']}_seed_{seed}.json")
    grid = payload["grids"]["800x4001"]
    return {
        "target_rmse": float(grid["target_layer_1"]),
        "strong_form_rmse": float(grid["strong_form_rmse"]),
        "layer_1_rmse": float(grid["layer_1_rmse"]),
        "layer_2_rmse": float(grid["layer_2_rmse"]),
        "headline_relative_l2": float(payload["headline"]["relative_l2"]),
        "full_grid_relative_l2": math.nan,
        "temperature_target_rmse": math.nan,
        "fingerprint": str(payload["fingerprint"]),
    }


def preflight() -> bool:
    _disable_tf32()
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    problem = TwoLayerTransient()
    reference = _load_reference(problem)
    x = np.asarray(reference.x, dtype=np.float64)
    t = np.asarray(reference.t, dtype=np.float64)
    centers = uniform_cell_centers(800, problem.x_left, problem.x_right)
    times = uniform_times(4001, problem.t_min, problem.t_final)
    add("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "нет CUDA")
    add("tf32", not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "matmul и cudnn выключены")
    add("fd_shape", reference.temperature.shape == (4001, 800) and x.shape == (800,) and t.shape == (4001,), str(reference.temperature.shape))
    add("fd_axes", np.allclose(x, centers, atol=1e-12, rtol=0) and np.allclose(t, times, atol=1e-12, rtol=0), "центры 800 и linspace 4001")
    add("interface_not_in_cells", not np.any(np.abs(x - problem.interface) <= 1e-12), f"стык {problem.interface}")
    add(
        "coefficients",
        problem.conductivity_1 == 1.0 and problem.conductivity_2 == 5.0 and problem.density_1 == problem.density_2 == 1.0 and problem.specific_heat_1 == problem.specific_heat_2 == 1.0,
        "k=1/5, rho=c=1",
    )
    fd_hash = _sha256(_fd_path())
    add("fd_file", _fd_path().is_file(), fd_hash)
    operators = finite_difference_operators(reference, problem)
    scheme = _scheme_audit(reference, problem, operators)
    add("fd_scheme_identity", scheme["scheme_interior_rmse"] < SCHEME_RMSE_LIMIT and scheme["interface_cell_scheme_rmse"] < SCHEME_RMSE_LIMIT, f"interior {scheme['scheme_interior_rmse']:.3e}, face cell {scheme['interface_cell_scheme_rmse']:.3e}")
    audit = fd_audit(problem, reference)
    _write_json(_artifact() / "preflight" / "fd_derivative_audit.json", audit)
    points = _points_path()
    add("collocation_file", points.is_file(), _sha256(points) if points.is_file() else "нет файла")
    device = torch.device("cpu")
    fingerprints = []
    shapes = None
    formula = None
    for spec in _models():
        path = spec["checkpoint"]
        train_path = path.parent / "train.json"
        exists = path.is_file() and train_path.is_file()
        train = _read_json(train_path) if train_path.is_file() else {}
        lam = float(train.get("coefficients", {}).get("lambda_local", math.nan))
        state = torch.load(path, map_location="cpu", weights_only=False) if path.is_file() else {}
        model_1, model_2 = _fresh_pair(problem, device, state) if path.is_file() else (None, None)
        if model_1 is not None:
            model_1.eval()
            model_2.eval()
            fingerprint = _pair_fingerprint(model_1, model_2)
            published = _published_targets(spec)
            current_shapes = _shapes(model_1, model_2)
            if shapes is None:
                shapes = current_shapes
                formula = _formula_gap(model_1, _materials(problem)[0], device)
            add(f"{spec['tag']}_fingerprint", fingerprint == train.get("final_fingerprint") == published["fingerprint"], fingerprint[:16])
            add(f"{spec['tag']}_lambda", lam == spec["lambda_local"], f"{lam:.8e}")
            add(f"{spec['tag']}_architecture", current_shapes == shapes, f"{len(current_shapes)} тензоров")
            x_probe = torch.linspace(0.02, 0.48, 16, dtype=torch.float32).reshape(-1, 1)
            t0 = torch.zeros_like(x_probe)
            with torch.no_grad():
                initial_gap = float((model_1(x_probe, t0) - torch.sin(math.pi * x_probe)).abs().max())
            add(f"{spec['tag']}_initial", initial_gap <= 1e-6, f"{initial_gap:.3e}")
            fingerprints.append(
                {
                    "experiment": spec["experiment"],
                    "seed": spec["seed"],
                    "level": spec["level"],
                    "tag": spec["tag"],
                    "checkpoint": str(path),
                    "checkpoint_sha256_before": _sha256(path),
                    "checkpoint_sha256_after": None,
                    "fingerprint": fingerprint,
                    "config_sha256": _sha256(_experiments() / spec["experiment"] / "config" / "experiment_config.json"),
                    "lambda_local": lam,
                    "architecture": "MultichannelLayer, T=sin(pi x)+t N(x, tau_linear, tau_log), MLP 3x64 tanh, 4 hidden layers",
                    "state_shapes": current_shapes,
                    "collocation_file": str(points),
                    "collocation_sha256": _sha256(points),
                    "collocation_used_for_metrics": False,
                    "evaluation_grid": "FD cell centers 800 x uniform time 4001",
                    "initial_gap": initial_gap,
                }
            )
        else:
            add(spec["tag"], False, "checkpoint не найден")
    add(
        "formula",
        formula is not None and formula["residual_vs_layer_residual"] <= FORMULA_ATOL and formula["divergence_vs_k_Txx"] <= FORMULA_ATOL,
        str(formula),
    )
    failed = [item["name"] for item in checks if not item["passed"]]
    _write_json(
        _artifact() / "config" / "experiment_config.json",
        {
            "experiment": "E4.21",
            "training": False,
            "grid": "800x4001",
            "unchanged_ratio": [UNCHANGED_LOW, UNCHANGED_HIGH],
            "field_axes": ["target cell X1xW3 layer 1 temperature RMSE", "full-grid relative L2"],
            "mixed_if_field_axes_disagree": True,
            "derivative_coverage_min": COVERAGE_MIN,
            "derivative_proxy_fraction": PROXY_FRACTION,
            "correlations": "descriptive only, no p-values",
            "quadrant_threshold": "median of |r| and |e| inside the same scope",
            "seeds": [dict(item) for item in PAIRS],
        },
    )
    _write_json(_artifact() / "preflight" / "fingerprints.json", {"fd_reference_sha256": fd_hash, "formula": formula, "models": fingerprints})
    _write_json(_artifact() / "preflight" / "preflight.json", {"status": "fail" if failed else "pass", "failed": failed, "checks": checks, "scheme": scheme})
    lines = [
        "# E4.21. Preflight",
        "",
        "Обучения не было. Checkpoint не перезаписывались.",
        "",
        f"Статус: {'fail' if failed else 'pass'}.",
        "",
        "FD-эталон лежит на центрах 800 ячеек и на 4001 равномерном моменте. Это консервативный backward Euler. Внутри слоя, кроме приграничной и пристыковой ячеек, трёхточечная вторая производная совпадает с дивергенцией потока схемы. Пятиточечный шаблон и центральная разность по времени — отдельные оценки. Через стык шаблон не проводится.",
        "",
        f"Невязка схемы на внутренних ячейках: RMSE {scheme['scheme_interior_rmse']:.3e}, максимум {scheme['scheme_interior_max']:.3e}.",
        f"Пристыковая ячейка x={scheme['interface_cell_x']:.6f}: невязка схемы RMSE {scheme['interface_cell_scheme_rmse']:.3e}. Расхождение потока схемы с трёхточечным шаблоном, перешагнувшим стык: RMSE {scheme['crossed_stencil_vs_flux_rmse']:.3e}.",
        "",
        "Формула сети — `layer_residual`: ρ c T_t − ∂x(k T_x). Для постоянной k дивергенция сверяется с k T_xx.",
        "",
        "Правило класса записано до пересчёта поля. Отношение в [0.95, 1.05] — без изменения. Если целевая ячейка температуры и полная relative L2 смотрят в разные стороны, класс mixed_or_inconclusive.",
        "",
        "Производная FD принимается эталоном только на точках, где пятиточечный шаблон не выходит из слоя и есть и центральная разность, и BDF2. Порог: покрытие не меньше 0.5, остаток FD на этих оценках меньше 0.1 RMSE невязки PINN, расхождение двух оценок времени меньше 0.1 разности A, расхождение двух оценок кривизны меньше 0.1 разности B. Пристыковая ячейка в эталон не входит. Разность backward Euler и центральной разности записывается, но порог по ней не ставится.",
        "",
    ]
    if formula is not None:
        lines.append(
            "Зазор формулы на 128 точках CPU: "
            f"к layer_residual {formula['residual_vs_layer_residual']:.3e}, "
            f"к A−B {formula['residual_vs_A_minus_B']:.3e}, "
            f"∂x(k T_x) к k T_xx {formula['divergence_vs_k_Txx']:.3e}."
        )
        lines.append("")
    if failed:
        lines.append("Не пройдено: " + ", ".join(failed))
    (_artifact() / "preflight" / "preflight.md").parent.mkdir(parents=True, exist_ok=True)
    (_artifact() / "preflight" / "preflight.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"preflight {'pass' if not failed else 'fail'}", flush=True)
    return not failed


def _require_preflight() -> None:
    path = _artifact() / "preflight" / "preflight.json"
    if not path.is_file() or _read_json(path)["status"] != "pass":
        raise RuntimeError("preflight не пройден")


def _components_on_grid(model, material, x: np.ndarray, time: np.ndarray, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    time_grid, space_grid = np.meshgrid(time, x, indexing="ij")
    flat_x = np.ascontiguousarray(space_grid.reshape(-1))
    flat_t = np.ascontiguousarray(time_grid.reshape(-1))
    count = flat_x.size
    temperature = np.empty(count, dtype=np.float64)
    residual = np.empty(count, dtype=np.float64)
    amplitude = np.empty(count, dtype=np.float64)
    divergence = np.empty(count, dtype=np.float64)
    curvature = np.empty(count, dtype=np.float64)
    slope = np.empty(count, dtype=np.float64)
    checked = False
    for start in range(0, count, BATCH):
        stop = min(start + BATCH, count)
        x_tensor = torch.tensor(flat_x[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
        t_tensor = torch.tensor(flat_t[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
        values = component_values(model, x_tensor, t_tensor, material)
        if not checked:
            x_copy = torch.tensor(flat_x[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
            t_copy = torch.tensor(flat_t[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
            reference = layer_residual(model, x_copy, t_copy, material)
            gap = float((values[1] - reference).abs().max().detach())
            if gap > FORMULA_ATOL:
                raise RuntimeError(f"компоненты разошлись с layer_residual на {gap:.3e}")
            checked = True
            del reference, x_copy, t_copy
        for bucket, tensor in zip((temperature, residual, amplitude, divergence, curvature, slope), values, strict=True):
            bucket[start:stop] = tensor.detach().cpu().numpy().reshape(-1)
        del values, x_tensor, t_tensor
    shape = time_grid.shape
    return {
        "temperature": temperature.reshape(shape),
        "residual": residual.reshape(shape),
        "A": amplitude.reshape(shape),
        "B": divergence.reshape(shape),
        "B_explicit": curvature.reshape(shape),
        "Tx": slope.reshape(shape),
    }


def _moment_record(amplitude: np.ndarray, divergence: np.ndarray, scope: str) -> dict[str, float | str]:
    left = np.asarray(amplitude, dtype=np.float64).ravel()
    right = np.asarray(divergence, dtype=np.float64).ravel()
    residual = left - right
    mean_left = float(left.mean())
    mean_right = float(right.mean())
    mean_product = float(np.mean(left * right))
    covariance = mean_product - mean_left * mean_right
    variance_left = float(np.mean(left * left) - mean_left**2)
    variance_right = float(np.mean(right * right) - mean_right**2)
    correlation = covariance / math.sqrt(variance_left * variance_right) if variance_left > 0.0 and variance_right > 0.0 else math.nan
    mean_residual_square = float(np.mean(np.square(residual)))
    identity = mean_residual_square - (float(np.mean(left * left)) + float(np.mean(right * right)) - 2.0 * mean_product)
    return {
        "scope": scope,
        "count": float(left.size),
        "rmse_A": float(math.sqrt(np.mean(left * left))),
        "rmse_B": float(math.sqrt(np.mean(right * right))),
        "rmse_r": float(math.sqrt(mean_residual_square)),
        "mean_A": mean_left,
        "mean_B": mean_right,
        "mean_r": float(residual.mean()),
        "mean_A2": float(np.mean(left * left)),
        "mean_B2": float(np.mean(right * right)),
        "mean_AB": mean_product,
        "mean_r2": mean_residual_square,
        "cov_AB": covariance,
        "corr_AB": correlation,
        "identity_gap": identity,
    }


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or not math.isfinite(denom):
        return math.nan
    return float(np.dot(a, b) / denom)


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    from scipy.stats import rankdata

    return _pearson(rankdata(np.asarray(left, dtype=np.float64).ravel()), rankdata(np.asarray(right, dtype=np.float64).ravel()))


def _quadrants(residual: np.ndarray, error: np.ndarray) -> dict[str, float]:
    abs_r = np.abs(np.asarray(residual, dtype=np.float64).ravel())
    abs_e = np.abs(np.asarray(error, dtype=np.float64).ravel())
    split_r = float(np.median(abs_r))
    split_e = float(np.median(abs_e))
    high_r = abs_r >= split_r
    high_e = abs_e >= split_e
    count = float(abs_r.size)
    return {
        "threshold_abs_residual": split_r,
        "threshold_abs_temperature": split_e,
        "high_residual_low_temperature": float(np.count_nonzero(high_r & ~high_e) / count),
        "low_residual_high_temperature": float(np.count_nonzero(~high_r & high_e) / count),
        "both_high": float(np.count_nonzero(high_r & high_e) / count),
        "both_low": float(np.count_nonzero(~high_r & ~high_e) / count),
    }


def _correlation_row(scope: str, residual: np.ndarray, error: np.ndarray) -> dict:
    residual_flat = np.asarray(residual, dtype=np.float64).ravel()
    error_flat = np.asarray(error, dtype=np.float64).ravel()
    quadrants = _quadrants(residual_flat, error_flat)
    return {
        "scope": scope,
        "count": float(residual_flat.size),
        "pearson_abs": _pearson(np.abs(residual_flat), np.abs(error_flat)),
        "spearman_abs": _spearman(np.abs(residual_flat), np.abs(error_flat)),
        "pearson_signed": _pearson(residual_flat, error_flat),
        "spearman_signed": _spearman(residual_flat, error_flat),
        **quadrants,
    }


def _breakdown_rows(values: np.ndarray, error: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float, layer: str) -> tuple[list, list, list]:
    time_ids = time_bin_index(t)
    distance_ids = distance_bin_index(np.abs(x - interface))
    temporal = []
    spatial = []
    crossed = []
    for name, bins, label in WINDOWS:
        mask = np.isin(time_ids, bins)
        temporal.append({"layer": layer, "window": name, "window_label": label, "residual": _stats(values[mask]), "temperature": _stats(error[mask])})
    for name, bins, label in BANDS:
        mask = np.isin(distance_ids, bins)
        spatial.append({"layer": layer, "band": name, "band_label": label, "residual": _stats(values[:, mask]), "temperature": _stats(error[:, mask])})
    for time_name, time_bins, time_label in WINDOWS:
        time_mask = np.isin(time_ids, time_bins)
        for band_name, band_bins, band_label in BANDS:
            band_mask = np.isin(distance_ids, band_bins)
            block_r = values[np.ix_(time_mask, band_mask)]
            block_e = error[np.ix_(time_mask, band_mask)]
            crossed.append(
                {
                    "layer": layer,
                    "window": time_name,
                    "window_label": time_label,
                    "band": band_name,
                    "band_label": band_label,
                    "residual": _stats(block_r),
                    "temperature": _stats(block_e),
                }
            )
    return temporal, spatial, crossed


def _derivative_scope(scope: str, amplitude, divergence, slope, error_t, error_x, error_xx, operators, x_layer, full_x, t, interface, layer: str) -> dict:
    columns = np.flatnonzero(full_x < interface) if layer == "layer_1" else np.flatnonzero(full_x > interface)
    if not np.allclose(full_x[columns], x_layer, atol=1e-12, rtol=0):
        raise RuntimeError("координаты слоя не совпали со столбцами FD")
    mask = _scope_mask_layer(scope, x_layer, t, interface, layer)
    central = operators["central"][:, columns]
    bdf2 = operators["bdf2"][:, columns]
    backward = operators["backward"][:, columns]
    xx5 = operators["xx5"][:, columns]
    xx3 = operators["xx3"][:, columns]
    tx4 = operators["tx4"][:, columns]
    k = operators["conductivity"][columns]
    usable = mask & np.isfinite(central) & np.isfinite(bdf2) & np.isfinite(xx5) & np.isfinite(xx3) & np.isfinite(tx4)
    count = int(np.count_nonzero(mask))
    used = int(np.count_nonzero(usable))
    coverage = float(used / count) if count else math.nan

    def rmse(values: np.ndarray) -> float:
        if used == 0:
            return math.nan
        return float(np.sqrt(np.mean(np.square(values[usable]))))

    gap_a = rmse(amplitude - central)
    gap_b = rmse(divergence - xx5 * k)
    gap_x = rmse(slope - tx4)
    proxy_time = rmse(np.abs(central - backward))
    proxy_orders = rmse(np.abs(central - bdf2))
    proxy_space = rmse(np.abs((xx5 - xx3) * k))
    higher = rmse(central - xx5 * k)
    residual_rmse = rmse(amplitude - divergence)
    # Разность backward и central — погрешность схемы первого порядка, не погрешность
    # центральной оценки. В порог она не входит и сохраняется отдельным полем.
    accepted = (
        used > 0
        and coverage + 1e-15 >= COVERAGE_MIN
        and math.isfinite(higher)
        and math.isfinite(gap_a)
        and math.isfinite(gap_b)
        and higher < PROXY_FRACTION * residual_rmse
        and proxy_orders < PROXY_FRACTION * gap_a
        and proxy_space < PROXY_FRACTION * gap_b
    )
    stats_t = _stats((slope * 0.0 + (amplitude - central))[usable]) if used else _stats(np.asarray([]))
    stats_x = _stats((slope - tx4)[usable]) if used else _stats(np.asarray([]))
    stats_xx = _stats((divergence / k - xx5)[usable]) if used else _stats(np.asarray([]))
    return {
        "scope": scope,
        "layer": layer,
        "count": float(count),
        "usable": float(used),
        "coverage": coverage,
        "reference_accepted": bool(accepted),
        "gap_A_rmse": gap_a,
        "gap_B_rmse": gap_b,
        "gap_Tx_rmse": gap_x,
        "proxy_time_rmse": proxy_time,
        "proxy_time_orders_rmse": proxy_orders,
        "proxy_space_rmse": proxy_space,
        "fd_higher_order_residual_rmse": higher,
        "pinn_residual_rmse_on_usable": residual_rmse,
        "temperature_t_rmse": stats_t["rmse"],
        "temperature_t_mae": stats_t["mae"],
        "temperature_t_p95": stats_t["p95"],
        "temperature_t_p99": stats_t["p99"],
        "temperature_t_max": stats_t["max_abs"],
        "temperature_x_rmse": stats_x["rmse"],
        "temperature_x_mae": stats_x["mae"],
        "temperature_x_p95": stats_x["p95"],
        "temperature_x_p99": stats_x["p99"],
        "temperature_x_max": stats_x["max_abs"],
        "temperature_xx_rmse": stats_xx["rmse"],
        "temperature_xx_mae": stats_xx["mae"],
        "temperature_xx_p95": stats_xx["p95"],
        "temperature_xx_p99": stats_xx["p99"],
        "temperature_xx_max": stats_xx["max_abs"],
    }


def _scope_mask_layer(scope: str, x: np.ndarray, t: np.ndarray, interface: float, layer: str) -> np.ndarray:
    mask = np.ones((t.size, x.size), dtype=bool)
    if scope in {layer, "domain"}:
        return mask
    if scope.endswith("_X1_W3") or scope == "target":
        return _region_mask(x, t, interface, layer=None, window="W3", band="X1")
    for window, _bins, _label in WINDOWS:
        if scope.endswith("_" + window) and "X" not in scope.split("_")[-1]:
            return _region_mask(x, t, interface, layer=None, window=window, band=None)
    for band, _bins, _label in BANDS:
        if scope.endswith("_" + band):
            return _region_mask(x, t, interface, layer=None, window=None, band=band)
    raise ValueError(scope)


def evaluate(force: bool) -> None:
    _require_preflight()
    _disable_tf32()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA нужна для той же невязки, что в E4.19 и E4.20")
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    reference = _load_reference(problem)
    materials = _materials(problem)
    x = np.asarray(reference.x, dtype=np.float64)
    t = np.asarray(reference.t, dtype=np.float64)
    operators = finite_difference_operators(reference, problem)
    before = {item["tag"]: item for item in _read_json(_artifact() / "preflight" / "fingerprints.json")["models"]}
    for spec in _models():
        destination = _artifact() / "evaluation" / "models" / f"{spec['tag']}.json"
        array_path = _artifact() / "evaluation" / "arrays" / f"{spec['tag']}.npz"
        if destination.is_file() and array_path.is_file() and not force:
            print(f"оценка {spec['tag']} уже есть", flush=True)
            continue
        path = spec["checkpoint"]
        sha_before = _sha256(path)
        if sha_before != before[spec["tag"]]["checkpoint_sha256_before"]:
            raise RuntimeError(f"{spec['tag']}: checkpoint уже не тот, что в preflight")
        published = _published_targets(spec)
        model_1, model_2 = _fresh_pair(problem, device, torch.load(path, map_location="cpu", weights_only=False))
        model_1.eval()
        model_2.eval()
        fingerprint = _pair_fingerprint(model_1, model_2)
        if fingerprint != published["fingerprint"]:
            raise RuntimeError(f"{spec['tag']}: fingerprint не совпал с опубликованным")
        snap_1, snap_2 = _snapshot(model_1, model_2)
        print(f"считаю {spec['tag']}", flush=True)
        x1 = x[x < problem.interface]
        x2 = x[x > problem.interface]
        fields_1 = _components_on_grid(model_1, materials[0], x1, t, device)
        fields_2 = _components_on_grid(model_2, materials[1], x2, t, device)
        curvature_gap = max(
            float(np.max(np.abs(fields_1["B"] - fields_1["B_explicit"]))),
            float(np.max(np.abs(fields_2["B"] - fields_2["B_explicit"]))),
        )
        error_1 = fields_1["temperature"] - reference.temperature[:, x < problem.interface]
        error_2 = fields_2["temperature"] - reference.temperature[:, x > problem.interface]
        predicted = np.empty_like(reference.temperature)
        predicted[:, x < problem.interface] = fields_1["temperature"]
        predicted[:, x > problem.interface] = fields_2["temperature"]
        domain = field_metrics(predicted, reference.temperature)
        temporal_1, spatial_1, crossed_1 = _breakdown_rows(fields_1["residual"], error_1, x1, t, problem.interface, "layer_1")
        temporal_2, spatial_2, crossed_2 = _breakdown_rows(fields_2["residual"], error_2, x2, t, problem.interface, "layer_2")
        target = next(row for row in crossed_1 if row["window"] == "W3" and row["band"] == "X1")
        strong = mean_layer_rmse(_stats(fields_1["residual"])["rmse"], _stats(fields_2["residual"])["rmse"])
        target_gap = abs(target["residual"]["rmse"] - published["target_rmse"])
        strong_gap = abs(strong - published["strong_form_rmse"])
        field_gap = abs(domain.relative_l2 - published["full_grid_relative_l2"]) if math.isfinite(published["full_grid_relative_l2"]) else math.nan
        temperature_gap = abs(target["temperature"]["rmse"] - published["temperature_target_rmse"]) if math.isfinite(published["temperature_target_rmse"]) else math.nan
        if target_gap > TARGET_GAP_LIMIT or strong_gap > STRONG_GAP_LIMIT or (math.isfinite(field_gap) and field_gap > FIELD_GAP_LIMIT):
            raise RuntimeError(f"{spec['tag']}: зазор target {target_gap:.3e}, strong {strong_gap:.3e}, field {field_gap:.3e}")
        moments = []
        correlations = []
        derivatives = []
        for layer, fields, error, x_layer in (
            ("layer_1", fields_1, error_1, x1),
            ("layer_2", fields_2, error_2, x2),
        ):
            moments.append(_moment_record(fields["A"], fields["B"], layer))
            correlations.append(_correlation_row(layer, fields["residual"], error))
            derivatives.append(_derivative_scope(layer, fields["A"], fields["B"], fields["Tx"], None, None, None, operators, x_layer, x, t, problem.interface, layer))
            for window, _bins, _label in WINDOWS:
                mask = _region_mask(x_layer, t, problem.interface, layer=None, window=window, band=None)
                moments.append(_moment_record(fields["A"][mask], fields["B"][mask], f"{layer}_{window}"))
                correlations.append(_correlation_row(f"{layer}_{window}", fields["residual"][mask], error[mask]))
                derivatives.append(_derivative_scope(f"{layer}_{window}", fields["A"], fields["B"], fields["Tx"], None, None, None, operators, x_layer, x, t, problem.interface, layer))
            for band, _bins, _label in BANDS:
                mask = _region_mask(x_layer, t, problem.interface, layer=None, window=None, band=band)
                moments.append(_moment_record(fields["A"][mask], fields["B"][mask], f"{layer}_{band}"))
                correlations.append(_correlation_row(f"{layer}_{band}", fields["residual"][mask], error[mask]))
                derivatives.append(_derivative_scope(f"{layer}_{band}", fields["A"], fields["B"], fields["Tx"], None, None, None, operators, x_layer, x, t, problem.interface, layer))
        target_mask = _region_mask(x1, t, problem.interface, layer=None, window="W3", band="X1")
        moments.append(_moment_record(fields_1["A"][target_mask], fields_1["B"][target_mask], "layer_1_X1_W3"))
        correlations.append(_correlation_row("layer_1_X1_W3", fields_1["residual"][target_mask], error_1[target_mask]))
        derivatives.append(_derivative_scope("layer_1_X1_W3", fields_1["A"], fields_1["B"], fields_1["Tx"], None, None, None, operators, x1, x, t, problem.interface, "layer_1"))
        coupling = interface_coupling(model_1, model_2, problem, uniform_times(8001, problem.t_min, problem.t_final), device)
        coupling_fd = interface_coupling(model_1, model_2, problem, t, device)
        fd_file = np.load(_fd_path())
        fd_temperature = np.asarray(fd_file["interface_temperature"], dtype=np.float64) if "interface_temperature" in fd_file.files else None
        fd_flux = np.asarray(fd_file["interface_flux"], dtype=np.float64) if "interface_flux" in fd_file.files else None
        series = coupling_fd["series"]
        interface_fd = {}
        if fd_temperature is not None and fd_temperature.shape == t.shape:
            midpoint = 0.5 * (series["temperature_1"] + series["temperature_2"])
            interface_fd["temperature_vs_fd_rmse"] = float(np.sqrt(np.mean(np.square(midpoint - fd_temperature))))
            interface_fd["temperature_jump_vs_fd_gap"] = float(np.max(np.abs(series["temperature_1"] - series["temperature_2"])))
        if fd_flux is not None and fd_flux.shape == t.shape:
            flux_mean = 0.5 * (series["flux_1"] + series["flux_2"])
            interface_fd["flux_mean_vs_fd_rmse"] = float(np.sqrt(np.mean(np.square(flux_mean - fd_flux))))
            interface_fd["flux_1_vs_fd_rmse"] = float(np.sqrt(np.mean(np.square(series["flux_1"] - fd_flux))))
            interface_fd["flux_2_vs_fd_rmse"] = float(np.sqrt(np.mean(np.square(series["flux_2"] - fd_flux))))
        energy = layer_balance_rows(model_1, model_2, problem, device, order=8)
        parameter_gap = max(_state_gap(snap_1, model_1), _state_gap(snap_2, model_2))
        sha_after = _sha256(path)
        if sha_after != sha_before or parameter_gap != 0.0 or _pair_fingerprint(model_1, model_2) != fingerprint:
            raise RuntimeError(f"{spec['tag']}: оценка изменила модель или файл")
        full_error = np.empty_like(reference.temperature, dtype=np.float32)
        full_residual = np.empty_like(full_error)
        full_a = np.empty_like(full_error)
        full_b = np.empty_like(full_error)
        full_error[:, x < problem.interface] = error_1.astype(np.float32)
        full_error[:, x > problem.interface] = error_2.astype(np.float32)
        full_residual[:, x < problem.interface] = fields_1["residual"].astype(np.float32)
        full_residual[:, x > problem.interface] = fields_2["residual"].astype(np.float32)
        full_a[:, x < problem.interface] = fields_1["A"].astype(np.float32)
        full_a[:, x > problem.interface] = fields_2["A"].astype(np.float32)
        full_b[:, x < problem.interface] = fields_1["B"].astype(np.float32)
        full_b[:, x > problem.interface] = fields_2["B"].astype(np.float32)
        rmse_temperature = np.column_stack((np.sqrt(np.mean(np.square(error_1), axis=1)), np.sqrt(np.mean(np.square(error_2), axis=1))))
        rmse_residual = np.column_stack(
            (np.sqrt(np.mean(np.square(fields_1["residual"]), axis=1)), np.sqrt(np.mean(np.square(fields_2["residual"]), axis=1)))
        )
        mean_signed = np.column_stack((np.mean(error_1, axis=1), np.mean(error_2, axis=1)))
        array_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            array_path,
            x=x,
            t=t,
            error=full_error,
            residual=full_residual,
            A=full_a,
            B=full_b,
            rmse_temperature=rmse_temperature.astype(np.float32),
            rmse_residual=rmse_residual.astype(np.float32),
            mean_signed_temperature=mean_signed.astype(np.float32),
        )
        interface_path = _artifact() / "evaluation" / "arrays" / f"interface_{spec['tag']}.npz"
        np.savez_compressed(
            interface_path,
            t=np.asarray(coupling["series"]["t"]),
            temperature_jump=np.asarray(coupling["series"]["temperature_1"] - coupling["series"]["temperature_2"]),
            flux_jump=np.asarray(coupling["series"]["flux_1"] - coupling["series"]["flux_2"]),
        )
        field_rows = []
        for layer, error in (("layer_1", error_1), ("layer_2", error_2), ("domain", predicted - reference.temperature)):
            field_rows.append({"layer": layer, "window": "all", "band": "all", **_stats(error)})
        for row in temporal_1 + temporal_2:
            field_rows.append({"layer": row["layer"], "window": row["window"], "band": "all", **row["temperature"]})
        for row in spatial_1 + spatial_2:
            field_rows.append({"layer": row["layer"], "window": "all", "band": row["band"], **row["temperature"]})
        for row in crossed_1 + crossed_2:
            field_rows.append({"layer": row["layer"], "window": row["window"], "band": row["band"], **row["temperature"]})
        residual_rows = []
        for layer, values in (("layer_1", fields_1["residual"]), ("layer_2", fields_2["residual"])):
            residual_rows.append({"layer": layer, "window": "all", "band": "all", **_stats(values)})
        for row in temporal_1 + temporal_2:
            residual_rows.append({"layer": row["layer"], "window": row["window"], "band": "all", **row["residual"]})
        for row in spatial_1 + spatial_2:
            residual_rows.append({"layer": row["layer"], "window": "all", "band": row["band"], **row["residual"]})
        for row in crossed_1 + crossed_2:
            residual_rows.append({"layer": row["layer"], "window": row["window"], "band": row["band"], **row["residual"]})
        payload = {
            "experiment": spec["experiment"],
            "seed": spec["seed"],
            "level": spec["level"],
            "tag": spec["tag"],
            "lambda_local": spec["lambda_local"],
            "fingerprint": fingerprint,
            "checkpoint": str(path),
            "checkpoint_sha256_before": sha_before,
            "checkpoint_sha256_after": sha_after,
            "parameter_gap": parameter_gap,
            "curvature_gap": curvature_gap,
            "target_gap": target_gap,
            "strong_gap": strong_gap,
            "full_grid_relative_l2_gap": field_gap,
            "temperature_target_gap": temperature_gap,
            "strong_form_rmse": strong,
            "layer_1_rmse": _stats(fields_1["residual"])["rmse"],
            "layer_2_rmse": _stats(fields_2["residual"])["rmse"],
            "relative_l2": domain.relative_l2,
            "field_mae": domain.mae,
            "field_rmse": domain.rmse,
            "field_max": domain.max_abs,
            "temperature_sse": float(np.sum(np.square(predicted - reference.temperature))),
            "field_rows": field_rows,
            "residual_rows": residual_rows,
            "moments": moments,
            "correlations": correlations,
            "derivatives": derivatives,
            "interface_8001": {key: float(coupling["summary"][key]) for key in ("temperature_jump_rmse", "temperature_jump_max", "temperature_jump_mean_abs", "flux_mismatch_rmse", "flux_mismatch_max", "flux_mismatch_mean_abs")},
            "interface_fd_grid": interface_fd,
            "energy": energy,
            "published": published,
        }
        _write_json(destination, payload)
        print(
            f"{spec['tag']}: target {target['residual']['rmse']:.6g} зазор {target_gap:.3e}, "
            f"T {target['temperature']['rmse']:.6g}, L2 {domain.relative_l2:.6g}, B−kTxx {curvature_gap:.3e}",
            flush=True,
        )
        del model_1, model_2, fields_1, fields_2, predicted
        torch.cuda.empty_cache()
    assemble()


def _load_models() -> list[dict]:
    rows = []
    for spec in _models():
        path = _artifact() / "evaluation" / "models" / f"{spec['tag']}.json"
        if not path.is_file():
            raise RuntimeError(f"нет оценки {spec['tag']}")
        rows.append(_read_json(path))
    return rows


def _flatten_metric(prefix: str, row: dict, stats: dict) -> dict:
    return {**row, **{f"{prefix}_{key}" if False else key: value for key, value in stats.items()}}


def assemble() -> None:
    models = _load_models()
    field_rows = []
    residual_rows = []
    derivative_rows = []
    temporal_rows = []
    spatial_rows = []
    crossed_rows = []
    correlation_rows = []
    interface_rows = []
    energy_rows = []
    moment_rows = []
    for model in models:
        identity = {"experiment": model["experiment"], "seed": model["seed"], "level": model["level"], "tag": model["tag"]}
        for row in model["field_rows"]:
            field_rows.append({**identity, **row})
            if row["window"] != "all" and row["band"] == "all":
                temporal_rows.append({**identity, "quantity": "temperature", **row})
            elif row["window"] == "all" and row["band"] != "all":
                spatial_rows.append({**identity, "quantity": "temperature", **row})
            elif row["window"] != "all":
                crossed_rows.append({**identity, "quantity": "temperature", **row})
        for row in model["residual_rows"]:
            residual_rows.append({**identity, **row})
            if row["window"] != "all" and row["band"] == "all":
                temporal_rows.append({**identity, "quantity": "residual", **row})
            elif row["window"] == "all" and row["band"] != "all":
                spatial_rows.append({**identity, "quantity": "residual", **row})
            elif row["window"] != "all":
                crossed_rows.append({**identity, "quantity": "residual", **row})
        for row in model["derivatives"]:
            derivative_rows.append({**identity, **row})
        for row in model["correlations"]:
            correlation_rows.append({**identity, **row})
        for row in model["moments"]:
            moment_rows.append({**identity, **row})
        interface_rows.append({**identity, "grid": "interface_uniform_8001", **model["interface_8001"], **model["interface_fd_grid"]})
        for row in model["energy"]:
            energy_rows.append({**identity, **row})
    evaluation = _artifact() / "evaluation"
    _csv(evaluation / "field_metrics.csv", field_rows)
    _csv(evaluation / "residual_metrics.csv", residual_rows)
    _csv(evaluation / "derivative_metrics.csv", derivative_rows)
    _csv(evaluation / "temporal_breakdown.csv", temporal_rows)
    _csv(evaluation / "spatial_breakdown.csv", spatial_rows)
    _csv(evaluation / "spatial_temporal_breakdown.csv", crossed_rows)
    _csv(evaluation / "residual_field_correlation.csv", correlation_rows)
    _csv(evaluation / "interface_metrics.csv", interface_rows)
    _csv(evaluation / "energy_metrics.csv", energy_rows)
    _csv(evaluation / "component_moments.csv", moment_rows)
    print("таблицы собраны", flush=True)


def _direction(ratio: float) -> str:
    if ratio < UNCHANGED_LOW:
        return "improved"
    if ratio > UNCHANGED_HIGH:
        return "worsened"
    return "unchanged"


def _classify_pair(residual_ratio: float, cell_ratio: float, global_ratio: float) -> dict[str, str]:
    residual = _direction(residual_ratio)
    cell = _direction(cell_ratio)
    full = _direction(global_ratio)
    if cell != full:
        label = "mixed_or_inconclusive"
    elif residual == "improved" and cell == "unchanged":
        label = "residual_improved_field_unchanged"
    elif residual == "improved" and cell == "worsened":
        label = "residual_improved_field_worsened"
    elif residual == "improved" and cell == "improved":
        label = "residual_and_field_improved"
    elif residual == "worsened" and cell == "worsened":
        label = "residual_and_field_worsened"
    else:
        label = "mixed_or_inconclusive"
    return {"label": label, "residual": residual, "temperature_cell": cell, "temperature_global": full}


def _find_row(rows: list[dict], **wanted) -> dict:
    for row in rows:
        if all(row.get(key) == value for key, value in wanted.items()):
            return row
    raise KeyError(wanted)


def _ratio(new: float, old: float) -> float:
    return float(new / old) if old != 0.0 else math.nan


def _moment_delta(old: dict, new: dict) -> dict[str, float]:
    delta_r = float(new["mean_r2"]) - float(old["mean_r2"])
    contrib_a = float(new["mean_A2"]) - float(old["mean_A2"])
    contrib_b = float(new["mean_B2"]) - float(old["mean_B2"])
    contrib_cross = -2.0 * (float(new["mean_AB"]) - float(old["mean_AB"]))
    return {
        "delta_mean_r2": delta_r,
        "contribution_A2": contrib_a,
        "contribution_B2": contrib_b,
        "contribution_cross": contrib_cross,
        "identity_gap": contrib_a + contrib_b + contrib_cross - delta_r,
        "rmse_A_old": float(old["rmse_A"]),
        "rmse_A_new": float(new["rmse_A"]),
        "rmse_B_old": float(old["rmse_B"]),
        "rmse_B_new": float(new["rmse_B"]),
        "rmse_r_old": float(old["rmse_r"]),
        "rmse_r_new": float(new["rmse_r"]),
        "corr_old": float(old["corr_AB"]),
        "corr_new": float(new["corr_AB"]),
    }


def classify() -> None:
    models = {item["tag"]: item for item in _load_models()}
    pairs = []
    labels = []
    for pair in PAIRS:
        old = models[_tag(pair["old_experiment"], pair["seed"], "old")]
        new = models[_tag(pair["new_experiment"], pair["seed"], "new")]
        old_target_r = _find_row(old["residual_rows"], layer="layer_1", window="W3", band="X1")
        new_target_r = _find_row(new["residual_rows"], layer="layer_1", window="W3", band="X1")
        old_target_e = _find_row(old["field_rows"], layer="layer_1", window="W3", band="X1")
        new_target_e = _find_row(new["field_rows"], layer="layer_1", window="W3", band="X1")
        old_w5 = _find_row(old["field_rows"], layer="layer_1", window="W5", band="all")
        new_w5 = _find_row(new["field_rows"], layer="layer_1", window="W5", band="all")
        verdict = _classify_pair(
            _ratio(new_target_r["rmse"], old_target_r["rmse"]),
            _ratio(new_target_e["rmse"], old_target_e["rmse"]),
            _ratio(new["relative_l2"], old["relative_l2"]),
        )
        labels.append(verdict["label"])
        moment_scopes = {}
        for scope in ("layer_1", "layer_2", "layer_1_X1_W3", "layer_1_W5", "layer_1_W3", "layer_1_X1", "layer_1_X5"):
            moment_scopes[scope] = _moment_delta(_find_row(old["moments"], scope=scope), _find_row(new["moments"], scope=scope))
        derivative_scopes = {}
        for scope in ("layer_1", "layer_2", "layer_1_X1_W3", "layer_1_X5", "layer_1_W5"):
            derivative_scopes[scope] = {
                "old": _find_row(old["derivatives"], scope=scope),
                "new": _find_row(new["derivatives"], scope=scope),
            }
        correlation_scopes = {}
        for scope in ("layer_1", "layer_2", "layer_1_X1", "layer_1_X5", "layer_1_W5", "layer_1_X1_W3"):
            correlation_scopes[scope] = {"old": _find_row(old["correlations"], scope=scope), "new": _find_row(new["correlations"], scope=scope)}
        cell_rows = [row for row in old["residual_rows"] if row["window"] != "all" and row["band"] != "all" and row["layer"] == "layer_1"]
        cell_temperature = [row for row in old["field_rows"] if row["window"] != "all" and row["band"] != "all" and row["layer"] == "layer_1"]
        paired_cells = []
        for left in cell_rows:
            right = _find_row(new["residual_rows"], layer="layer_1", window=left["window"], band=left["band"])
            left_e = _find_row(cell_temperature, layer="layer_1", window=left["window"], band=left["band"])
            right_e = _find_row(new["field_rows"], layer="layer_1", window=left["window"], band=left["band"])
            paired_cells.append(
                {
                    "window": left["window"],
                    "band": left["band"],
                    "residual_old": left["rmse"],
                    "residual_new": right["rmse"],
                    "temperature_old": left_e["rmse"],
                    "temperature_new": right_e["rmse"],
                    "temperature_sse_old": left_e["sse"],
                    "temperature_sse_new": right_e["sse"],
                    "temperature_delta_sse": right_e["sse"] - left_e["sse"],
                }
            )
        positive = [row["temperature_delta_sse"] for row in paired_cells if row["temperature_delta_sse"] > 0.0]
        w5_delta = next(row["temperature_delta_sse"] for row in paired_cells if row["window"] == "W5" and row["band"] == "X5")
        w5_total = sum(row["temperature_delta_sse"] for row in paired_cells if row["window"] == "W5")
        pairs.append(
            {
                "seed": pair["seed"],
                "old_experiment": pair["old_experiment"],
                "new_experiment": pair["new_experiment"],
                "classification": verdict,
                "target_residual_rmse": {"old": old_target_r["rmse"], "new": new_target_r["rmse"], "ratio": _ratio(new_target_r["rmse"], old_target_r["rmse"])},
                "target_temperature_rmse": {"old": old_target_e["rmse"], "new": new_target_e["rmse"], "ratio": _ratio(new_target_e["rmse"], old_target_e["rmse"])},
                "relative_l2": {"old": old["relative_l2"], "new": new["relative_l2"], "ratio": _ratio(new["relative_l2"], old["relative_l2"])},
                "temperature_sse": {"old": old["temperature_sse"], "new": new["temperature_sse"], "delta": new["temperature_sse"] - old["temperature_sse"]},
                "layer_1_W5_temperature_rmse": {"old": old_w5["rmse"], "new": new_w5["rmse"], "ratio": _ratio(new_w5["rmse"], old_w5["rmse"]), "delta_sse": new_w5["sse"] - old_w5["sse"]},
                "layer_1_W5_delta_sse_sum_of_bands": w5_total,
                "layer_1_X5_W5_delta_sse": w5_delta,
                "positive_temperature_delta_sse_layer_1": float(sum(positive)),
                "moments": moment_scopes,
                "derivatives": {
                    scope: {
                        "old_accepted": item["old"]["reference_accepted"],
                        "new_accepted": item["new"]["reference_accepted"],
                        "coverage": item["old"]["coverage"],
                        "proxy_time": item["old"]["proxy_time_rmse"],
                        "proxy_orders": item["old"]["proxy_time_orders_rmse"],
                        "proxy_space": item["old"]["proxy_space_rmse"],
                        "fd_higher_order_residual": item["old"]["fd_higher_order_residual_rmse"],
                        "gap_A_old": item["old"]["gap_A_rmse"],
                        "gap_A_new": item["new"]["gap_A_rmse"],
                        "gap_B_old": item["old"]["gap_B_rmse"],
                        "gap_B_new": item["new"]["gap_B_rmse"],
                        "gap_xx_old": item["old"]["temperature_xx_rmse"],
                        "gap_xx_new": item["new"]["temperature_xx_rmse"],
                        "gap_t_old": item["old"]["temperature_t_rmse"],
                        "gap_t_new": item["new"]["temperature_t_rmse"],
                    }
                    for scope, item in derivative_scopes.items()
                },
                "correlations": {
                    scope: {
                        "pearson_abs_old": item["old"]["pearson_abs"],
                        "pearson_abs_new": item["new"]["pearson_abs"],
                        "spearman_abs_old": item["old"]["spearman_abs"],
                        "spearman_abs_new": item["new"]["spearman_abs"],
                        "pearson_signed_old": item["old"]["pearson_signed"],
                        "pearson_signed_new": item["new"]["pearson_signed"],
                        "high_residual_low_temperature_old": item["old"]["high_residual_low_temperature"],
                        "low_residual_high_temperature_old": item["old"]["low_residual_high_temperature"],
                        "high_residual_low_temperature_new": item["new"]["high_residual_low_temperature"],
                        "low_residual_high_temperature_new": item["new"]["low_residual_high_temperature"],
                    }
                    for scope, item in correlation_scopes.items()
                },
                "interface": {
                    "temperature_old": old["interface_8001"]["temperature_jump_rmse"],
                    "temperature_new": new["interface_8001"]["temperature_jump_rmse"],
                    "temperature_ratio": _ratio(new["interface_8001"]["temperature_jump_rmse"], old["interface_8001"]["temperature_jump_rmse"]),
                    "flux_old": old["interface_8001"]["flux_mismatch_rmse"],
                    "flux_new": new["interface_8001"]["flux_mismatch_rmse"],
                    "flux_ratio": _ratio(new["interface_8001"]["flux_mismatch_rmse"], old["interface_8001"]["flux_mismatch_rmse"]),
                },
                "energy_global": {
                    "old": next(row["global_raw"] for row in old["energy"] if row["t_a"] == 0.0 and row["t_b"] == 0.1),
                    "new": next(row["global_raw"] for row in new["energy"] if row["t_a"] == 0.0 and row["t_b"] == 0.1),
                },
                "curvature_gap": {"old": old["curvature_gap"], "new": new["curvature_gap"]},
                "published_gaps": {
                    "target_old": old["target_gap"],
                    "target_new": new["target_gap"],
                    "strong_old": old["strong_gap"],
                    "strong_new": new["strong_gap"],
                    "field_old": old["full_grid_relative_l2_gap"],
                    "field_new": new["full_grid_relative_l2_gap"],
                    "temperature_cell_old": old["temperature_target_gap"],
                    "temperature_cell_new": new["temperature_target_gap"],
                },
                "cells_layer_1": paired_cells,
            }
        )
    overall = labels[0] if labels and all(item == labels[0] for item in labels) else "mixed_or_inconclusive"
    payload = {"overall": overall, "rule": _read_json(_artifact() / "config" / "experiment_config.json"), "pairs": pairs}
    _write_json(_artifact() / "statistics" / "classification.json", payload)
    _write_json(_artifact() / "evaluation" / "facts.json", payload)
    print(f"класс E4.21: {overall}", flush=True)
    for item in pairs:
        print(f"  seed {item['seed']}: {item['classification']['label']}", flush=True)


def _style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 140,
            "font.size": 9,
            "axes.grid": False,
            "axes.unicode_minus": False,
        }
    )


def _limit(arrays: list[np.ndarray], percentile: float) -> float:
    parts = [np.abs(np.asarray(array, dtype=np.float64).ravel()) for array in arrays]
    values = np.concatenate(parts)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    return max(float(np.percentile(values, percentile)), 1e-16)


def _draw_map(axis, field: np.ndarray, x: np.ndarray, t: np.ndarray, vmin: float, vmax: float, cmap: str, title: str):
    dx = float(x[1] - x[0])
    extent = [float(x[0] - 0.5 * dx), float(x[-1] + 0.5 * dx), float(t[0]), float(t[-1])]
    image = axis.imshow(field, origin="lower", aspect="auto", extent=extent, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
    axis.axvline(0.5, color="black", linewidth=0.8)
    axis.axvline(0.495, color="black", linestyle="--", linewidth=0.5)
    axis.axvline(0.505, color="black", linestyle="--", linewidth=0.5)
    for edge in (1e-4, 1e-3, 5e-3, 1e-2):
        axis.axhline(edge, color="0.15", linestyle=":", linewidth=0.5)
    axis.set_title(title)
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    return image


def _pair_figure(path: Path, old: np.ndarray, new: np.ndarray, x, t, cmap: str, title: str, percentile: float, zoom: tuple[float, float, float, float] | None = None) -> float:
    import matplotlib.pyplot as plt

    if zoom is None:
        left, right = old, new
    else:
        x0, x1, t0, t1 = zoom
        columns = (x >= x0) & (x <= x1)
        rows = (t >= t0) & (t <= t1)
        left, right = old[np.ix_(rows, columns)], new[np.ix_(rows, columns)]
        x, t = x[columns], t[rows]
    limit = _limit([left, right], percentile)
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharex=True, sharey=True)
    image = None
    for axis, field, name in zip(axes, (left, right), ("старый вес", "новый вес"), strict=True):
        image = _draw_map(axis, field, x, t, -limit if cmap == "coolwarm" else 0.0, limit, cmap, name)
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return limit


def _delta_figure(path: Path, delta: np.ndarray, x, t, title: str) -> None:
    import matplotlib.pyplot as plt

    limit = _limit([delta], 99.0)
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    image = _draw_map(axis, delta, x, t, -limit, limit, "coolwarm", title)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _scatter(path: Path, old_r, old_e, new_r, new_e, x, t, signed: bool) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(421)
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharex=True, sharey=True)
    for axis, residual, error, name in (
        (axes[0], old_r, old_e, "старый вес"),
        (axes[1], new_r, new_e, "новый вес"),
    ):
        chosen_r = []
        chosen_e = []
        time_ids = time_bin_index(t)
        for _name, bins, _label in WINDOWS:
            mask = np.isin(time_ids, bins)
            block_r = np.asarray(residual[mask], dtype=np.float64).ravel()
            block_e = np.asarray(error[mask], dtype=np.float64).ravel()
            take = min(2500, block_r.size)
            index = rng.choice(block_r.size, size=take, replace=False)
            chosen_r.append(block_r[index])
            chosen_e.append(block_e[index])
        sample_r = np.concatenate(chosen_r)
        sample_e = np.concatenate(chosen_e)
        if signed:
            axis.scatter(sample_r, sample_e, s=3, alpha=0.25, linewidths=0)
            axis.set_xlabel("r")
            axis.set_ylabel("e")
        else:
            keep = (np.abs(sample_r) > 0.0) & (np.abs(sample_e) > 0.0)
            axis.scatter(np.abs(sample_r[keep]), np.abs(sample_e[keep]), s=3, alpha=0.25, linewidths=0)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlabel("|r|")
            axis.set_ylabel("|e|")
        axis.set_title(name)
    figure.suptitle("Подвыборка по 2500 точек на окно W1–W5, общий генератор. Корреляции считались по всем узлам.")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _cell_scatter(path: Path, old: dict, new: dict) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.6, 5.2))
    for model, marker in ((old, "o"), (new, "s")):
        xs = []
        ys = []
        for row_r in model["residual_rows"]:
            if row_r["window"] == "all" or row_r["band"] == "all":
                continue
            row_e = _find_row(model["field_rows"], layer=row_r["layer"], window=row_r["window"], band=row_r["band"])
            xs.append(row_r["rmse"])
            ys.append(row_e["rmse"])
        axis.scatter(xs, ys, marker=marker, s=28, label="старый вес" if marker == "o" else "новый вес")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("RMSE residual в ячейке")
    axis.set_ylabel("RMSE температуры в той же ячейке")
    axis.legend()
    axis.set_title("Пять окон и пять полос, оба слоя")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _temporal_figure(path: Path, old_path: Path, new_path: Path, quantity: str, title: str) -> None:
    import matplotlib.pyplot as plt

    old = np.load(old_path)
    new = np.load(new_path)
    key = "rmse_temperature" if quantity == "temperature" else "rmse_residual"
    figure, axes = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True)
    for axis, index, name in zip(axes, (0, 1), ("слой 1", "слой 2"), strict=True):
        axis.plot(old["t"], old[key][:, index], label="старый вес", linewidth=1.1)
        axis.plot(new["t"], new[key][:, index], label="новый вес", linewidth=1.1)
        for edge in (1e-4, 1e-3, 5e-3, 1e-2):
            axis.axvline(edge, color="0.4", linestyle=":", linewidth=0.6)
        axis.set_ylabel(name)
        axis.legend()
    axes[-1].set_xlabel("t")
    figure.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _interface_figure(path: Path, old_path: Path, new_path: Path) -> None:
    import matplotlib.pyplot as plt

    old = np.load(old_path)
    new = np.load(new_path)
    figure, axes = plt.subplots(2, 1, figsize=(8.2, 6.0), sharex=True)
    for axis, key, label in (
        (axes[0], "temperature_jump", "T1 − T2"),
        (axes[1], "flux_jump", "q1 − q2"),
    ):
        axis.plot(old["t"], old[key], label="старый вес", linewidth=1.0)
        axis.plot(new["t"], new[key], label="новый вес", linewidth=1.0)
        axis.axhline(0.0, color="0.3", linewidth=0.6)
        axis.set_ylabel(label)
        axis.legend()
    axes[-1].set_xlabel("t")
    figure.suptitle("Стык на 8001 равномерных узлах. Это не сетка ячеек 800×4001.")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _late_profile(path: Path, old: np.ndarray, new: np.ndarray, x: np.ndarray, t: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    rows = (t >= 0.01) & (t <= 0.1)
    old_rmse = np.sqrt(np.mean(np.square(old[rows].astype(np.float64)), axis=0))
    new_rmse = np.sqrt(np.mean(np.square(new[rows].astype(np.float64)), axis=0))
    figure, axis = plt.subplots(figsize=(8.0, 4.0))
    axis.plot(x, old_rmse, label="старый вес")
    axis.plot(x, new_rmse, label="новый вес")
    axis.axvline(0.5, color="black", linewidth=0.8)
    axis.axvline(0.495, color="black", linestyle="--", linewidth=0.5)
    axis.axvline(0.505, color="black", linestyle="--", linewidth=0.5)
    axis.set_xlabel("x")
    axis.set_ylabel("RMSE температуры по t ∈ [0.01, 0.1]")
    axis.legend()
    axis.set_title("Seed 2. Позднее окно, профиль по x")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plots() -> None:
    import matplotlib

    matplotlib.use("Agg")
    _style()
    models = {item["tag"]: item for item in _load_models()}
    scales = {}
    zoom = (0.45, 0.55, 0.0, 0.01)
    late = (0.0, 1.0, 0.01, 0.1)
    for pair in PAIRS:
        seed = int(pair["seed"])
        old_tag = _tag(pair["old_experiment"], seed, "old")
        new_tag = _tag(pair["new_experiment"], seed, "new")
        old = np.load(_artifact() / "evaluation" / "arrays" / f"{old_tag}.npz")
        new = np.load(_artifact() / "evaluation" / "arrays" / f"{new_tag}.npz")
        directory = _artifact() / "plots" / f"seed_{seed}"
        x = old["x"]
        t = old["t"]
        items = (
            ("temperature_error_signed.png", old["error"], new["error"], "coolwarm", "Знаковая ошибка температуры. Общая шкала, 99-й перцентиль |e|."),
            ("temperature_error_abs.png", np.abs(old["error"]), np.abs(new["error"]), "magma", "Модуль ошибки температуры. Общая шкала."),
            ("residual_signed.png", old["residual"], new["residual"], "coolwarm", "Знаковая strong-form невязка. Общая шкала."),
            ("residual_abs.png", np.abs(old["residual"]), np.abs(new["residual"]), "magma", "Модуль strong-form невязки. Общая шкала."),
            ("component_A.png", old["A"], new["A"], "coolwarm", "A = ρ c T_t. Общая шкала."),
            ("component_B.png", old["B"], new["B"], "coolwarm", "B = ∂x(k T_x). Общая шкала."),
        )
        seed_scales = {}
        for name, left, right, cmap, title in items:
            seed_scales[name] = _pair_figure(directory / name, left, right, x, t, cmap, f"Seed {seed}. {title}", 99.0)
        seed_scales["temperature_error_zoom"] = _pair_figure(
            directory / "temperature_error_zoom.png", old["error"], new["error"], x, t, "coolwarm", f"Seed {seed}. Ошибка температуры, |x−0.5|≤0.05, t≤0.01. Шкала этого окна.", 99.0, zoom
        )
        seed_scales["residual_zoom"] = _pair_figure(
            directory / "residual_zoom.png", old["residual"], new["residual"], x, t, "coolwarm", f"Seed {seed}. Невязка, |x−0.5|≤0.05, t≤0.01. Шкала этого окна.", 99.0, zoom
        )
        seed_scales["component_A_zoom"] = _pair_figure(
            directory / "component_A_zoom.png", old["A"], new["A"], x, t, "coolwarm", f"Seed {seed}. A, раннее окно у стыка.", 99.0, zoom
        )
        seed_scales["component_B_zoom"] = _pair_figure(
            directory / "component_B_zoom.png", old["B"], new["B"], x, t, "coolwarm", f"Seed {seed}. B, раннее окно у стыка.", 99.0, zoom
        )
        _delta_figure(directory / "temperature_abs_delta.png", np.abs(new["error"]) - np.abs(old["error"]), x, t, f"Seed {seed}. |e|_new − |e|_old")
        _delta_figure(directory / "residual_abs_delta.png", np.abs(new["residual"]) - np.abs(old["residual"]), x, t, f"Seed {seed}. |r|_new − |r|_old")
        _delta_figure(directory / "component_A_delta.png", new["A"] - old["A"], x, t, f"Seed {seed}. A_new − A_old")
        _delta_figure(directory / "component_B_delta.png", new["B"] - old["B"], x, t, f"Seed {seed}. B_new − B_old")
        _scatter(directory / "scatter_abs.png", old["residual"], old["error"], new["residual"], new["error"], x, t, False)
        _scatter(directory / "scatter_signed.png", old["residual"], old["error"], new["residual"], new["error"], x, t, True)
        _cell_scatter(directory / "scatter_cells.png", models[old_tag], models[new_tag])
        _temporal_figure(directory / "temporal_rmse_temperature.png", _artifact() / "evaluation" / "arrays" / f"{old_tag}.npz", _artifact() / "evaluation" / "arrays" / f"{new_tag}.npz", "temperature", f"Seed {seed}. RMSE температуры по x на каждом t")
        _temporal_figure(directory / "temporal_rmse_residual.png", _artifact() / "evaluation" / "arrays" / f"{old_tag}.npz", _artifact() / "evaluation" / "arrays" / f"{new_tag}.npz", "residual", f"Seed {seed}. RMSE невязки по x на каждом t")
        _interface_figure(directory / "interface_jumps.png", _artifact() / "evaluation" / "arrays" / f"interface_{old_tag}.npz", _artifact() / "evaluation" / "arrays" / f"interface_{new_tag}.npz")
        if seed == 2:
            seed_scales["late_temperature"] = _pair_figure(
                directory / "late_temperature_error.png",
                old["error"],
                new["error"],
                x,
                t,
                "coolwarm",
                "Seed 2. Ошибка температуры на [0.01, 0.1]. Шкала этого окна, общая для двух весов.",
                99.0,
                late,
            )
            rows = (t >= 0.01) & (t <= 0.1)
            _delta_figure(directory / "late_temperature_abs_delta.png", (np.abs(new["error"]) - np.abs(old["error"]))[rows], x, t[rows], "Seed 2. |e|_new − |e|_old на [0.01, 0.1]")
            _late_profile(directory / "late_profile_x.png", old["error"], new["error"], x, t)
        scales[f"seed_{seed}"] = seed_scales
        print(f"графики seed {seed}", flush=True)
    _write_json(_artifact() / "plots" / "scales.json", scales)


def _final_hashes() -> None:
    payload = _read_json(_artifact() / "preflight" / "fingerprints.json")
    for item in payload["models"]:
        path = Path(item["checkpoint"])
        item["checkpoint_sha256_after"] = _sha256(path)
        item["checkpoint_unchanged"] = item["checkpoint_sha256_after"] == item["checkpoint_sha256_before"]
    payload["fd_reference_sha256_after"] = _sha256(_fd_path())
    payload["fd_reference_unchanged"] = payload["fd_reference_sha256_after"] == payload["fd_reference_sha256"]
    _write_json(_artifact() / "preflight" / "fingerprints.json", payload)
    if not payload["fd_reference_unchanged"] or any(not item["checkpoint_unchanged"] for item in payload["models"]):
        raise RuntimeError("хеш checkpoint или FD изменился")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="E4.21, диагностика residual и ошибки температуры")
    parser.add_argument("--phase", default="all", choices=("all", "preflight", "evaluate", "assemble", "plots", "classify"))
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase in {"all", "preflight"}:
        if not preflight():
            raise SystemExit(1)
    if arguments.phase in {"all", "evaluate"}:
        evaluate(arguments.force)
        _final_hashes()
    if arguments.phase in {"all", "assemble"}:
        assemble()
    if arguments.phase in {"all", "plots"}:
        plots()
    if arguments.phase in {"all", "classify"}:
        classify()


if __name__ == "__main__":
    main()
