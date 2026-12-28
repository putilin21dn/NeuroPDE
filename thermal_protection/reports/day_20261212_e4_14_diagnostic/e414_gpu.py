"""Inference E4.14: поле, strong-form, стык и энергия. Обучение не запускается."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from e414_common import (
    DIAG,
    E413,
    FD_PATH,
    FOCUS,
    INTERFACE,
    PARTS,
    RATIO_FLOOR,
    T_FINAL,
    all_tags,
    apply_style,
    checkpoint_path,
    ensure_dirs,
    letter_of,
    metrics_path,
    read_csv,
    read_json,
    save_figure,
    seed_color,
    seed_of,
    tag_label,
    variant_of,
    write_csv,
    write_json,
)
from thermal_protection.evaluation import field_metrics
from thermal_protection.evaluation.early_time import diagnostic_time_indices
from thermal_protection.evaluation.residual_localization import (
    DISTANCE_LABELS,
    TIME_LABELS,
    distance_bin_index,
    interface_coupling,
    interface_refined_axes,
    layer_balance_rows,
    plot_axes,
    residual_field,
    time_bin_index,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.evaluation.transient_two_layer import select_time_indices
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair
from thermal_protection.experiments.exp4_two_layer_transient import EVAL_STRIDE, SNAPSHOT_FRACTIONS
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.local_physics import state_fingerprint

BATCH_POINTS = 65536
FIELD_BATCH = 262144
HIST_EDGES = np.logspace(-6, 2, 81)
USER_WINDOWS = (
    ("[0, 0.001)", 0.0, 0.001, False),
    ("[0.001, 0.01)", 0.001, 0.01, False),
    ("[0.01, 0.1]", 0.01, 0.1, True),
    ("[0, 0.1]", 0.0, 0.1, True),
)


def run_gpu(tags: str, grids: str, force: bool) -> None:
    ensure_dirs()
    apply_style()
    _configure_torch()
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    reference = _load_fd(problem)
    axes = _axes(problem)
    requested = None if tags == "all" else tuple(item.strip() for item in tags.split(",") if item.strip())
    grid_names = ("800x4001", "1600x8001", "interface_refined") if grids == "all" else tuple(item.strip() for item in grids.split(","))
    field_tags = _select(all_tags(), requested)
    _write_grid_meta(problem, reference, axes)
    for tag in field_tags:
        _field(tag, problem, reference, device, force)
        _interface(tag, problem, device, force)
        _energy(tag, problem, device, force)
    for grid in grid_names:
        base = all_tags() if grid == "800x4001" else list(FOCUS)
        for tag in _select(base, requested, control_first=True):
            _residual(tag, grid, axes[grid], problem, device, force)
    for tag in _select(list(FOCUS), requested):
        _near_interface_residual(tag, problem, device, force)
        _map_grid(tag, problem, device, force)
    _merge()
    _correlations()
    _plots(reference)
    print("GPU-диагностика собрана", flush=True)


def _configure_torch() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _select(tags: list[str], requested: tuple[str, ...] | None, control_first: bool = False) -> list[str]:
    chosen = list(tags) if requested is None else [tag for tag in tags if tag in requested]
    if control_first and "C" in chosen:
        chosen = ["C", *[tag for tag in chosen if tag != "C"]]
    return chosen


def _load_fd(problem: TwoLayerTransient) -> dict:
    data = np.load(FD_PATH)
    x = np.asarray(data["x"], dtype=np.float64)
    t = np.asarray(data["t"], dtype=np.float64)
    temperature = np.asarray(data["temperature"], dtype=np.float64)
    if temperature.shape != (t.size, x.size):
        raise RuntimeError(f"FD temperature shape {temperature.shape} не равна {(t.size, x.size)}")
    centers = uniform_cell_centers(800, problem.x_left, problem.x_right)
    times = uniform_times(4001, problem.t_min, problem.t_final)
    return {
        "x": x,
        "t": t,
        "temperature": temperature,
        "matches_800x4001_x": bool(np.allclose(x, centers, atol=1e-12, rtol=0.0)),
        "matches_800x4001_t": bool(np.allclose(t, times, atol=1e-12, rtol=0.0)),
        "x_gap": float(np.max(np.abs(x - centers))),
        "t_gap": float(np.max(np.abs(t - times))),
    }


def _axes(problem: TwoLayerTransient) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "800x4001": (uniform_cell_centers(800, problem.x_left, problem.x_right), uniform_times(4001, problem.t_min, problem.t_final)),
        "1600x8001": (uniform_cell_centers(1600, problem.x_left, problem.x_right), uniform_times(8001, problem.t_min, problem.t_final)),
        "interface_refined": interface_refined_axes(problem),
    }


def _write_grid_meta(problem: TwoLayerTransient, reference: dict, axes: dict) -> None:
    payload = {
        "training_not_run": True,
        "tf32": False,
        "residual": "rho c T_t - d/dx(k T_x), функция layer_residual",
        "flux_sign": "q = k dT/dx, без смены знака",
        "strong_form_rmse": "полусумма RMSE слоя 1 и слоя 2, не RMSE объединённой выборки",
        "field_headline": "каждый 40-й уровень FD плюс контрольные моменты; это определение relative_l2 в E4.13",
        "field_full": "все 4001 уровней FD; диагностические кривые E4.14, не метрика E4.13",
        "fd_matches_strong_form_800": {
            "x": reference["matches_800x4001_x"],
            "t": reference["matches_800x4001_t"],
            "x_gap": reference["x_gap"],
            "t_gap": reference["t_gap"],
        },
        "grids": {name: {"n_x": int(x.size), "n_t": int(t.size)} for name, (x, t) in axes.items()},
        "interface": problem.interface,
        "t_final": problem.t_final,
        "conductivity": [problem.conductivity_1, problem.conductivity_2],
        "ratio_floor": RATIO_FLOOR,
    }
    write_json(DIAG / "methodology.json", payload)


def _load_pair(tag: str, problem: TwoLayerTransient, device: torch.device):
    path = checkpoint_path(tag)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_1, model_2 = _fresh_pair(problem, device, state)
    model_1.eval()
    model_2.eval()
    fingerprint = state_fingerprint(model_1.state_dict()) + ":" + state_fingerprint(model_2.state_dict())
    expected = read_json(metrics_path(tag))["final_fingerprint"]
    if fingerprint != expected:
        raise RuntimeError(f"{tag}: fingerprint checkpoint не совпал с metrics.json E4.13")
    return model_1, model_2, fingerprint


def _done(path: Path, force: bool) -> bool:
    return path.is_file() and not force


def _field(tag: str, problem: TwoLayerTransient, reference: dict, device: torch.device, force: bool) -> None:
    marker = PARTS / f"field_{tag}.json"
    if _done(marker, force):
        print(f"поле {tag} уже есть", flush=True)
        return
    started = time.perf_counter()
    model_1, model_2, fingerprint = _load_pair(tag, problem, device)
    x = reference["x"]
    t = reference["t"]
    left = x < problem.interface
    pred = np.empty((t.size, x.size), dtype=np.float64)
    pred[:, left] = _predict(model_1, x[left], t, device)
    pred[:, ~left] = _predict(model_2, x[~left], t, device)
    fd = reference["temperature"]
    error = pred - fd
    headline = select_time_indices(t, EVAL_STRIDE, T_FINAL * np.asarray(SNAPSHOT_FRACTIONS, dtype=np.float64))
    dense = diagnostic_time_indices(t)
    headline_metrics = field_metrics(pred[headline], fd[headline])
    published = read_json(metrics_path(tag))["field"]
    summary = {
        "tag": tag,
        "letter": letter_of(tag),
        "seed": "" if seed_of(tag) is None else seed_of(tag),
        "fingerprint": fingerprint,
        "grid": "fd_800x4001_full",
        "relative_l2_full": field_metrics(pred, fd).relative_l2,
        "rmse_full": field_metrics(pred, fd).rmse,
        "mae_full": field_metrics(pred, fd).mae,
        "max_abs_full": field_metrics(pred, fd).max_abs,
        "relative_l2_headline": headline_metrics.relative_l2,
        "rmse_headline": headline_metrics.rmse,
        "mae_headline": headline_metrics.mae,
        "max_abs_headline": headline_metrics.max_abs,
        "published_relative_l2": float(published["relative_l2"]),
        "published_rmse": float(published["rmse"]),
        "published_mae": float(published["mae"]),
        "published_max_abs": float(published["max_abs"]),
        "headline_relative_l2_abs_diff": abs(headline_metrics.relative_l2 - float(published["relative_l2"])),
        "headline_rmse_abs_diff": abs(headline_metrics.rmse - float(published["rmse"])),
        "layer_1_relative_l2_dense": field_metrics(pred[dense][:, left], fd[dense][:, left]).relative_l2,
        "layer_2_relative_l2_dense": field_metrics(pred[dense][:, ~left], fd[dense][:, ~left]).relative_l2,
        "published_layer_1_relative_l2": float(published["layer_1_relative_l2"]),
        "published_layer_2_relative_l2": float(published["layer_2_relative_l2"]),
    }
    summary["dense_layer_1_abs_diff"] = abs(summary["layer_1_relative_l2_dense"] - summary["published_layer_1_relative_l2"])
    summary["dense_layer_2_abs_diff"] = abs(summary["layer_2_relative_l2_dense"] - summary["published_layer_2_relative_l2"])
    _locate_error(summary, error, x, t, problem.interface)
    summary["rmse_x_lt_0.05"] = _rmse(error[:, x < 0.05])
    summary["rmse_x_gt_0.95"] = _rmse(error[:, x > 0.95])
    summary["rmse_layer_1_full"] = _rmse(error[:, left])
    summary["rmse_layer_2_full"] = _rmse(error[:, ~left])
    left_boundary = _predict(model_1, np.asarray([problem.x_left]), t, device).reshape(-1)
    right_boundary = _predict(model_2, np.asarray([problem.x_right]), t, device).reshape(-1)
    summary["boundary_left_max_abs"] = float(np.max(np.abs(left_boundary - problem.temperature_left)))
    summary["boundary_right_max_abs"] = float(np.max(np.abs(right_boundary - problem.temperature_right)))
    summary["boundary_left_rmse"] = _rmse(left_boundary - problem.temperature_left)
    summary["boundary_right_rmse"] = _rmse(right_boundary - problem.temperature_right)
    write_json(marker, summary)
    _write_field_curves(tag, t, x, error, fd, left)
    if tag in FOCUS:
        np.savez_compressed(PARTS / f"field_error_{tag}.npz", x=x, t=t, error=error.astype(np.float32), fd=fd.astype(np.float32))
    _boundary_rows(tag, t, left_boundary, right_boundary)
    del model_1, model_2
    torch.cuda.empty_cache()
    print(
        f"поле {tag}: headline L2 {summary['relative_l2_headline']:.6e}, "
        f"расхождение с E4.13 {summary['headline_relative_l2_abs_diff']:.3e}, {time.perf_counter() - started:.1f} с",
        flush=True,
    )
    if summary["headline_relative_l2_abs_diff"] > 1e-5 or summary["headline_rmse_abs_diff"] > 1e-6:
        raise RuntimeError(f"{tag}: поле не воспроизвело metrics.json E4.13")


def _locate_error(summary: dict, error: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float) -> None:
    flat = int(np.argmax(np.abs(error)))
    row, col = np.unravel_index(flat, error.shape)
    summary["argmax_t"] = float(t[row])
    summary["argmax_x"] = float(x[col])
    summary["argmax_abs"] = float(abs(error[row, col]))
    summary["argmax_signed"] = float(error[row, col])
    summary["argmax_layer"] = "layer_1" if x[col] < interface else "layer_2"
    summary["argmax_distance_to_interface"] = float(abs(x[col] - interface))


def _write_field_curves(tag: str, t: np.ndarray, x: np.ndarray, error: np.ndarray, fd: np.ndarray, left: np.ndarray) -> None:
    rows = []
    for index, moment in enumerate(t):
        err = error[index]
        rows.append(
            {
                "tag": tag,
                "t": float(moment),
                "rmse": _rmse(err),
                "mae": float(np.mean(np.abs(err))),
                "max_abs": float(np.max(np.abs(err))),
                "rmse_layer_1": _rmse(err[left]),
                "rmse_layer_2": _rmse(err[~left]),
                "relative_l2": _relative_row(err, fd[index]),
            }
        )
    write_csv(PARTS / f"field_time_{tag}.csv", rows)
    write_csv(
        PARTS / f"field_x_{tag}.csv",
        [
            {
                "tag": tag,
                "x": float(coord),
                "layer": "layer_1" if left[index] else "layer_2",
                "rmse": _rmse(error[:, index]),
                "mae": float(np.mean(np.abs(error[:, index]))),
            }
            for index, coord in enumerate(x)
        ],
    )


def _relative_row(err: np.ndarray, reference_row: np.ndarray | None) -> float:
    if reference_row is None:
        return math.nan
    centered = reference_row - np.mean(reference_row)
    denom = float(np.linalg.norm(centered))
    if denom == 0.0:
        return math.nan
    return float(np.linalg.norm(err) / denom)


def _boundary_rows(tag: str, t: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
    rows = [
        {
            "tag": tag,
            "t": float(moment),
            "left_temperature": float(left[index]),
            "right_temperature": float(right[index]),
            "left_abs_error": float(abs(left[index])),
            "right_abs_error": float(abs(right[index])),
        }
        for index, moment in enumerate(t)
    ]
    write_csv(PARTS / f"boundary_{tag}.csv", rows)


def _predict(model, x: np.ndarray, t: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    nx = int(np.asarray(x).size)
    out = np.empty((t.size, nx), dtype=np.float64)
    rows = max(1, FIELD_BATCH // max(nx, 1))
    with torch.no_grad():
        for start in range(0, t.size, rows):
            stop = min(start + rows, t.size)
            time_grid, space_grid = np.meshgrid(t[start:stop], np.asarray(x, dtype=np.float64), indexing="ij")
            xt = torch.tensor(space_grid.reshape(-1, 1), dtype=torch.float32, device=device)
            tt = torch.tensor(time_grid.reshape(-1, 1), dtype=torch.float32, device=device)
            out[start:stop] = model(xt, tt).detach().cpu().numpy().reshape(stop - start, nx)
    return out


def _rmse(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0 or not np.isfinite(array).all():
        return math.nan
    return float(np.sqrt(np.mean(array * array)))


def _interface(tag: str, problem: TwoLayerTransient, device: torch.device, force: bool) -> None:
    marker = PARTS / f"interface_{tag}.json"
    if _done(marker, force):
        return
    model_1, model_2, _fingerprint = _load_pair(tag, problem, device)
    times = uniform_times(8001, problem.t_min, problem.t_final)
    coupled = interface_coupling(model_1, model_2, problem, times, device)
    series = coupled["series"]
    jump_t = series["temperature_1"] - series["temperature_2"]
    jump_q = series["flux_1"] - series["flux_2"]
    windows = {label: _window_stats(series["t"], jump_t, jump_q, start, stop, closed) for label, start, stop, closed in USER_WINDOWS}
    published = read_json(metrics_path(tag))["uniform_interface"]
    summary = {
        "tag": tag,
        "temperature_jump_max": float(np.max(np.abs(jump_t))),
        "temperature_jump_rmse": _rmse(jump_t),
        "flux_mismatch_max": float(np.max(np.abs(jump_q))),
        "flux_mismatch_rmse": _rmse(jump_q),
        "published_temperature_jump_max": float(published["temperature_jump_max"]),
        "published_flux_mismatch_rmse": float(published["flux_mismatch_rmse"]),
        "windows": windows,
    }
    summary["temperature_jump_max_abs_diff"] = abs(summary["temperature_jump_max"] - summary["published_temperature_jump_max"])
    summary["flux_mismatch_rmse_abs_diff"] = abs(summary["flux_mismatch_rmse"] - summary["published_flux_mismatch_rmse"])
    write_json(marker, summary)
    rows = []
    for index, moment in enumerate(series["t"]):
        rows.append(
            {
                "tag": tag,
                "t": float(moment),
                "delta_t": float(jump_t[index]),
                "abs_delta_t": float(abs(jump_t[index])),
                "delta_q": float(jump_q[index]),
                "abs_delta_q": float(abs(jump_q[index])),
                "temperature_1": float(series["temperature_1"][index]),
                "temperature_2": float(series["temperature_2"][index]),
                "flux_1": float(series["flux_1"][index]),
                "flux_2": float(series["flux_2"][index]),
            }
        )
    write_csv(PARTS / f"interface_series_{tag}.csv", rows)
    del model_1, model_2
    torch.cuda.empty_cache()
    if summary["temperature_jump_max_abs_diff"] > 1e-5 or summary["flux_mismatch_rmse_abs_diff"] > 1e-5:
        raise RuntimeError(f"{tag}: стык не воспроизвёл metrics.json")


def _window_stats(time: np.ndarray, jump_t: np.ndarray, jump_q: np.ndarray, start: float, stop: float, closed: bool) -> dict:
    mask = (time >= start) & (time <= stop) if closed else (time >= start) & (time < stop)
    return {
        "count": int(np.sum(mask)),
        "temperature_rmse": _rmse(jump_t[mask]),
        "temperature_max": float(np.max(np.abs(jump_t[mask]))) if np.any(mask) else math.nan,
        "flux_rmse": _rmse(jump_q[mask]),
        "flux_max": float(np.max(np.abs(jump_q[mask]))) if np.any(mask) else math.nan,
    }


def _energy(tag: str, problem: TwoLayerTransient, device: torch.device, force: bool) -> None:
    marker = PARTS / f"energy_{tag}.json"
    if _done(marker, force):
        return
    model_1, model_2, _fingerprint = _load_pair(tag, problem, device)
    rows = layer_balance_rows(model_1, model_2, problem, device, order=8)
    published = read_json(metrics_path(tag))["energy"]
    checked = []
    for row in rows:
        match = next(item for item in published if abs(float(item["t_a"]) - row["t_a"]) < 1e-12 and abs(float(item["t_b"]) - row["t_b"]) < 1e-12)
        diff = abs(row["global_raw"] - float(match["global_raw"]))
        checked.append({**row, "tag": tag, "published_global_raw": float(match["global_raw"]), "global_raw_abs_diff": diff})
        if diff > 1e-5:
            raise RuntimeError(f"{tag}: энергия [{row['t_a']}, {row['t_b']}] не воспроизвела E4.13, diff {diff:.3e}")
    write_json(marker, {"tag": tag, "rows": checked})
    write_csv(PARTS / f"energy_{tag}.csv", checked)
    del model_1, model_2
    torch.cuda.empty_cache()


def _residual(tag: str, grid: str, axes: tuple[np.ndarray, np.ndarray], problem: TwoLayerTransient, device: torch.device, force: bool) -> None:
    marker = PARTS / f"residual_{tag}_{grid}.json"
    if _done(marker, force):
        print(f"невязка {tag} {grid} уже есть", flush=True)
        return
    started = time.perf_counter()
    model_1, model_2, _fingerprint = _load_pair(tag, problem, device)
    x_axis, t_axis = axes
    materials = {
        "layer_1": ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        "layer_2": ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    }
    models = {"layer_1": model_1, "layer_2": model_2}
    masks = {"layer_1": x_axis < problem.interface, "layer_2": x_axis > problem.interface}
    if np.any(np.abs(x_axis - problem.interface) <= 1e-12):
        raise RuntimeError(f"{grid}: в сетку невязки попал интерфейс")
    caps = _control_caps(grid) if tag != "C" else {}
    layers = {}
    profiles = []
    bins = []
    for name in ("layer_1", "layer_2"):
        field = _residual_field(models[name], materials[name], x_axis[masks[name]], t_axis, device)
        cap = caps.get(name)
        layers[name] = _layer_report(field, x_axis[masks[name]], t_axis, problem.interface, cap)
        profiles.extend(_profile_rows(tag, grid, name, x_axis[masks[name]], t_axis, field))
        bins.extend(_bin_rows(tag, grid, name, x_axis[masks[name]], t_axis, field, problem.interface))
        if tag in FOCUS:
            _save_preview(tag, grid, name, x_axis[masks[name]], t_axis, field)
        del field
    strong = 0.5 * (layers["layer_1"]["domain"]["rmse"] + layers["layer_2"]["domain"]["rmse"])
    published = read_json(metrics_path(tag))["grids"][grid]
    summary = {
        "tag": tag,
        "grid": grid,
        "strong_form_rmse": strong,
        "published_strong_form_rmse": float(published["strong_form_rmse"]),
        "strong_form_abs_diff": abs(strong - float(published["strong_form_rmse"])),
        "layer_1_rmse": layers["layer_1"]["domain"]["rmse"],
        "layer_2_rmse": layers["layer_2"]["domain"]["rmse"],
        "published_layer_1_rmse": float(published["layer_1_rmse"]),
        "published_layer_2_rmse": float(published["layer_2_rmse"]),
        "layers": layers,
    }
    write_json(marker, summary)
    write_csv(PARTS / f"profile_{tag}_{grid}.csv", profiles)
    write_csv(PARTS / f"bins_{tag}_{grid}.csv", bins)
    _write_region_rows(tag, grid, layers)
    del model_1, model_2
    torch.cuda.empty_cache()
    print(
        f"невязка {tag} {grid}: strong-form {strong:.6e}, расхождение {summary['strong_form_abs_diff']:.3e}, "
        f"{time.perf_counter() - started:.1f} с",
        flush=True,
    )
    if summary["strong_form_abs_diff"] > 1e-4:
        raise RuntimeError(f"{tag} {grid}: strong-form не воспроизвёл E4.13")
    if abs(summary["layer_1_rmse"] - summary["published_layer_1_rmse"]) > 1e-4:
        raise RuntimeError(f"{tag} {grid}: RMSE слоя 1 не воспроизвёл E4.13")


def _control_caps(grid: str) -> dict[str, float]:
    path = PARTS / f"residual_C_{grid}.json"
    if not path.is_file():
        return {}
    payload = read_json(path)
    return {name: float(payload["layers"][name]["domain"]["p99"]) for name in ("layer_1", "layer_2")}


def _residual_field(model, material, x: np.ndarray, t: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    nx = int(x.size)
    parts = []
    rows = max(1, BATCH_POINTS // max(nx, 1))
    for start in range(0, t.size, rows):
        stop = min(start + rows, t.size)
        time_grid, space_grid = np.meshgrid(t[start:stop], x, indexing="ij")
        flat_x = space_grid.reshape(-1)
        flat_t = time_grid.reshape(-1)
        residual = np.empty(flat_x.size, dtype=np.float32)
        for offset in range(0, flat_x.size, BATCH_POINTS):
            end = min(offset + BATCH_POINTS, flat_x.size)
            xt = torch.tensor(flat_x[offset:end, None], dtype=torch.float32, device=device, requires_grad=True)
            tt = torch.tensor(flat_t[offset:end, None], dtype=torch.float32, device=device, requires_grad=True)
            values = layer_residual(model, xt, tt, material)
            residual[offset:end] = values.detach().cpu().numpy().reshape(-1)
            del values, xt, tt
        parts.append(residual.reshape(stop - start, nx))
    field = np.concatenate(parts, axis=0)
    if field.shape != (t.size, nx):
        raise RuntimeError(f"форма невязки {field.shape} не равна {(t.size, nx)}")
    if not np.isfinite(field).all():
        raise RuntimeError("невязка не конечна")
    return field


def _layer_report(field: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float, cap: float | None) -> dict:
    distance = np.abs(x - interface)
    regions = {
        "domain": np.ones(field.shape[0], dtype=bool),
        "near_0.005": None,
        "near_0.02": None,
        "far_0.05": None,
        "t_[0,0.001)": (t >= 0.0) & (t < 0.001),
        "t_[0.001,0.01)": (t >= 0.001) & (t < 0.01),
        "t_[0.01,0.1]": (t >= 0.01) & (t <= 0.1),
        "near_0.005_and_t_[0.0001,0.001)": (t >= 1e-4) & (t < 1e-3),
    }
    space = {
        "domain": np.ones(x.size, dtype=bool),
        "near_0.005": distance < 0.005,
        "near_0.02": distance < 0.02,
        "far_0.05": distance >= 0.05,
        "t_[0,0.001)": np.ones(x.size, dtype=bool),
        "t_[0.001,0.01)": np.ones(x.size, dtype=bool),
        "t_[0.01,0.1]": np.ones(x.size, dtype=bool),
        "near_0.005_and_t_[0.0001,0.001)": distance < 0.005,
    }
    report = {}
    for name, time_mask in regions.items():
        if time_mask is None:
            time_mask = np.ones(t.size, dtype=bool)
        block = field[np.ix_(time_mask, space[name])]
        report[name] = _vector_stats(block, x[space[name]] if np.any(space[name]) else x[:0], t[time_mask], interface, cap if name == "domain" else None)
    flat = np.abs(field).ravel()
    hist, _ = np.histogram(flat, bins=HIST_EDGES)
    report["histogram_counts"] = [int(value) for value in hist]
    report["histogram_edges"] = [float(value) for value in HIST_EDGES]
    return report


def _vector_stats(block: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float, cap: float | None) -> dict:
    values = np.asarray(block, dtype=np.float64).ravel()
    if values.size == 0:
        return {"count": 0, "rmse": math.nan, "mae": math.nan, "max_abs": math.nan, "p50": math.nan, "p95": math.nan, "p99": math.nan, "mean_signed": math.nan, "sse_share_above_p99": math.nan, "rmse_clipped_control_p99": math.nan, "sse_share_above_control_p99": math.nan, "argmax_x": math.nan, "argmax_t": math.nan, "argmax_abs": math.nan, "argmax_distance_to_interface": math.nan}
    absolute = np.abs(values)
    sse = float(np.dot(values, values))
    p50, p95, p99 = (float(item) for item in np.percentile(absolute, [50, 95, 99]))
    above = absolute >= p99
    share = float(np.dot(values[above], values[above]) / sse) if sse else math.nan
    clipped_rmse = math.nan
    control_share = math.nan
    if cap is not None and cap > 0.0:
        capped = np.minimum(absolute, cap)
        clipped_rmse = float(np.sqrt(np.mean(capped * capped)))
        tail = absolute > cap
        control_share = float(np.dot(values[tail], values[tail]) / sse) if sse else math.nan
    if block.ndim == 2 and x.size and t.size and block.shape == (t.size, x.size):
        location = np.unravel_index(int(np.argmax(np.abs(block))), block.shape)
        argmax_t = float(t[location[0]])
        argmax_x = float(x[location[1]])
        argmax_abs = float(abs(block[location]))
        distance = float(abs(argmax_x - interface))
    else:
        argmax_t = argmax_x = distance = math.nan
        argmax_abs = float(absolute.max())
    return {
        "count": int(values.size),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "mae": float(np.mean(absolute)),
        "max_abs": float(absolute.max()),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "mean_signed": float(np.mean(values)),
        "sse_share_above_p99": share,
        "rmse_clipped_control_p99": clipped_rmse,
        "sse_share_above_control_p99": control_share,
        "argmax_x": argmax_x,
        "argmax_t": argmax_t,
        "argmax_abs": argmax_abs,
        "argmax_distance_to_interface": distance,
    }


def _profile_rows(tag: str, grid: str, layer: str, x: np.ndarray, t: np.ndarray, field: np.ndarray) -> list[dict]:
    squared = np.square(field.astype(np.float64))
    rows = []
    rmse_t = np.sqrt(np.mean(squared, axis=1))
    rmse_x = np.sqrt(np.mean(squared, axis=0))
    for moment, value in zip(t, rmse_t, strict=True):
        rows.append({"tag": tag, "grid": grid, "layer": layer, "axis": "t", "coordinate": float(moment), "rmse": float(value)})
    for coord, value in zip(x, rmse_x, strict=True):
        rows.append({"tag": tag, "grid": grid, "layer": layer, "axis": "x", "coordinate": float(coord), "rmse": float(value)})
    return rows


def _bin_rows(tag: str, grid: str, layer: str, x: np.ndarray, t: np.ndarray, field: np.ndarray, interface: float) -> list[dict]:
    t_index = time_bin_index(t)
    d_index = distance_bin_index(np.abs(x - interface))
    total = float(np.square(field.astype(np.float64)).sum())
    rows = []
    for time_id, time_label in enumerate(TIME_LABELS):
        rows_at_time = field[t_index == time_id]
        if rows_at_time.size == 0:
            continue
        for distance_id, distance_label in enumerate(DISTANCE_LABELS):
            block = rows_at_time[:, d_index == distance_id]
            if block.size == 0:
                continue
            values = block.astype(np.float64).ravel()
            sse = float(np.dot(values, values))
            rows.append(
                {
                    "tag": tag,
                    "grid": grid,
                    "layer": layer,
                    "time": time_label,
                    "distance": distance_label,
                    "count": int(values.size),
                    "rmse": float(np.sqrt(np.mean(values * values))),
                    "mae": float(np.mean(np.abs(values))),
                    "max_abs": float(np.max(np.abs(values))),
                    "sum_sq": sse,
                    "sse_share": sse / total if total else math.nan,
                }
            )
    return rows


def _write_region_rows(tag: str, grid: str, layers: dict) -> None:
    rows = []
    for layer, report in layers.items():
        for region, stats in report.items():
            if region in ("histogram_counts", "histogram_edges") or not isinstance(stats, dict):
                continue
            rows.append({"tag": tag, "grid": grid, "layer": layer, "region": region, **stats})
    write_csv(PARTS / f"regions_{tag}_{grid}.csv", rows)


def _save_preview(tag: str, grid: str, layer: str, x: np.ndarray, t: np.ndarray, field: np.ndarray) -> None:
    factor = 8 if t.size >= 8 else 1
    count = field.shape[0] // factor * factor
    blocks = field[:count].reshape(-1, factor, field.shape[1])
    absolute = np.abs(blocks)
    index = np.argmax(absolute, axis=1)
    signed = np.take_along_axis(blocks, index[:, None, :], axis=1)[:, 0, :]
    rmse = np.sqrt(np.mean(np.square(blocks.astype(np.float64)), axis=1))
    reduced_t = t[:count].reshape(-1, factor).mean(axis=1)
    np.savez_compressed(PARTS / f"preview_{tag}_{grid}_{layer}.npz", x=x, t=reduced_t, signed_at_block_max=signed.astype(np.float32), block_rmse=rmse.astype(np.float32))


def _near_interface_residual(tag: str, problem: TwoLayerTransient, device: torch.device, force: bool) -> None:
    marker = PARTS / f"near_{tag}.csv"
    if _done(marker, force):
        return
    model_1, model_2, _fingerprint = _load_pair(tag, problem, device)
    x = uniform_cell_centers(800, problem.x_left, problem.x_right)
    t = uniform_times(8001, problem.t_min, problem.t_final)
    band = np.abs(x - problem.interface) < 0.02
    left = band & (x < problem.interface)
    right = band & (x > problem.interface)
    materials = (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )
    field_1 = _residual_field(model_1, materials[0], x[left], t, device)
    field_2 = _residual_field(model_2, materials[1], x[right], t, device)
    rmse_1 = np.sqrt(np.mean(np.square(field_1.astype(np.float64)), axis=1))
    rmse_2 = np.sqrt(np.mean(np.square(field_2.astype(np.float64)), axis=1))
    rows = [
        {"tag": tag, "t": float(moment), "rmse_layer_1": float(rmse_1[index]), "rmse_layer_2": float(rmse_2[index]), "grid": "near_0.02_on_uniform_8001"}
        for index, moment in enumerate(t)
    ]
    write_csv(marker, rows)
    del model_1, model_2
    torch.cuda.empty_cache()


def _map_grid(tag: str, problem: TwoLayerTransient, device: torch.device, force: bool) -> None:
    marker = PARTS / f"map_{tag}.npz"
    if _done(marker, force):
        return
    model_1, model_2, _fingerprint = _load_pair(tag, problem, device)
    x, t = plot_axes(problem)
    _x_full, residual_1, residual_2 = residual_field(model_1, model_2, problem, x, t, device)
    np.savez_compressed(
        marker,
        x=x,
        t=t,
        residual_1=residual_1.astype(np.float32),
        residual_2=residual_2.astype(np.float32),
        x1=x[x < problem.interface],
        x2=x[x > problem.interface],
    )
    del model_1, model_2
    torch.cuda.empty_cache()


def _merge() -> None:
    _concat("field_*.json", DIAG / "field_summary.csv", json_rows=True)
    _concat("interface_*.json", DIAG / "interface_summary.csv", json_rows=True, expand_windows=True)
    _concat("energy_*.csv", DIAG / "energy.csv")
    _concat("regions_*.csv", DIAG / "residual_regions.csv")
    _concat("bins_*.csv", DIAG / "residual_bins.csv")
    _concat("profile_*.csv", DIAG / "residual_profiles.csv")
    _concat("field_time_*.csv", DIAG / "field_time.csv")
    _concat("field_x_*.csv", DIAG / "field_x.csv")
    _concat("boundary_*.csv", DIAG / "boundary_time.csv")
    _concat("interface_series_*.csv", DIAG / "interface_series.csv")
    _concat("near_*.csv", DIAG / "near_interface_residual_time.csv")
    strong_rows = []
    for path in sorted(PARTS.glob("residual_*.json")):
        payload = read_json(path)
        strong_rows.append(
            {
                "tag": payload["tag"],
                "grid": payload["grid"],
                "strong_form_rmse": payload["strong_form_rmse"],
                "published_strong_form_rmse": payload["published_strong_form_rmse"],
                "strong_form_abs_diff": payload["strong_form_abs_diff"],
                "layer_1_rmse": payload["layer_1_rmse"],
                "layer_2_rmse": payload["layer_2_rmse"],
                "published_layer_1_rmse": payload["published_layer_1_rmse"],
                "published_layer_2_rmse": payload["published_layer_2_rmse"],
                "layer_1_minus_published": payload["layer_1_rmse"] - payload["published_layer_1_rmse"],
                "layer_2_minus_published": payload["layer_2_rmse"] - payload["published_layer_2_rmse"],
            }
        )
    write_csv(DIAG / "strong_form_verification.csv", strong_rows)
    _extra_sse()


def _extra_sse() -> None:
    path = DIAG / "residual_bins.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    out = []
    tags = sorted({row["tag"] for row in rows if row["tag"] != "C"})
    for grid in sorted({row["grid"] for row in rows}):
        for layer in ("layer_1", "layer_2"):
            base = {(row["time"], row["distance"]): row for row in rows if row["tag"] == "C" and row["grid"] == grid and row["layer"] == layer}
            for tag in tags:
                current = {(row["time"], row["distance"]): row for row in rows if row["tag"] == tag and row["grid"] == grid and row["layer"] == layer}
                for key, row in current.items():
                    if key not in base:
                        continue
                    control = base[key]
                    out.append(
                        {
                            "tag": tag,
                            "grid": grid,
                            "layer": layer,
                            "time": key[0],
                            "distance": key[1],
                            "count": row["count"],
                            "rmse": row["rmse"],
                            "control_rmse": control["rmse"],
                            "sum_sq": row["sum_sq"],
                            "control_sum_sq": control["sum_sq"],
                            "extra_sum_sq": float(row["sum_sq"]) - float(control["sum_sq"]),
                            "sse_share": row["sse_share"],
                            "control_sse_share": control["sse_share"],
                        }
                    )
    write_csv(DIAG / "residual_extra_sse.csv", out)


def _concat(pattern: str, dest: Path, json_rows: bool = False, expand_windows: bool = False) -> None:
    rows: list[dict] = []
    for path in sorted(PARTS.glob(pattern)):
        if json_rows:
            payload = read_json(path)
            if expand_windows:
                windows = payload.pop("windows")
                row = {key: value for key, value in payload.items() if not isinstance(value, dict)}
                rows.append(row)
                for label, stats in windows.items():
                    rows.append({"tag": payload["tag"], "window": label, **stats})
            elif "rows" in payload and path.name.startswith("energy"):
                rows.extend(payload["rows"])
            else:
                rows.append({key: value for key, value in payload.items() if not isinstance(value, (dict, list))})
        else:
            if path.stat().st_size == 0:
                continue
            rows.extend(read_csv(path))
    if rows:
        write_csv(dest, rows)


def _correlations() -> None:
    from scipy.stats import pearsonr, spearmanr

    rows = []
    profiles = read_csv(DIAG / "residual_profiles.csv") if (DIAG / "residual_profiles.csv").is_file() else []
    field_time = read_csv(DIAG / "field_time.csv") if (DIAG / "field_time.csv").is_file() else []
    series = read_csv(DIAG / "interface_series.csv") if (DIAG / "interface_series.csv").is_file() else []
    near = read_csv(DIAG / "near_interface_residual_time.csv") if (DIAG / "near_interface_residual_time.csv").is_file() else []
    field_summary = read_csv(DIAG / "field_summary.csv") if (DIAG / "field_summary.csv").is_file() else []
    regions = read_csv(DIAG / "residual_regions.csv") if (DIAG / "residual_regions.csv").is_file() else []
    for tag in FOCUS:
        field_rows = [row for row in field_time if row["tag"] == tag]
        for layer in ("layer_1", "layer_2"):
            residual_rows = [row for row in profiles if row["tag"] == tag and row["grid"] == "800x4001" and row["layer"] == layer and row["axis"] == "t"]
            if len(field_rows) == len(residual_rows) and field_rows:
                rows.append(_corr_row(tag, "field_rmse_t_vs_residual_rmse_t", layer, "800x4001", [float(item["rmse"]) for item in field_rows], [float(item["rmse"]) for item in residual_rows], pearsonr, spearmanr))
            x_field = _field_x_profile(tag)
            x_res = [row for row in profiles if row["tag"] == tag and row["grid"] == "800x4001" and row["layer"] == layer and row["axis"] == "x"]
            if x_field and x_res:
                paired = _pair_x(x_field, x_res, layer)
                if paired:
                    rows.append(_corr_row(tag, "field_rmse_x_vs_residual_rmse_x", layer, "800x4001", paired[0], paired[1], pearsonr, spearmanr))
        jump = [row for row in series if row["tag"] == tag]
        band = [row for row in near if row["tag"] == tag]
        if len(jump) == len(band) and jump:
            for layer, key in (("layer_1", "rmse_layer_1"), ("layer_2", "rmse_layer_2")):
                rows.append(_corr_row(tag, "abs_delta_t_vs_near_residual", layer, "near_0.02_on_uniform_8001", [float(item["abs_delta_t"]) for item in jump], [float(item[key]) for item in band], pearsonr, spearmanr))
                rows.append(_corr_row(tag, "abs_delta_q_vs_near_residual", layer, "near_0.02_on_uniform_8001", [float(item["abs_delta_q"]) for item in jump], [float(item[key]) for item in band], pearsonr, spearmanr))
    _ = field_summary, regions
    write_csv(DIAG / "correlations.csv", rows)


def _field_x_profile(tag: str) -> list[tuple[float, float]]:
    path = PARTS / f"field_error_{tag}.npz"
    if not path.is_file():
        return []
    data = np.load(path)
    error = np.asarray(data["error"], dtype=np.float64)
    x = np.asarray(data["x"], dtype=np.float64)
    rmse = np.sqrt(np.mean(error * error, axis=0))
    return list(zip(x.tolist(), rmse.tolist(), strict=True))


def _pair_x(field_profile: list[tuple[float, float]], residual_rows: list[dict], layer: str) -> tuple[list[float], list[float]] | None:
    residual = {round(float(row["coordinate"]), 10): float(row["rmse"]) for row in residual_rows}
    left = []
    right = []
    for coord, value in field_profile:
        if layer == "layer_1" and coord >= INTERFACE:
            continue
        if layer == "layer_2" and coord <= INTERFACE:
            continue
        key = round(coord, 10)
        if key not in residual:
            return None
        left.append(value)
        right.append(residual[key])
    return left, right


def _corr_row(tag: str, name: str, layer: str, grid: str, left: list[float], right: list[float], pearsonr, spearmanr) -> dict:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        pearson = spearman = math.nan
    else:
        pearson = float(pearsonr(a, b).statistic)
        spearman = float(spearmanr(a, b).statistic)
    return {
        "tag": tag,
        "name": name,
        "layer": layer,
        "grid": grid,
        "n": int(a.size),
        "pearson": pearson,
        "spearman": spearman,
        "interpretation": "descriptive_not_causal",
        "serial_dependence": "times_or_neighbors_are_dependent_p_values_not_reported",
    }


def _plots(reference: dict) -> None:
    import matplotlib.pyplot as plt

    _plot_field_curves()
    _plot_field_maps()
    _plot_residual_profiles()
    _plot_bins()
    _plot_histograms()
    _plot_previews()
    _plot_maps()
    _plot_interface()
    _plot_energy()
    _ = reference


def _plot_field_curves() -> None:
    import matplotlib.pyplot as plt

    path = DIAG / "field_time.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    for metric, ylabel in (
        ("rmse", "RMSE температуры"),
        ("mae", "MAE температуры"),
        ("max_abs", "максимум |ошибки|"),
        ("relative_l2", "относительная L2 по времени"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
        for ax, letter in zip(axes, ("A", "D"), strict=True):
            for tag in [item for item in all_tags() if item == "C" or item.startswith(letter)]:
                series = [row for row in rows if row["tag"] == tag]
                if not series:
                    continue
                t = [float(row["t"]) for row in series]
                y = [float(row[metric]) for row in series]
                seed = seed_of(tag)
                if tag == "C":
                    ax.plot(t, y, color="black", lw=1.6, label="C")
                elif seed in (0, 5, 7):
                    ax.plot(t, y, color=seed_color(seed), lw=1.4, label=tag_label(tag))
                else:
                    ax.plot(t, y, color="#D0D0D0", lw=0.7)
            ax.set_title(letter)
            ax.set_xlabel("t")
            ax.legend()
        axes[0].set_ylabel(ylabel)
        fig.suptitle(f"{ylabel} на полной сетке FD 800×4001. Общая шкала. Серые линии — остальные seed.")
        save_figure(fig, f"field_{metric}_vs_time.png")


def _plot_field_maps() -> None:
    import matplotlib.pyplot as plt

    arrays = {}
    for tag in FOCUS:
        path = PARTS / f"field_error_{tag}.npz"
        if path.is_file():
            arrays[tag] = np.load(path)
    if "C" not in arrays:
        return
    finite = [np.percentile(np.abs(arrays[tag]["error"]), 99) for tag in arrays]
    vmax = float(max(finite))
    for seed in (0, 5, 7):
        needed = ("C", f"A{seed}", f"D{seed}")
        if any(tag not in arrays for tag in needed):
            continue
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharex=True, sharey=True)
        for ax, tag in zip(axes, ("C", f"A{seed}", f"D{seed}"), strict=True):
            if tag not in arrays:
                continue
            data = arrays[tag]
            image = ax.imshow(np.abs(data["error"]), origin="lower", aspect="auto", extent=(data["x"][0], data["x"][-1], data["t"][0], data["t"][-1]), vmin=0, vmax=vmax, cmap="magma")
            ax.axvline(INTERFACE, color="white", lw=0.6)
            ax.set_title(tag_label(tag))
            ax.set_xlabel("x")
        axes[0].set_ylabel("t")
        fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="|T_PINN − T_FD|")
        fig.suptitle(f"Абсолютная ошибка, seed {seed}. Общий vmax = 99-й перцентиль сравниваемых полей, {vmax:.3e}")
        save_figure(fig, f"field_abs_error_seed_{seed}.png")
        relatives = []
        for tag in ("C", f"A{seed}", f"D{seed}"):
            data = arrays[tag]
            relatives.append(np.abs(data["error"]) / np.maximum(np.abs(data["fd"]), RATIO_FLOOR))
        rel_vmax = float(max(np.percentile(item, 99) for item in relatives))
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharex=True, sharey=True)
        for ax, tag, relative in zip(axes, ("C", f"A{seed}", f"D{seed}"), relatives, strict=True):
            data = arrays[tag]
            image = ax.imshow(relative, origin="lower", aspect="auto", extent=(data["x"][0], data["x"][-1], data["t"][0], data["t"][-1]), vmin=0, vmax=rel_vmax, cmap="magma")
            ax.set_title(tag_label(tag))
            ax.set_xlabel("x")
        axes[0].set_ylabel("t")
        fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="|ошибка| / max(|T_FD|, 1e-8)")
        fig.suptitle(f"Относительная ошибка, seed {seed}. Общий vmax = максимум 99-х перцентилей трёх полей, {rel_vmax:.3e}")
        save_figure(fig, f"field_rel_error_seed_{seed}.png")
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharex=True, sharey=True)
        pairs = ((f"A{seed}", "C", "A − C"), (f"D{seed}", "C", "D − C"), (f"A{seed}", f"D{seed}", "A − D"))
        diffs = [arrays[a]["error"] - arrays[b]["error"] for a, b, _title in pairs]
        limit = float(max(np.percentile(np.abs(item), 99) for item in diffs))
        for ax, (left, right, title), diff in zip(axes, pairs, diffs, strict=True):
            image = ax.imshow(diff, origin="lower", aspect="auto", extent=(arrays[left]["x"][0], arrays[left]["x"][-1], arrays[left]["t"][0], arrays[left]["t"][-1]), cmap="coolwarm", vmin=-limit, vmax=limit)
            ax.axvline(INTERFACE, color="black", lw=0.5)
            ax.set_title(title)
            ax.set_xlabel("x")
        axes[0].set_ylabel("t")
        fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="разность температуры")
        fig.suptitle(f"Разность полей, seed {seed}. Общая симметричная шкала по 99-му перцентилю |разности|.")
        save_figure(fig, f"field_difference_seed_{seed}.png")
        for layer_name, mask in (("layer_1", arrays["C"]["x"] < INTERFACE), ("layer_2", arrays["C"]["x"] > INTERFACE)):
            fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=True)
            for ax, tag in zip(axes, ("C", f"A{seed}", f"D{seed}"), strict=True):
                data = arrays[tag]
                image = ax.imshow(np.abs(data["error"][:, mask]), origin="lower", aspect="auto", extent=(data["x"][mask][0], data["x"][mask][-1], data["t"][0], data["t"][-1]), vmin=0, vmax=vmax, cmap="magma")
                ax.set_title(tag_label(tag))
                ax.set_xlabel("x")
            axes[0].set_ylabel("t")
            fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="|T_PINN − T_FD|")
            fig.suptitle(f"{layer_name}, seed {seed}. Та же шкала, что у полной карты.")
            save_figure(fig, f"field_abs_error_{layer_name}_seed_{seed}.png")


def _plot_residual_profiles() -> None:
    import matplotlib.pyplot as plt

    path = DIAG / "residual_profiles.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    for axis, xlabel in (("t", "t"), ("x", "x")):
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), sharex=True, sharey="row")
        for row_id, layer in enumerate(("layer_1", "layer_2")):
            for col_id, letter in enumerate(("A", "D")):
                ax = axes[row_id, col_id]
                for tag in [item for item in all_tags() if item == "C" or item.startswith(letter)]:
                    series = [item for item in rows if item["tag"] == tag and item["grid"] == "800x4001" and item["layer"] == layer and item["axis"] == axis]
                    if not series:
                        continue
                    seed = seed_of(tag)
                    color = "black" if tag == "C" else seed_color(int(seed)) if seed in (0, 5, 7) else "#D0D0D0"
                    width = 1.5 if tag == "C" or seed in (0, 5, 7) else 0.7
                    ax.plot([float(item["coordinate"]) for item in series], [float(item["rmse"]) for item in series], color=color, lw=width, label=tag_label(tag) if tag == "C" or seed in (0, 5, 7) else None)
                ax.set_title(f"{letter}, {layer}")
                ax.set_xlabel(xlabel)
        axes[0, 0].set_ylabel("RMSE невязки")
        axes[1, 0].set_ylabel("RMSE невязки")
        axes[0, 0].legend()
        fig.suptitle(f"RMSE strong-form по {xlabel}, сетка 800×4001. Общая шкала внутри столбца не смешивает слои.")
        save_figure(fig, f"residual_profile_{axis}_800x4001.png")


def _plot_bins() -> None:
    import matplotlib.pyplot as plt

    path = DIAG / "residual_bins.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    tags = [tag for tag in ("C", "A0", "A5", "A7", "D0", "D5", "D7") if any(row["tag"] == tag and row["grid"] == "800x4001" for row in rows)]
    if not tags:
        return
    for layer in ("layer_1", "layer_2"):
        matrices = []
        for tag in tags:
            matrix = np.full((len(TIME_LABELS), len(DISTANCE_LABELS)), np.nan)
            for row in rows:
                if row["tag"] == tag and row["grid"] == "800x4001" and row["layer"] == layer:
                    matrix[TIME_LABELS.index(row["time"]), DISTANCE_LABELS.index(row["distance"])] = float(row["rmse"])
            matrices.append(matrix)
        vmax = float(np.nanpercentile(np.stack(matrices), 95))
        fig, axes = plt.subplots(1, len(tags), figsize=(2.4 * len(tags), 5.8), sharey=True)
        if len(tags) == 1:
            axes = [axes]
        for ax, tag, matrix in zip(axes, tags, matrices, strict=True):
            image = ax.imshow(matrix, origin="lower", aspect="auto", vmin=0, vmax=vmax, cmap="magma")
            ax.set_title(tag)
            ax.set_xticks(range(len(DISTANCE_LABELS)), DISTANCE_LABELS, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(TIME_LABELS)), TIME_LABELS, fontsize=7)
            ax.set_xlabel("|x − 0.5|")
        fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02, label="RMSE невязки")
        fig.suptitle(f"{layer}, сетка 800×4001. Общий vmax — 95-й перцентиль ячеек. Яркая ячейка — больший RMSE, не отдельный максимум.")
        save_figure(fig, f"residual_bins_{layer}_800x4001.png")


def _plot_histograms() -> None:
    import matplotlib.pyplot as plt

    tags = [tag for tag in ("C", "A0", "A5", "D5", "A7") if (PARTS / f"residual_{tag}_800x4001.json").is_file()]
    if not tags:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    centers = np.sqrt(HIST_EDGES[:-1] * HIST_EDGES[1:])
    for ax, layer in zip(axes, ("layer_1", "layer_2"), strict=True):
        for tag in tags:
            payload = read_json(PARTS / f"residual_{tag}_800x4001.json")
            counts = np.asarray(payload["layers"][layer]["histogram_counts"], dtype=np.float64)
            density = counts / max(counts.sum(), 1.0)
            ax.plot(centers, density, label=tag, lw=1.4)
        ax.set_xscale("log")
        ax.set_xlabel("|невязка|")
        ax.set_title(layer)
        ax.legend()
    axes[0].set_ylabel("доля точек")
    fig.suptitle("Распределение |невязки| на сетке 800×4001. Одинаковые логарифмические бины.")
    save_figure(fig, "residual_histogram_800x4001.png")


def _plot_previews() -> None:
    import matplotlib.pyplot as plt

    tags = [tag for tag in FOCUS if (PARTS / f"preview_{tag}_800x4001_layer_1.npz").is_file()]
    if not tags:
        return
    loaded = {tag: {layer: np.load(PARTS / f"preview_{tag}_800x4001_{layer}.npz") for layer in ("layer_1", "layer_2")} for tag in tags}
    vmax = max(float(np.percentile(loaded[tag][layer]["block_rmse"], 99)) for tag in tags for layer in ("layer_1", "layer_2"))
    fig, axes = plt.subplots(len(tags), 2, figsize=(8.4, 2.1 * len(tags)), sharex=True, squeeze=False)
    for row, tag in enumerate(tags):
        for col, layer in enumerate(("layer_1", "layer_2")):
            data = loaded[tag][layer]
            image = axes[row, col].imshow(data["block_rmse"], origin="lower", aspect="auto", extent=(data["x"][0], data["x"][-1], data["t"][0], data["t"][-1]), vmin=0, vmax=vmax, cmap="magma")
            axes[row, col].set_title(f"{tag} {layer}")
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, label="блочный RMSE |невязки|")
    fig.suptitle("Сетка 800×4001, блок из 8 уровней времени. Общая шкала по 99-му перцентилю.")
    save_figure(fig, "residual_block_rmse_800x4001.png")


def _plot_maps() -> None:
    import matplotlib.pyplot as plt

    tags = [tag for tag in FOCUS if (PARTS / f"map_{tag}.npz").is_file()]
    if not tags:
        return
    loaded = {tag: np.load(PARTS / f"map_{tag}.npz") for tag in tags}
    abs_values = np.concatenate([np.abs(loaded[tag]["residual_1"]).ravel() for tag in tags] + [np.abs(loaded[tag]["residual_2"]).ravel() for tag in tags])
    signed_limit = float(np.percentile(abs_values, 99))
    abs_limit = signed_limit
    square_limit = float(np.percentile(abs_values**2, 99))
    for tag in tags:
        data = loaded[tag]
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), sharey=True)
        panels = (
            (0, data["x1"], data["residual_1"], "слой 1"),
            (1, data["x2"], data["residual_2"], "слой 2"),
        )
        for row, x, residual, name in panels:
            fields = (residual, np.abs(residual), residual**2)
            limits = ((-signed_limit, signed_limit), (0, abs_limit), (0, square_limit))
            cmaps = ("coolwarm", "magma", "magma")
            titles = ("знаковая невязка", "|невязка|", "квадрат невязки")
            for col in range(3):
                ax = axes[row, col]
                vmin, vmax = limits[col]
                image = ax.pcolormesh(x, data["t"], fields[col], shading="auto", cmap=cmaps[col], vmin=vmin, vmax=vmax)
                ax.set_title(f"{name}, {titles[col]}")
                fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"{tag_label(tag)}, карта plot_axes. Общие пределы по 99-му перцентилю семи checkpoint. Оси x, t неравномерны.")
        save_figure(fig, f"residual_map_{tag}.png")


def _plot_interface() -> None:
    import matplotlib.pyplot as plt

    path = DIAG / "interface_series.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    for key, ylabel, filename in (
        ("delta_t", "ΔT = T1 − T2", "interface_delta_t_signed.png"),
        ("abs_delta_t", "|ΔT|", "interface_delta_t_abs.png"),
        ("delta_q", "Δq = q1 − q2", "interface_delta_q_signed.png"),
        ("abs_delta_q", "|Δq|", "interface_delta_q_abs.png"),
    ):
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        for tag in FOCUS:
            series = [row for row in rows if row["tag"] == tag]
            if not series:
                continue
            ax.plot([float(row["t"]) for row in series], [float(row[key]) for row in series], lw=1.2, label=tag_label(tag))
        ax.set_xlabel("t")
        ax.set_ylabel(ylabel)
        ax.legend(ncol=2)
        ax.set_title(f"{ylabel} на равномерных 8001 узлах. q = k dT/dx. Общая шкала.")
        save_figure(fig, filename)


def _plot_energy() -> None:
    import matplotlib.pyplot as plt

    path = DIAG / "energy.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    metrics = ("global_raw", "global_raw_abs", "layer_1_raw", "layer_2_raw", "interface_flux_integral", "identity_gap")
    tags = [tag for tag in FOCUS if any(row["tag"] == tag for row in rows)]
    if not tags:
        return
    windows = ["[0, 0.001]", "[0.001, 0.01]", "[0.01, 0.1]", "[0, 0.1]"]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10.5, 11.0), sharex=True)
    for ax, metric in zip(axes, metrics, strict=True):
        width = 0.1
        for index, tag in enumerate(tags):
            ys = []
            missing = False
            for window in windows:
                found = [row for row in rows if row["tag"] == tag and _window_name(row) == window]
                if not found:
                    missing = True
                    break
                value = float(found[0]["global_raw"] if metric == "global_raw_abs" else found[0][metric])
                ys.append(abs(value) if metric == "global_raw_abs" else value)
            if missing:
                continue
            shift = (index - (len(tags) - 1) / 2) * width
            ax.bar(np.arange(len(windows)) + shift, ys, width=width, label=tag if metric == "global_raw" else None)
        ax.set_ylabel("|global raw|" if metric == "global_raw_abs" else metric)
    axes[-1].set_xticks(range(len(windows)), windows)
    axes[0].legend(ncol=4)
    fig.suptitle("Энергия по окнам. global_raw — знаковый, global_raw_abs — его модуль. identity_gap — невязка тождества, не консервативность.")
    save_figure(fig, "energy_windows.png")


def _window_name(row: dict) -> str:
    return f"[{_trim(row['t_a'])}, {_trim(row['t_b'])}]"


def _trim(text: str) -> str:
    value = float(text)
    return "0" if abs(value) < 1e-15 else f"{value:g}"
