"""E4.18. Диагностика веса локального physics loss по сохранённым E4.15 и E4.17.

Обучение, LBFGS, Adam, генерация точек и запись в чужие каталоги запрещены.
Новые файлы пишутся только в experiments/E4.18.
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

from thermal_protection.collocation.interface_times import load_interface_sample
from thermal_protection.evaluation import field_metrics, predict_field
from thermal_protection.evaluation.extended_robustness import expected_best_checkpoint, find_optimizer_state
from thermal_protection.evaluation.residual_localization import (
    _residual_block,
    distance_bin_index,
    interface_coupling,
    layer_balance_rows,
    mean_layer_rmse,
    scan_models,
    time_bin_index,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair, _load_points
from thermal_protection.experiments.exp4_11_interface_recovery import FULL_ADAM_STEPS, _tensor_hash
from thermal_protection.experiments.exp4_12_interface_robustness import GRID_NAMES, _axes, _batch_checksums
from thermal_protection.experiments.exp4_13_extended_robustness import _e410_checkpoint
from thermal_protection.experiments.exp4_15_local_time import (
    EXTENDED_BAND,
    _collocation_path,
    _e413_dir,
    _pair_fingerprint,
)
from thermal_protection.experiments.exp4_9_residual_localization import _load_batch, _load_reference, _score_pair
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.interface_recovery import _losses

SEEDS = (0, 5, 7)
EXPERIMENTS = ("E4.15", "E4.17")
PRIMARY = "800x4001"
WINDOWS = (
    ("W1", (0,), "[0, 1e-4)"),
    ("W2", (1,), "[1e-4, 1e-3)"),
    ("W3", (2,), "[1e-3, 5e-3)"),
    ("W4", (3,), "[5e-3, 1e-2)"),
    ("W5", (4, 5), "[1e-2, 0.1]"),
)
BANDS = (
    ("X1", (0,), "|x-0.5|<0.005"),
    ("X2", (1,), "0.005<=|x-0.5|<0.01"),
    ("X3", (2,), "0.01<=|x-0.5|<0.02"),
    ("X4", (3,), "0.02<=|x-0.5|<0.05"),
    ("X5", (4,), "|x-0.5|>=0.05"),
)
STRONG_TOL = 1e-4
FIELD_TOL = 1e-5
TARGET_TOL = 1e-4
EPS_RATIO = 1e-30
TAIL_EPS = 1e-6


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _artifact() -> Path:
    return Path(__file__).resolve().parent / "E4.18"


def _exp_dir(name: str) -> Path:
    return Path(__file__).resolve().parent / name


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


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
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in keys})


def _csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.16g}"
    if isinstance(value, (np.floating,)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        return f"{number:.16g}"
    return value


def _materials(problem: TwoLayerTransient):
    return (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )


def _state_gap(before: list[tuple[str, torch.Tensor]], model: torch.nn.Module) -> float:
    current = model.state_dict()
    gap = 0.0
    for name, tensor in before:
        other = current[name].detach().cpu()
        gap = max(gap, float((tensor - other).abs().max()))
    return gap


def _snapshot(model_1, model_2) -> tuple[list, list]:
    left = [(name, value.detach().cpu().clone()) for name, value in model_1.state_dict().items()]
    right = [(name, value.detach().cpu().clone()) for name, value in model_2.state_dict().items()]
    return left, right


def _shapes(model_1, model_2) -> list[list]:
    rows = []
    for label, model in (("layer_1", model_1), ("layer_2", model_2)):
        for name, value in model.state_dict().items():
            rows.append([label, name, list(value.shape), str(value.dtype).replace("torch.", "")])
    return rows


def _flat_grad(model_1, model_2) -> torch.Tensor:
    parts = []
    for model in (model_1, model_2):
        for parameter in model.parameters():
            if parameter.grad is None:
                parts.append(torch.zeros(parameter.numel(), dtype=torch.float64))
            else:
                parts.append(parameter.grad.detach().reshape(-1).double().cpu())
    return torch.cat(parts)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> tuple[float, float, float]:
    left_norm = float(torch.linalg.vector_norm(left))
    right_norm = float(torch.linalg.vector_norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return math.nan, left_norm, right_norm
    return float(torch.dot(left, right) / (left_norm * right_norm)), left_norm, right_norm


def _stats(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    count = int(flat.size)
    empty = {
        "count": 0.0,
        "rmse": math.nan,
        "mae": math.nan,
        "median_abs": math.nan,
        "p90": math.nan,
        "p95": math.nan,
        "p99": math.nan,
        "max_abs": math.nan,
        "sse": 0.0,
        "mean_signed": math.nan,
        "sse_share_top_1pct": math.nan,
        "sse_share_top_5pct": math.nan,
        "sse_share_top_10pct": math.nan,
        "winsor_rmse_drop_top_1pct": math.nan,
    }
    if count == 0:
        return empty
    absolute = np.abs(flat)
    sse = float(np.dot(flat, flat))
    order = np.argsort(absolute, kind="mergesort")

    def share(fraction: float) -> float:
        kept = max(1, int(math.ceil(fraction * count)))
        chosen = flat[order[-kept:]]
        top = float(np.dot(chosen, chosen))
        return top / sse if sse > 0.0 else math.nan

    drop = max(1, int(math.floor(0.01 * count)))
    kept_values = flat[order[:-drop]] if drop < count else flat
    winsor = float(math.sqrt(np.mean(np.square(kept_values)))) if kept_values.size else math.nan
    return {
        "count": float(count),
        "rmse": float(math.sqrt(sse / count)),
        "mae": float(np.mean(absolute)),
        "median_abs": float(np.median(absolute)),
        "p90": float(np.percentile(absolute, 90)),
        "p95": float(np.percentile(absolute, 95)),
        "p99": float(np.percentile(absolute, 99)),
        "max_abs": float(absolute.max()),
        "sse": sse,
        "mean_signed": float(np.mean(flat)),
        "sse_share_top_1pct": share(0.01),
        "sse_share_top_5pct": share(0.05),
        "sse_share_top_10pct": share(0.10),
        "winsor_rmse_drop_top_1pct": winsor,
    }


def _assert_partition(ids: np.ndarray, groups: tuple) -> None:
    covered = np.zeros(ids.shape, dtype=np.int64)
    for _, bins, _label in groups:
        covered += np.isin(ids, bins).astype(np.int64)
    if not np.all(covered == 1):
        raise RuntimeError("окна времени или полосы расстояния не образуют разбиение сетки")


def _breakdown(residual: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float, layer: str) -> tuple[list, list, list]:
    time_ids = time_bin_index(t)
    distance_ids = distance_bin_index(np.abs(x - interface))
    _assert_partition(time_ids, WINDOWS)
    _assert_partition(distance_ids, BANDS)
    temporal = []
    spatial = []
    crossed = []
    for name, bins, label in WINDOWS:
        mask = np.isin(time_ids, bins)
        temporal.append({"layer": layer, "window": name, "window_label": label, **_stats(residual[mask])})
    for name, bins, label in BANDS:
        mask = np.isin(distance_ids, bins)
        spatial.append({"layer": layer, "band": name, "band_label": label, **_stats(residual[:, mask])})
    for time_name, time_bins, time_label in WINDOWS:
        time_mask = np.isin(time_ids, time_bins)
        for band_name, band_bins, band_label in BANDS:
            band_mask = np.isin(distance_ids, band_bins)
            block = residual[np.ix_(time_mask, band_mask)]
            crossed.append(
                {
                    "layer": layer,
                    "window": time_name,
                    "window_label": time_label,
                    "band": band_name,
                    "band_label": band_label,
                    **_stats(block),
                }
            )
    return temporal, spatial, crossed


def _target_block(residual: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_ids = time_bin_index(t)
    distance_ids = distance_bin_index(np.abs(x - interface))
    time_mask = time_ids == 2
    space_mask = distance_ids == 0
    return residual[np.ix_(time_mask, space_mask)], x[space_mask], t[time_mask]


def _target_record(residual: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float) -> dict:
    block, x_band, t_band = _target_block(residual, x, t, interface)
    record = _stats(block)
    if block.size == 0:
        record["argmax_x"] = math.nan
        record["argmax_t"] = math.nan
        record["argmax_signed"] = math.nan
        return record
    flat_index = int(np.argmax(np.abs(block)))
    time_index, space_index = np.unravel_index(flat_index, block.shape)
    record["argmax_x"] = float(x_band[space_index])
    record["argmax_t"] = float(t_band[time_index])
    record["argmax_signed"] = float(block[time_index, space_index])
    record["argmax_distance"] = float(abs(x_band[space_index] - interface))
    return record


def _field_windows(predicted: np.ndarray, reference: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float) -> list[dict]:
    time_ids = time_bin_index(t)
    rows = []
    masks = [("domain", np.ones(t.size, dtype=bool), np.ones(x.size, dtype=bool))]
    masks.append(("layer_1", np.ones(t.size, dtype=bool), x < interface))
    masks.append(("layer_2", np.ones(t.size, dtype=bool), x > interface))
    for name, bins, _label in WINDOWS:
        masks.append((f"time_{name}", np.isin(time_ids, bins), np.ones(x.size, dtype=bool)))
        masks.append((f"layer_1_time_{name}", np.isin(time_ids, bins), x < interface))
    target_t = time_ids == 2
    target_x = (x < interface) & (np.abs(x - interface) < 0.005)
    masks.append(("target_cell_layer_1", target_t, target_x))
    for name, time_mask, space_mask in masks:
        metrics = field_metrics(predicted[np.ix_(time_mask, space_mask)], reference[np.ix_(time_mask, space_mask)])
        row = {"region": name, "count": float(np.count_nonzero(time_mask) * np.count_nonzero(space_mask))}
        row.update(metrics.as_dict())
        rows.append(row)
    return rows


def _weights() -> dict[str, float]:
    config = _read_json(_exp_dir("E4.15") / "config" / "experiment_config.json")
    return {key: float(value) for key, value in config["weights"].items()}


def _lambda_of(experiment: str) -> float:
    config = _read_json(_exp_dir(experiment) / "config" / "experiment_config.json")
    return float(config["lambda_local"])


def _checkpoint(experiment: str, seed: int) -> Path:
    return _exp_dir(experiment) / "seeds" / f"seed_{seed}" / "checkpoint.pt"


def _history_path(experiment: str, seed: int) -> Path:
    return _exp_dir(experiment) / "seeds" / f"seed_{seed}" / "history.npz"


def _train_path(experiment: str, seed: int) -> Path:
    return _exp_dir(experiment) / "seeds" / f"seed_{seed}" / "train.json"


def _published_path(experiment: str, seed: int) -> Path:
    return _exp_dir(experiment) / "evaluation" / "raw" / f"{experiment}_seed_{seed}.json"


def _model_dir() -> Path:
    return _artifact() / "evaluation" / "models"


def _clear_input_grad(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if tensor.grad is not None:
            tensor.grad = None


def preflight() -> dict:
    artifact = _artifact()
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    config_15 = _read_json(_exp_dir("E4.15") / "config" / "experiment_config.json")
    config_17 = _read_json(_exp_dir("E4.17") / "config" / "experiment_config.json")
    samples = _read_json(_e413_dir() / "samples.json")
    lambda_15 = float(config_15["lambda_local"])
    lambda_17 = float(config_17["lambda_local"])
    add("lambda_increased", lambda_17 > lambda_15, f"{lambda_15:.16e} -> {lambda_17:.16e}, отношение {lambda_17 / lambda_15:.6f}")
    frozen_keys = (
        "lambda_temperature",
        "lambda_flux",
        "adam_steps",
        "lbfgs_steps",
        "adam_lr",
        "clip_norm",
        "include_initial",
        "protocol",
        "start_fingerprint",
    )
    frozen_ok = True
    frozen_notes = []
    for key in frozen_keys:
        left = config_15.get(key)
        right = config_17.get(key)
        same = left == right
        frozen_ok = frozen_ok and same
        if not same:
            frozen_notes.append(f"{key}: {left} != {right}")
    weights_same = config_15["weights"] == config_17["weights"]
    frozen_ok = frozen_ok and weights_same
    if not weights_same:
        frozen_notes.append("weights различаются")
    add("only_lambda_local_in_config", frozen_ok, "конфигурации совпали вне λ_local" if frozen_ok else "; ".join(frozen_notes))
    init_path = Path(_e410_checkpoint())
    add("e410_checkpoint_exists", init_path.is_file(), str(init_path))
    problem = TwoLayerTransient()
    init_state = torch.load(init_path, map_location="cpu", weights_only=False)
    add("e410_has_no_optimizer", not find_optimizer_state(init_state), "в E4.10 B нет ключей оптимизатора")
    init_models = _fresh_pair(problem, torch.device("cpu"), init_state)
    init_fingerprint = _pair_fingerprint(*init_models)
    add("e410_fingerprint", init_fingerprint == config_15["start_fingerprint"], init_fingerprint)
    reference_shapes = None
    fingerprints = {"seeds": {}, "init_checkpoint_sha256": _sha256(init_path), "init_fingerprint": init_fingerprint}
    local_reference = _exp_dir("E4.15") / "data" / "local_points_extended.pt"
    add("local_points_file", local_reference.is_file(), str(local_reference))
    local_payload = torch.load(local_reference, map_location="cpu", weights_only=False)
    local_hashes = {
        key: _tensor_hash(local_payload[key]) for key in ("x_1", "t_1", "x_2", "t_2")
    }
    fingerprints["local_points_sha256"] = _sha256(local_reference)
    fingerprints["local_tensor_hashes"] = local_hashes
    summary_path = _exp_dir("E4.15") / "data" / "local_sampling_summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        saved = summary.get("e415", {}).get("checksums", {})
        match = all(local_hashes[key] == saved.get(key) for key in local_hashes)
        add("local_hashes_match_e415_summary", match, "checksum x/t локальной полосы")
    else:
        add("local_hashes_match_e415_summary", False, "нет local_sampling_summary.json")
    grid = _axes(problem)[PRIMARY]
    fingerprints["grid_800"] = {
        "n_x": int(grid[0].size),
        "n_t": int(grid[1].size),
        "x_sha256": hashlib.sha256(np.ascontiguousarray(grid[0]).tobytes()).hexdigest(),
        "t_sha256": hashlib.sha256(np.ascontiguousarray(grid[1]).tobytes()).hexdigest(),
    }
    add(
        "evaluation_grid_function_shared",
        list(GRID_NAMES) == ["800x4001", "1600x8001", "interface_refined"],
        "E4.15 и E4.17 вызывают один _axes и один список сеток",
    )
    fd_path = _root() / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"
    add("fd_reference_exists", fd_path.is_file(), str(fd_path))
    fingerprints["fd_reference_sha256"] = _sha256(fd_path) if fd_path.is_file() else None
    reference = _load_reference(problem)
    same_x = bool(np.allclose(reference.x, grid[0]))
    same_t = bool(np.allclose(reference.t, grid[1]))
    add("fd_grid_matches_800x4001", same_x and same_t, f"x {same_x}, t {same_t}, shape {reference.temperature.shape}")
    for seed in SEEDS:
        seed_record = {}
        for experiment in EXPERIMENTS:
            train = _read_json(_train_path(experiment, seed))
            checkpoint = _checkpoint(experiment, seed)
            history = _history_path(experiment, seed)
            exists = checkpoint.is_file() and history.is_file()
            add(f"{experiment}_seed_{seed}_files", exists, f"checkpoint {checkpoint.is_file()}, history {history.is_file()}")
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            optimizer_keys = find_optimizer_state(state)
            add(f"{experiment}_seed_{seed}_no_optimizer", not optimizer_keys, "checkpoint без состояния оптимизатора" if not optimizer_keys else str(optimizer_keys))
            models = _fresh_pair(problem, torch.device("cpu"), state)
            fingerprint = _pair_fingerprint(*models)
            add(f"{experiment}_seed_{seed}_fingerprint", fingerprint == train["final_fingerprint"], fingerprint)
            add(f"{experiment}_seed_{seed}_start", train["start_fingerprint"] == init_fingerprint, train["start_fingerprint"])
            shapes = _shapes(*models)
            if reference_shapes is None:
                reference_shapes = shapes
            add(f"{experiment}_seed_{seed}_architecture", shapes == reference_shapes, f"тензоров состояния {len(shapes)}")
            loaded = np.load(history)
            keys = set(loaded.files)
            needed = {"total", "local", "local_weighted", "temperature", "temperature_weighted", "physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux", "parameter_grad_norm", "learning_rate", "stage"}
            missing = sorted(needed - keys)
            add(f"{experiment}_seed_{seed}_history_keys", not missing, "все нужные ряды есть" if not missing else "нет " + ", ".join(missing))
            totals = [float(value) for value in loaded["total"]]
            opening = float(train["opening"]["total"])
            best = expected_best_checkpoint(totals, opening, FULL_ADAM_STEPS)
            recorded_index = int(train["best_index"])
            add(
                f"{experiment}_seed_{seed}_best_rule",
                int(best["best_index"]) == recorded_index and best["best_stage"] == train["best_stage"],
                f"история {best['best_index']} {best['best_stage']}, train.json {recorded_index} {train['best_stage']}",
            )
            best_local = float(loaded["local"][recorded_index])
            best_total = float(loaded["total"][recorded_index])
            best_share = float(loaded["local_weighted"][recorded_index]) / best_total
            checksums = train["checksums"]
            expected = samples["per_seed"][str(seed)]
            base_ok = all(checksums[key] == expected[key] for key in ("base_x", "base_t", "base_x_2", "base_t_2"))
            add(f"{experiment}_seed_{seed}_base_points", base_ok, "checksum базовых точек совпал с samples.json E4.13")
            local_copy = _exp_dir(experiment) / "seeds" / f"seed_{seed}" / "local_points.pt"
            if experiment == "E4.15":
                local_ok = local_copy.is_file() and _sha256(local_copy) == fingerprints["local_points_sha256"]
                add(f"{experiment}_seed_{seed}_local_points", local_ok, "копия полосы совпала с data/local_points_extended.pt" if local_ok else str(local_copy))
            else:
                local_ok = local_copy.is_file() and _sha256(local_copy) == fingerprints["local_points_sha256"]
                add(f"{experiment}_seed_{seed}_local_points", local_ok, "копия полосы совпала с E4.15")
            batch = _load_batch(_collocation_path(seed), torch.device("cpu"))
            recomputed = _batch_checksums(batch)
            recompute_ok = all(recomputed[key] == checksums[key] for key in ("base_x", "base_t", "base_x_2", "base_t_2"))
            add(f"{experiment}_seed_{seed}_base_recomputed", recompute_ok, "повторный hash исходного collocation.pt")
            seed_record[experiment] = {
                "checkpoint_sha256": _sha256(checkpoint),
                "history_sha256": _sha256(history),
                "final_fingerprint": fingerprint,
                "start_fingerprint": train["start_fingerprint"],
                "best_index": recorded_index,
                "best_stage": train["best_stage"],
                "best_total": best_total,
                "best_local": best_local,
                "best_local_weighted": float(loaded["local_weighted"][recorded_index]),
                "best_local_share": best_share,
                "opening_local": float(train["opening"]["local"]),
                "opening_temperature_weighted": float(train["opening"]["temperature_weighted"]),
                "lambda_local": float(train["coefficients"]["lambda_local"]),
                "history_length": int(loaded["total"].shape[0]),
                "base_checksums": checksums,
            }
            del models, state, loaded
        left = seed_record["E4.15"]["base_checksums"]
        right = seed_record["E4.17"]["base_checksums"]
        interior_keys = ("base_x", "base_t", "base_x_2", "base_t_2", "base_interface_t", "base_left_t")
        same_base = all(left.get(key) == right.get(key) for key in interior_keys)
        omitted = sorted(set(left) - set(right))
        add(
            f"seed_{seed}_base_points_shared",
            same_base,
            "внутренние и граничные checksum совпали" if same_base else "внутренние checksum различаются",
        )
        if omitted:
            metadata = "E4.17 не записал в train.json ключи " + ", ".join(omitted) + "; файлы полосы и исходный collocation.pt при этом совпали"
        else:
            metadata = "набор ключей checksum в train.json совпал"
        add(f"seed_{seed}_checksum_metadata", same_base, metadata)
        same_start = seed_record["E4.15"]["start_fingerprint"] == seed_record["E4.17"]["start_fingerprint"] == init_fingerprint
        add(f"seed_{seed}_same_start", same_start, "старт E4.10 B")
        fingerprints["seeds"][str(seed)] = seed_record
    failed = [item["name"] for item in checks if not item["passed"]]
    status = "pass" if not failed else "fail"
    payload = {"status": status, "failed": failed, "checks": checks, "fingerprints": fingerprints}
    _write_json(artifact / "preflight" / "fingerprints.json", fingerprints)
    _write_json(artifact / "preflight" / "preflight.json", payload)
    lines = [
        "# E4.18. Preflight",
        "",
        f"Статус: `{status}`.",
        "",
        "Проверены сохранённые checkpoint, history, конфигурации, базовые и локальные точки, сетка 800×4001 и правило лучшего checkpoint. Модели на этом шаге загружались на CPU и не сохранялись.",
        "",
        "Имя `final_fingerprint` в train.json — отпечаток лучшего состояния, которое лежит в `checkpoint.pt` под ключами `model_layer_1` и `model_layer_2`. Последний шаг хранится отдельно в `last_checkpoint.pt` и в оценке не используется.",
        "",
        "| Проверка | Статус | Деталь |",
        "|---|---|---|",
    ]
    for item in checks:
        lines.append(f"| {item['name']} | {'pass' if item['passed'] else 'fail'} | {item['detail']} |")
    if failed:
        lines.extend(["", "Отказы: " + ", ".join(failed), "", "Исторические файлы E4.15 и E4.17 не изменялись."])
    else:
        lines.extend(["", "Расхождений, которые требовали бы остановки, нет. Исторические файлы не изменялись."])
    (artifact / "preflight" / "preflight.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"preflight {status}", flush=True)
    return payload


def _history_rows(experiment: str, seed: int, weights: dict[str, float], lambda_local: float, lambda_temperature: float) -> tuple[list[dict], dict]:
    train = _read_json(_train_path(experiment, seed))
    loaded = np.load(_history_path(experiment, seed))
    stages = [str(item) for item in loaded["stage"]]
    count = int(loaded["total"].shape[0])
    rows = []
    opening = train["opening"]
    opening_row = _component_row(experiment, seed, -1, "opening", opening, weights, lambda_local, lambda_temperature, None, None)
    rows.append(opening_row)
    gaps = []
    for index in range(count):
        record = {key: float(loaded[key][index]) for key in loaded.files if key != "stage"}
        row = _component_row(experiment, seed, index, stages[index], record, weights, lambda_local, lambda_temperature, record.get("parameter_grad_norm"), record.get("learning_rate"))
        gaps.append(abs(row["reconstruction_gap"]))
        rows.append(row)
    best_index = int(train["best_index"])
    summary = {
        "experiment": experiment,
        "seed": seed,
        "best_index": best_index,
        "best_stage": train["best_stage"],
        "history_length": count,
        "max_reconstruction_gap": float(max(gaps) if gaps else math.nan),
        "opening_local": float(opening["local"]),
        "best_local": float(loaded["local"][best_index]),
        "min_local": float(np.min(loaded["local"])),
        "min_local_index": int(np.argmin(loaded["local"])),
        "best_local_weighted": float(loaded["local_weighted"][best_index]),
        "best_temperature_weighted": float(loaded["temperature_weighted"][best_index]),
        "best_total": float(loaded["total"][best_index]),
        "best_R": float(loaded["local_weighted"][best_index]) / (float(loaded["temperature_weighted"][best_index]) + EPS_RATIO),
        "best_local_share": float(loaded["local_weighted"][best_index]) / float(loaded["total"][best_index]),
        "opening_R": float(opening["local_weighted"]) / (float(opening["temperature_weighted"]) + EPS_RATIO),
        "opening_local_share": float(opening["local_weighted"]) / float(opening["total"]),
        "learning_rate_adam_unique": sorted({float(value) for value in loaded["learning_rate"][:FULL_ADAM_STEPS]}),
        "learning_rate_lbfgs_unique": sorted({float(value) for value in loaded["learning_rate"][FULL_ADAM_STEPS:]}),
        "grad_norm_at_best": float(loaded["parameter_grad_norm"][best_index]),
        "component_gradients_stored": False,
    }
    for name in ("physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux", "temperature", "local", "total"):
        summary[f"opening_{name}"] = float(opening[name])
        summary[f"best_{name}"] = float(loaded[name][best_index])
    return rows, summary


def _component_row(experiment, seed, step, stage, record, weights, lambda_local, lambda_temperature, grad_norm, learning_rate) -> dict:
    def raw(name: str) -> float:
        return float(record[name])

    weighted = {
        "physics_1_weighted": weights["physics_1"] * raw("physics_1"),
        "physics_2_weighted": weights["physics_2"] * raw("physics_2"),
        "boundary_weighted": weights["boundary"] * raw("boundary"),
        "interface_temperature_weighted": weights["interface_temperature"] * raw("interface_temperature"),
        "interface_flux_weighted": weights["interface_flux"] * raw("interface_flux"),
    }
    local_weighted = raw("local_weighted") if "local_weighted" in record else lambda_local * raw("local")
    temperature_weighted = raw("temperature_weighted") if "temperature_weighted" in record else lambda_temperature * raw("temperature")
    flux_weighted = raw("flux_weighted") if "flux_weighted" in record else 0.0
    reconstructed = sum(weighted.values()) + local_weighted + temperature_weighted + flux_weighted
    total = raw("total")
    return {
        "experiment": experiment,
        "seed": seed,
        "step": step,
        "stage": stage,
        "total": total,
        "base": raw("base"),
        "local": raw("local"),
        "local_weighted": local_weighted,
        "temperature": raw("temperature"),
        "temperature_weighted": temperature_weighted,
        "flux": raw("flux"),
        "flux_weighted": flux_weighted,
        "physics_1": raw("physics_1"),
        "physics_2": raw("physics_2"),
        "boundary": raw("boundary"),
        "interface_temperature": raw("interface_temperature"),
        "interface_flux": raw("interface_flux"),
        **weighted,
        "parameter_grad_norm": None if grad_norm is None else float(grad_norm),
        "learning_rate": None if learning_rate is None else float(learning_rate),
        "R": local_weighted / (temperature_weighted + EPS_RATIO),
        "local_share_of_total": local_weighted / total if total != 0.0 else math.nan,
        "reconstructed_total": reconstructed,
        "reconstruction_gap": reconstructed - total,
    }


def history() -> dict:
    weights = _weights()
    lambda_temperature = float(_read_json(_exp_dir("E4.15") / "config" / "experiment_config.json")["lambda_temperature"])
    rows = []
    summaries = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            part, summary = _history_rows(experiment, seed, weights, _lambda_of(experiment), lambda_temperature)
            rows.extend(part)
            summaries.append(summary)
            print(
                f"history {experiment} seed {seed}: local {summary['opening_local']:.6g} -> {summary['best_local']:.6g}, "
                f"доля {summary['best_local_share']:.4%}, R {summary['best_R']:.4g}, зазор реконструкции {summary['max_reconstruction_gap']:.3e}",
                flush=True,
            )
    _csv(_artifact() / "history" / "loss_components.csv", rows)
    ratio_rows = []
    for row in rows:
        ratio_rows.append(
            {
                "experiment": row["experiment"],
                "seed": row["seed"],
                "step": row["step"],
                "stage": row["stage"],
                "local_weighted": row["local_weighted"],
                "temperature_weighted": row["temperature_weighted"],
                "R": row["R"],
                "local_share_of_total": row["local_share_of_total"],
                "total": row["total"],
                "local": row["local"],
            }
        )
    _csv(_artifact() / "history" / "weighted_loss_ratios.csv", ratio_rows)
    _write_json(_artifact() / "history" / "summary.json", {"runs": summaries})
    return {"runs": summaries}


def _published_metrics(experiment: str, seed: int, grid: str) -> dict[str, float]:
    payload = _read_json(_published_path(experiment, seed))
    block = payload["grids"][grid]
    if experiment == "E4.17":
        target = float(block["target_layer_1"])
    else:
        target = float(block["regions"]["layer_1"]["target"]["rmse"])
    return {
        "strong_form_rmse": float(block["strong_form_rmse"]),
        "layer_1_rmse": float(block["layer_1_rmse"]),
        "layer_2_rmse": float(block["layer_2_rmse"]),
        "target_layer_1": target,
        "relative_l2": float(payload["field_headline"]["relative_l2"]),
    }


def _scan_brief(summary: dict) -> dict[str, float]:
    target = None
    for cell in summary["cells"]:
        if cell["time"] == "[0.001, 0.005)" and cell["distance"] == "|x-ξ| < 0.005":
            target = float(cell["layers"]["layer_1"]["rmse"])
            break
    if target is None:
        raise RuntimeError("целевая ячейка не найдена в scan_models")
    return {
        "strong_form_rmse": float(summary["strong_form_rmse"]),
        "layer_1_rmse": float(summary["layer_1"]["rmse"]),
        "layer_2_rmse": float(summary["layer_2"]["rmse"]),
        "target_layer_1": target,
    }


def _predict_field(model, x: np.ndarray, t: np.ndarray, device: torch.device) -> np.ndarray:
    predicted = np.empty((t.size, x.size), dtype=np.float64)
    step = 250
    for start in range(0, t.size, step):
        stop = min(start + step, t.size)
        predicted[start:stop] = predict_field(model, x, t[start:stop], device)
    return predicted


def _gradient_probe(model_1, model_2, batch, points, sample, problem, weights, lambda_local, lambda_temperature) -> tuple[list[dict], dict, float, float]:
    before_1, before_2 = _snapshot(model_1, model_2)
    point_before = {
        "x_1": points.x_1.detach().cpu().clone(),
        "t_1": points.t_1.detach().cpu().clone(),
        "x_2": points.x_2.detach().cpu().clone(),
        "t_2": points.t_2.detach().cpu().clone(),
    }
    model_1.zero_grad(set_to_none=True)
    model_2.zero_grad(set_to_none=True)
    components, local, _base, penalty, total = _losses(
        model_1,
        model_2,
        batch,
        points,
        sample,
        problem,
        weights,
        lambda_local,
        lambda_temperature,
        0.0,
        False,
    )
    terms = {
        "local_weighted": float(lambda_local) * local,
        "physics_1_weighted": float(weights["physics_1"]) * components.physics_1,
        "physics_2_weighted": float(weights["physics_2"]) * components.physics_2,
        "boundary_weighted": float(weights["boundary"]) * components.boundary,
        "interface_temperature_weighted": float(weights["interface_temperature"]) * components.interface_temperature,
        "interface_flux_weighted": float(weights["interface_flux"]) * components.interface_flux,
        "temperature_penalty_weighted": float(lambda_temperature) * penalty.temperature,
        "total": total,
    }
    live = {
        "local": float(local.detach()),
        "total": float(total.detach()),
        "local_weighted": float(terms["local_weighted"].detach()),
        "temperature_weighted": float(terms["temperature_penalty_weighted"].detach()),
        "physics_1": float(components.physics_1.detach()),
        "physics_2": float(components.physics_2.detach()),
        "temperature": float(penalty.temperature.detach()),
    }
    gradients = {}
    for name, term in terms.items():
        model_1.zero_grad(set_to_none=True)
        model_2.zero_grad(set_to_none=True)
        _clear_input_grad(points.x_1, points.t_1, points.x_2, points.t_2, sample.x, sample.t)
        term.backward(retain_graph=True)
        gradients[name] = _flat_grad(model_1, model_2)
    model_1.zero_grad(set_to_none=True)
    model_2.zero_grad(set_to_none=True)
    _clear_input_grad(points.x_1, points.t_1, points.x_2, points.t_2, sample.x, sample.t)
    parameter_gap = max(_state_gap(before_1, model_1), _state_gap(before_2, model_2))
    point_gap = 0.0
    for name, before in point_before.items():
        current = getattr(points, name).detach().cpu()
        point_gap = max(point_gap, float((before - current).abs().max()))
    local_gradient = gradients["local_weighted"]
    rows = []
    for name, gradient in gradients.items():
        cosine, local_norm, term_norm = _cosine(local_gradient, gradient)
        rows.append(
            {
                "term": name,
                "cosine_with_local_weighted": cosine,
                "grad_norm_local_weighted": local_norm,
                "grad_norm_term": term_norm,
                "parameter_gap": parameter_gap,
                "point_value_gap": point_gap,
            }
        )
    return rows, live, parameter_gap, point_gap


def evaluate(force: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA нужна для пересчёта невязки тем же устройством, что и исходные эксперименты")
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    weights = _weights()
    lambda_temperature = float(_read_json(_exp_dir("E4.15") / "config" / "experiment_config.json")["lambda_temperature"])
    reference = _load_reference(problem)
    axes = _axes(problem)
    x800, t800 = axes[PRIMARY]
    materials = _materials(problem)
    points = _load_points(_exp_dir("E4.15") / "data" / "local_points_extended.pt", device, EXTENDED_BAND)
    sample = load_interface_sample(_e413_dir() / "points" / "interface.pt", device, problem)
    array_dir = _artifact() / "evaluation" / "arrays"
    array_dir.mkdir(parents=True, exist_ok=True)
    for experiment in EXPERIMENTS:
        lambda_local = _lambda_of(experiment)
        for seed in SEEDS:
            destination = _model_dir() / f"{experiment}_seed_{seed}.json"
            array_path = array_dir / f"residual_{experiment}_seed_{seed}.npz"
            if destination.is_file() and array_path.is_file() and not force:
                print(f"оценка {experiment} seed {seed} уже есть", flush=True)
                continue
            checkpoint = _checkpoint(experiment, seed)
            file_before = _sha256(checkpoint)
            print(f"оценка {experiment} seed {seed}", flush=True)
            model_1, model_2 = _fresh_pair(problem, device, torch.load(checkpoint, map_location="cpu", weights_only=False))
            model_1.eval()
            model_2.eval()
            fingerprint = _pair_fingerprint(model_1, model_2)
            train = _read_json(_train_path(experiment, seed))
            if fingerprint != train["final_fingerprint"]:
                raise RuntimeError(f"{experiment} seed {seed}: загружен не best checkpoint")
            before_1, before_2 = _snapshot(model_1, model_2)
            residual_1 = _residual_block(model_1, materials[0], x800[x800 < problem.interface], t800, device, 65536)
            residual_2 = _residual_block(model_2, materials[1], x800[x800 > problem.interface], t800, device, 65536)
            x1 = x800[x800 < problem.interface]
            x2 = x800[x800 > problem.interface]
            layer_1 = _stats(residual_1)
            layer_2 = _stats(residual_2)
            strong = mean_layer_rmse(layer_1["rmse"], layer_2["rmse"])
            temporal_1, spatial_1, crossed_1 = _breakdown(residual_1, x1, t800, problem.interface, "layer_1")
            temporal_2, spatial_2, crossed_2 = _breakdown(residual_2, x2, t800, problem.interface, "layer_2")
            target = _target_record(residual_1, x1, t800, problem.interface)
            published = _published_metrics(experiment, seed, PRIMARY)
            primary_gap = {
                "strong_form_rmse": abs(strong - published["strong_form_rmse"]),
                "layer_1_rmse": abs(layer_1["rmse"] - published["layer_1_rmse"]),
                "layer_2_rmse": abs(layer_2["rmse"] - published["layer_2_rmse"]),
                "target_layer_1": abs(target["rmse"] - published["target_layer_1"]),
            }
            grids = {
                PRIMARY: {
                    "strong_form_rmse": strong,
                    "layer_1_rmse": layer_1["rmse"],
                    "layer_2_rmse": layer_2["rmse"],
                    "target_layer_1": target["rmse"],
                    "published": published,
                    "absolute_gap": primary_gap,
                    "source": "повторный strong-form на сохранённой сетке 800x4001",
                }
            }
            for grid in GRID_NAMES:
                if grid == PRIMARY:
                    continue
                x_axis, t_axis = axes[grid]
                print(f"  scan {grid}", flush=True)
                brief = _scan_brief(scan_models(model_1, model_2, problem, x_axis, t_axis, device, batch_size=65536))
                published_grid = _published_metrics(experiment, seed, grid)
                grids[grid] = {
                    **brief,
                    "published": published_grid,
                    "absolute_gap": {key: abs(brief[key] - published_grid[key]) for key in brief},
                    "source": "scan_models, тот же код, что в E4.15/E4.17",
                }
                print(
                    f"  {grid}: strong-form {brief['strong_form_rmse']:.6e}, зазор {grids[grid]['absolute_gap']['strong_form_rmse']:.3e}",
                    flush=True,
                )
            headline = _score_pair(model_1, model_2, problem, reference, device)
            predicted = np.empty_like(reference.temperature)
            predicted[:, x800 < problem.interface] = _predict_field(model_1, x1, reference.t, device)
            predicted[:, x800 > problem.interface] = _predict_field(model_2, x2, reference.t, device)
            windows = _field_windows(predicted, reference.temperature, reference.x, reference.t, problem.interface)
            coupling = interface_coupling(model_1, model_2, problem, uniform_times(8001, problem.t_min, problem.t_final), device)
            energy = layer_balance_rows(model_1, model_2, problem, device, order=8)
            inference_gap = max(_state_gap(before_1, model_1), _state_gap(before_2, model_2))
            np.savez_compressed(array_path, x1=x1, x2=x2, t=t800, residual_1=residual_1.astype(np.float32), residual_2=residual_2.astype(np.float32))
            gradient_rows = []
            live_loss = None
            grad_gap = math.nan
            point_gap = math.nan
            try:
                batch = _load_batch(_collocation_path(seed), device)
                gradient_rows, live_loss, grad_gap, point_gap = _gradient_probe(
                    model_1, model_2, batch, points, sample, problem, weights, lambda_local, lambda_temperature
                )
                del batch
            except Exception as exc:
                print(f"  градиентный снимок не сохранён: {exc}", flush=True)
                gradient_rows = []
                live_loss = {"error": str(exc)}
            file_after = _sha256(checkpoint)
            interface_series = coupling["series"]
            np.savez_compressed(
                array_dir / f"interface_{experiment}_seed_{seed}.npz",
                t=interface_series["t"],
                delta_t=interface_series["temperature_1"] - interface_series["temperature_2"],
                delta_q=interface_series["flux_1"] - interface_series["flux_2"],
            )
            payload = {
                "experiment": experiment,
                "seed": seed,
                "fingerprint": fingerprint,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256_before": file_before,
                "checkpoint_sha256_after": file_after,
                "checkpoint_unchanged": file_before == file_after,
                "inference_parameter_gap": inference_gap,
                "gradient_parameter_gap": grad_gap,
                "point_value_gap": point_gap,
                "gradient_valid": bool(gradient_rows) and grad_gap == 0.0 and point_gap == 0.0 and file_before == file_after,
                "grids": grids,
                "headline": {key: float(value) for key, value in headline.items()},
                "headline_relative_l2_gap": abs(float(headline["relative_l2"]) - published["relative_l2"]),
                "field_windows": windows,
                "interface": coupling["summary"],
                "energy": energy,
                "temporal": temporal_1 + temporal_2,
                "spatial": spatial_1 + spatial_2,
                "spatial_temporal": crossed_1 + crossed_2,
                "target": target,
                "live_loss": live_loss,
                "gradients": gradient_rows,
                "lambda_local": lambda_local,
            }
            _write_json(destination, payload)
            print(
                f"  готово: target {target['rmse']:.6g}, strong-form {strong:.6e}, "
                f"сдвиг параметров после inference {inference_gap:.3e}, после градиентов {grad_gap:.3e}",
                flush=True,
            )
            del model_1, model_2, residual_1, residual_2, predicted
            torch.cuda.empty_cache()


def _load_models() -> dict[tuple[str, int], dict]:
    runs = {}
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            runs[(experiment, seed)] = _read_json(_model_dir() / f"{experiment}_seed_{seed}.json")
    return runs


def _pick(rows: list[dict], **filters) -> dict:
    for row in rows:
        if all(row.get(key) == value for key, value in filters.items()):
            return row
    raise KeyError(filters)


def _pair(old: float, new: float) -> dict[str, float]:
    return {"e415": old, "e417": new, "difference": new - old, "ratio": new / old if old != 0.0 else math.nan}


def tables() -> dict:
    runs = _load_models()
    history_summary = _read_json(_artifact() / "history" / "summary.json")
    temporal_rows = []
    spatial_rows = []
    crossed_rows = []
    target_rows = []
    field_rows = []
    interface_rows = []
    energy_rows = []
    paired_rows = []
    gradient_rows = []
    reproduction_rows = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            run = runs[(experiment, seed)]
            for row in run["temporal"]:
                temporal_rows.append({"experiment": experiment, "seed": seed, **row})
            for row in run["spatial"]:
                spatial_rows.append({"experiment": experiment, "seed": seed, **row})
            for row in run["spatial_temporal"]:
                crossed_rows.append({"experiment": experiment, "seed": seed, **row})
            target_rows.append({"experiment": experiment, "seed": seed, **run["target"]})
            for row in run["field_windows"]:
                field_rows.append({"experiment": experiment, "seed": seed, **row})
            interface = run["interface"]
            interface_rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "temperature_jump_max": interface["temperature_jump_max"],
                    "temperature_jump_rmse": interface["temperature_jump_rmse"],
                    "temperature_jump_mean_abs": interface["temperature_jump_mean_abs"],
                    "flux_mismatch_max": interface["flux_mismatch_max"],
                    "flux_mismatch_rmse": interface["flux_mismatch_rmse"],
                    "flux_mismatch_mean_abs": interface["flux_mismatch_mean_abs"],
                }
            )
            for row in run["energy"]:
                energy_rows.append(
                    {
                        "experiment": experiment,
                        "seed": seed,
                        "t_a": row["t_a"],
                        "t_b": row["t_b"],
                        "global_raw": row["global_raw"],
                        "global_raw_abs": abs(float(row["global_raw"])),
                        "layer_1_raw": row["layer_1_raw"],
                        "layer_1_raw_abs": abs(float(row["layer_1_raw"])),
                        "layer_2_raw": row["layer_2_raw"],
                        "layer_2_raw_abs": abs(float(row["layer_2_raw"])),
                        "interface_flux_integral": row["interface_flux_integral"],
                        "identity_gap": row["identity_gap"],
                    }
                )
            for grid, block in run["grids"].items():
                for key, gap in block["absolute_gap"].items():
                    reproduction_rows.append(
                        {
                            "experiment": experiment,
                            "seed": seed,
                            "grid": grid,
                            "metric": key,
                            "recomputed": block[key],
                            "published": block["published"][key],
                            "absolute_gap": gap,
                            "within_tolerance": gap <= (FIELD_TOL if key == "relative_l2" else TARGET_TOL if key == "target_layer_1" else STRONG_TOL),
                        }
                    )
            reproduction_rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "grid": "headline",
                    "metric": "relative_l2",
                    "recomputed": run["headline"]["relative_l2"],
                    "published": run["grids"][PRIMARY]["published"]["relative_l2"],
                    "absolute_gap": run["headline_relative_l2_gap"],
                    "within_tolerance": run["headline_relative_l2_gap"] <= FIELD_TOL,
                }
            )
            for row in run["gradients"]:
                gradient_rows.append(
                    {
                        "experiment": experiment,
                        "seed": seed,
                        "valid": run["gradient_valid"],
                        "checkpoint_unchanged": run["checkpoint_unchanged"],
                        "inference_parameter_gap": run["inference_parameter_gap"],
                        **row,
                    }
                )
    for seed in SEEDS:
        old = runs[("E4.15", seed)]
        new = runs[("E4.17", seed)]
        for row in old["temporal"]:
            if row["layer"] != "layer_1":
                continue
            match = _pick(new["temporal"], layer="layer_1", window=row["window"])
            paired = _pair(row["rmse"], match["rmse"])
            paired_rows.append({"seed": seed, "group": "temporal_layer_1", "name": row["window"], "metric": "rmse", **paired, "e415_count": row["count"], "e417_count": match["count"]})
            for metric in ("mae", "median_abs", "p90", "p95", "p99", "max_abs", "sse", "mean_signed", "winsor_rmse_drop_top_1pct", "sse_share_top_1pct"):
                item = _pair(row[metric], match[metric])
                paired_rows.append({"seed": seed, "group": "temporal_layer_1", "name": row["window"], "metric": metric, **item})
        for row in old["spatial_temporal"]:
            if row["layer"] != "layer_1":
                continue
            match = _pick(new["spatial_temporal"], layer="layer_1", window=row["window"], band=row["band"])
            paired = _pair(row["rmse"], match["rmse"])
            paired_rows.append(
                {
                    "seed": seed,
                    "group": "spatial_temporal_layer_1",
                    "name": f"{row['band']}_{row['window']}",
                    "metric": "rmse",
                    **paired,
                    "e415_sse": row["sse"],
                    "e417_sse": match["sse"],
                    "sse_difference": match["sse"] - row["sse"],
                }
            )
        target_pair = _pair(old["target"]["rmse"], new["target"]["rmse"])
        for metric in ("rmse", "mae", "median_abs", "p90", "p95", "p99", "max_abs", "sse_share_top_1pct", "sse_share_top_5pct", "sse_share_top_10pct", "winsor_rmse_drop_top_1pct", "mean_signed"):
            paired_rows.append({"seed": seed, "group": "target_cell", "name": "X1_W3", "metric": metric, **_pair(old["target"][metric], new["target"][metric])})
        paired_rows.append({"seed": seed, "group": "target_cell", "name": "X1_W3", "metric": "rmse_summary", **target_pair})
        for metric in ("layer_1_rmse", "layer_2_rmse", "strong_form_rmse"):
            paired_rows.append({"seed": seed, "group": "grid", "name": PRIMARY, "metric": metric, **_pair(old["grids"][PRIMARY][metric], new["grids"][PRIMARY][metric])})
        paired_rows.append({"seed": seed, "group": "field", "name": "headline", "metric": "relative_l2", **_pair(old["headline"]["relative_l2"], new["headline"]["relative_l2"])})
        for region in ("domain", "layer_1", "layer_2"):
            old_row = _pick(old["field_windows"], region=region)
            new_row = _pick(new["field_windows"], region=region)
            for metric in ("relative_l2", "rmse", "mae", "max_abs"):
                paired_rows.append({"seed": seed, "group": "field_full_fd", "name": region, "metric": metric, **_pair(old_row[metric], new_row[metric])})
        old_interface = old["interface"]
        new_interface = new["interface"]
        for metric in ("temperature_jump_max", "temperature_jump_rmse", "temperature_jump_mean_abs", "flux_mismatch_max", "flux_mismatch_rmse", "flux_mismatch_mean_abs"):
            paired_rows.append({"seed": seed, "group": "interface", "name": "uniform_8001", "metric": metric, **_pair(old_interface[metric], new_interface[metric])})
        old_energy = _full_energy(old["energy"])
        new_energy = _full_energy(new["energy"])
        for metric in ("global_raw", "layer_1_raw", "layer_2_raw", "identity_gap"):
            paired_rows.append({"seed": seed, "group": "energy_[0,0.1]", "name": "signed", "metric": metric, **_pair(old_energy[metric], new_energy[metric])})
            paired_rows.append(
                {
                    "seed": seed,
                    "group": "energy_[0,0.1]",
                    "name": "absolute",
                    "metric": metric,
                    **_pair(abs(old_energy[metric]), abs(new_energy[metric])),
                }
            )
    point_rows = []
    for seed in SEEDS:
        point_rows.append(_pointwise(seed))
    _csv(_artifact() / "evaluation" / "temporal_breakdown.csv", temporal_rows)
    _csv(_artifact() / "evaluation" / "spatial_breakdown.csv", spatial_rows)
    _csv(_artifact() / "evaluation" / "spatial_temporal_breakdown.csv", crossed_rows)
    _csv(_artifact() / "evaluation" / "target_distribution.csv", target_rows)
    _csv(_artifact() / "evaluation" / "field_metrics.csv", field_rows)
    _csv(_artifact() / "evaluation" / "interface_metrics.csv", interface_rows)
    _csv(_artifact() / "evaluation" / "energy_metrics.csv", energy_rows)
    _csv(_artifact() / "statistics" / "paired_differences.csv", paired_rows)
    _csv(_artifact() / "statistics" / "reproduction.csv", reproduction_rows)
    _csv(_artifact() / "statistics" / "gradient_snapshot.csv", gradient_rows)
    _csv(_artifact() / "evaluation" / "target_pointwise.csv", point_rows)
    numbers = _numbers(runs, history_summary, paired_rows, reproduction_rows, gradient_rows, point_rows)
    _write_json(_artifact() / "statistics" / "numbers.json", numbers)
    failed = [row for row in reproduction_rows if not row["within_tolerance"]]
    print(f"таблицы записаны, воспроизведение вне допуска: {len(failed)}", flush=True)
    return numbers


def _full_energy(rows: list[dict]) -> dict:
    for row in rows:
        if abs(float(row["t_a"])) < 1e-15 and abs(float(row["t_b"]) - 0.1) < 1e-15:
            return row
    raise KeyError("нет энергетического окна [0, 0.1]")


def _pointwise(seed: int) -> dict:
    old = np.load(_artifact() / "evaluation" / "arrays" / f"residual_E4.15_seed_{seed}.npz")
    new = np.load(_artifact() / "evaluation" / "arrays" / f"residual_E4.17_seed_{seed}.npz")
    if not (np.allclose(old["x1"], new["x1"]) and np.allclose(old["t"], new["t"])):
        raise RuntimeError(f"seed {seed}: сетки residual не совпали")
    interface = 0.5
    block_old, _x, _t = _target_block(old["residual_1"].astype(np.float64), old["x1"], old["t"], interface)
    block_new, _, _ = _target_block(new["residual_1"].astype(np.float64), new["x1"], new["t"], interface)
    abs_old = np.abs(block_old)
    abs_new = np.abs(block_new)
    old_stats = _stats(block_old)
    new_stats = _stats(block_new)
    signed_corr = float(np.corrcoef(block_old.ravel(), block_new.ravel())[0, 1])
    return {
        "experiment": "paired",
        "seed": seed,
        "count": float(block_old.size),
        "fraction_abs_increased": float(np.mean(abs_new > abs_old)),
        "fraction_abs_decreased": float(np.mean(abs_new < abs_old)),
        "fraction_abs_equal": float(np.mean(np.isclose(abs_new, abs_old))),
        "pearson_signed": signed_corr,
        "rmse_ratio": new_stats["rmse"] / old_stats["rmse"],
        "median_ratio": new_stats["median_abs"] / old_stats["median_abs"],
        "p99_ratio": new_stats["p99"] / old_stats["p99"],
        "max_ratio": new_stats["max_abs"] / old_stats["max_abs"],
        "winsor_rmse_ratio": new_stats["winsor_rmse_drop_top_1pct"] / old_stats["winsor_rmse_drop_top_1pct"],
        "sse_share_top_1pct_e415": old_stats["sse_share_top_1pct"],
        "sse_share_top_1pct_e417": new_stats["sse_share_top_1pct"],
        "sse_share_top_5pct_e415": old_stats["sse_share_top_5pct"],
        "sse_share_top_5pct_e417": new_stats["sse_share_top_5pct"],
        "sse_share_top_10pct_e415": old_stats["sse_share_top_10pct"],
        "sse_share_top_10pct_e417": new_stats["sse_share_top_10pct"],
    }


def _numbers(runs, history_summary, paired_rows, reproduction_rows, gradient_rows, point_rows) -> dict:
    by_seed = {}
    for seed in SEEDS:
        items = [row for row in paired_rows if int(row["seed"]) == seed and row["metric"] == "rmse"]
        by_seed[str(seed)] = {
            "temporal_layer_1": [row for row in items if row["group"] == "temporal_layer_1"],
            "cells": [row for row in paired_rows if int(row["seed"]) == seed and row["group"] == "spatial_temporal_layer_1" and row["metric"] == "rmse"],
            "target": [row for row in paired_rows if int(row["seed"]) == seed and row["group"] == "target_cell"],
            "pointwise": next(row for row in point_rows if int(row["seed"]) == seed),
            "live_loss": {experiment: runs[(experiment, seed)]["live_loss"] for experiment in EXPERIMENTS},
            "gradient_valid": {experiment: runs[(experiment, seed)]["gradient_valid"] for experiment in EXPERIMENTS},
            "inference_parameter_gap": {experiment: runs[(experiment, seed)]["inference_parameter_gap"] for experiment in EXPERIMENTS},
        }
    return {
        "reproduction_failures": [row for row in reproduction_rows if not row["within_tolerance"]],
        "history": history_summary["runs"],
        "seeds": by_seed,
        "gradients": gradient_rows,
    }


def _style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 140,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.unicode_minus": False,
        }
    )


def _mark_map(axis, x_min: float, x_max: float, t_min: float, t_max: float) -> None:
    if x_min <= 0.5 <= x_max:
        axis.axvline(0.5, color="cyan", linewidth=0.8, linestyle="--")
    for edge in (0.495, 0.505):
        if x_min <= edge <= x_max:
            axis.axvline(edge, color="white", linewidth=0.6, linestyle=":")
    for instant in (1e-3, 5e-3):
        if t_min <= instant <= t_max:
            axis.axhline(instant, color="cyan", linewidth=0.7, linestyle="--")


def _draw_field(axis, x: np.ndarray, t: np.ndarray, field: np.ndarray, vmin: float, vmax: float, cmap: str, title: str):
    image = axis.imshow(
        field,
        origin="lower",
        aspect="auto",
        extent=(float(x[0]), float(x[-1]), float(t[0]), float(t[-1])),
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    _mark_map(axis, float(x[0]), float(x[-1]), float(t[0]), float(t[-1]))
    return image


def plots() -> None:
    import matplotlib.pyplot as plt

    _style()
    plot_root = _artifact() / "plots"
    for seed in SEEDS:
        old = np.load(_artifact() / "evaluation" / "arrays" / f"residual_E4.15_seed_{seed}.npz")
        new = np.load(_artifact() / "evaluation" / "arrays" / f"residual_E4.17_seed_{seed}.npz")
        x = np.concatenate((old["x1"], old["x2"]))
        t = old["t"]
        r15 = np.concatenate((old["residual_1"], old["residual_2"]), axis=1).astype(np.float64)
        r17 = np.concatenate((new["residual_1"], new["residual_2"]), axis=1).astype(np.float64)
        _pair_maps(plot_root / "residual_maps" / f"seed_{seed}_abs.png", x, t, np.abs(r15), np.abs(r17), f"seed {seed}, |r|", "magma", False)
        shared = float(np.quantile(np.abs(np.concatenate((r15.ravel(), r17.ravel()))), 0.99))
        _pair_maps(plot_root / "residual_maps" / f"seed_{seed}_signed.png", x, t, r15, r17, f"seed {seed}, знаковая невязка", "coolwarm", True, shared)
        _window_maps(plot_root / "residual_maps", seed, old, new, "W2", 1)
        _window_maps(plot_root / "residual_maps", seed, old, new, "W3", 2)
    _temporal_profiles(plot_root / "temporal_profiles" / "rmse_vs_time_layer1.png")
    _spatial_profiles(plot_root / "spatial_profiles" / "rmse_vs_distance_W3_layer1.png")
    _heatmaps(plot_root / "spatial_profiles")
    _distributions(plot_root / "residual_distributions")
    _history_plots(plot_root / "training_history")
    _interface_plots(plot_root / "interface_metrics.png")
    _field_plots(plot_root / "field_error.png")
    plt.close("all")
    print(f"графики: {plot_root}", flush=True)


def _pair_maps(path: Path, x, t, left, right, title: str, cmap: str, diverging: bool, limit: float | None = None) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    if diverging:
        bound = float(limit if limit is not None else np.quantile(np.abs(np.concatenate((left.ravel(), right.ravel()))), 0.99))
        bound = max(bound, 1e-8)
        vmin, vmax = -bound, bound
    else:
        vmax = float(np.quantile(np.concatenate((left.ravel(), right.ravel())), 0.99))
        vmax = max(vmax, 1e-8)
        vmin = 0.0
    difference = right - left
    diff_bound = float(np.quantile(np.abs(difference), 0.99))
    diff_bound = max(diff_bound, 1e-8)
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    panels = (
        (axes[0], left, "E4.15", vmin, vmax, cmap),
        (axes[1], right, "E4.17", vmin, vmax, cmap),
        (axes[2], difference, "E4.17 − E4.15", -diff_bound, diff_bound, "coolwarm"),
    )
    for axis, field, name, low, high, panel_cmap in panels:
        image = _draw_field(axis, x, t, field, low, high, panel_cmap, f"{name}\nmax {np.max(np.abs(field)):.3g}")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(title + ". Общая шкала пары по 99-му перцентилю, не по каждому кадру отдельно.")
    figure.savefig(path)
    plt.close(figure)


def _window_maps(directory: Path, seed: int, old, new, window: str, time_bin: int) -> None:
    t = old["t"]
    mask = time_bin_index(t) == time_bin
    x = np.concatenate((old["x1"], old["x2"]))
    near = np.abs(x - 0.5) < 0.05
    r15 = np.concatenate((old["residual_1"], old["residual_2"]), axis=1).astype(np.float64)
    r17 = np.concatenate((new["residual_1"], new["residual_2"]), axis=1).astype(np.float64)
    _pair_maps(
        directory / f"seed_{seed}_{window}.png",
        x[near],
        t[mask],
        np.abs(r15[np.ix_(mask, near)]),
        np.abs(r17[np.ix_(mask, near)]),
        f"seed {seed}, {window}, |x−0.5|<0.05, |r|",
        "magma",
        False,
    )


def _temporal_profiles(path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True, constrained_layout=True)
    for axis, seed in zip(axes, SEEDS):
        for experiment, style in (("E4.15", "-"), ("E4.17", "--")):
            data = np.load(_artifact() / "evaluation" / "arrays" / f"residual_{experiment}_seed_{seed}.npz")
            residual = data["residual_1"].astype(np.float64)
            distance = np.abs(data["x1"] - 0.5)
            rmse_all = np.sqrt(np.mean(np.square(residual), axis=1))
            rmse_band = np.sqrt(np.mean(np.square(residual[:, distance < 0.005]), axis=1))
            axis.plot(data["t"], rmse_all, style, label=f"{experiment} слой 1")
            axis.plot(data["t"], rmse_band, style, alpha=0.75, label=f"{experiment} X1")
        axis.axvline(1e-3, color="0.4", linewidth=0.7, linestyle=":")
        axis.axvline(5e-3, color="0.4", linewidth=0.7, linestyle=":")
        axis.set_xscale("log")
        axis.set_title(f"seed {seed}")
        axis.set_xlabel("t")
    axes[0].set_ylabel("RMSE residual")
    axes[0].legend(fontsize=7)
    figure.suptitle("RMSE strong-form слоя 1 по времени. Пунктир — E4.17. Вертикали t=1e-3 и t=5e-3.")
    figure.savefig(path)
    plt.close(figure)


def _spatial_profiles(path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True, constrained_layout=True)
    for axis, seed in zip(axes, SEEDS):
        for experiment, style in (("E4.15", "-"), ("E4.17", "--")):
            data = np.load(_artifact() / "evaluation" / "arrays" / f"residual_{experiment}_seed_{seed}.npz")
            mask = time_bin_index(data["t"]) == 2
            residual = data["residual_1"].astype(np.float64)[mask]
            distance = np.abs(data["x1"] - 0.5)
            order = np.argsort(distance)
            rmse = np.sqrt(np.mean(np.square(residual), axis=0))
            axis.plot(distance[order], rmse[order], style, label=experiment)
        for edge in (0.005, 0.01, 0.02, 0.05):
            axis.axvline(edge, color="0.5", linewidth=0.6, linestyle=":")
        axis.set_title(f"seed {seed}")
        axis.set_xlabel("|x − 0.5|")
    axes[0].set_ylabel("RMSE в W3")
    axes[0].legend(fontsize=8)
    figure.suptitle("Слой 1, окно W3. Вертикали — границы X1…X4.")
    figure.savefig(path)
    plt.close(figure)


def _heatmaps(directory: Path) -> None:
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    runs = _load_models()
    labels_y = [item[0] for item in WINDOWS]
    labels_x = [item[0] for item in BANDS]
    for seed in SEEDS:
        figure, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), constrained_layout=True)
        matrices = []
        for experiment in EXPERIMENTS:
            matrix = np.full((len(WINDOWS), len(BANDS)), np.nan)
            for row in runs[(experiment, seed)]["spatial_temporal"]:
                if row["layer"] != "layer_1":
                    continue
                matrix[labels_y.index(row["window"]), labels_x.index(row["band"])] = row["rmse"]
            matrices.append(matrix)
        ratio = matrices[1] / matrices[0]
        panels = ((matrices[0], "E4.15 RMSE", "magma"), (matrices[1], "E4.17 RMSE", "magma"), (ratio, "E4.17 / E4.15", "coolwarm"))
        rmse_max = max(float(np.nanmax(matrices[0])), float(np.nanmax(matrices[1])))
        for axis, (matrix, title, cmap) in zip(axes, panels):
            if title.endswith("RMSE"):
                image = axis.imshow(matrix, vmin=0.0, vmax=rmse_max, cmap=cmap, aspect="auto")
            else:
                cap = max(float(np.nanmax(np.abs(np.log(matrix)))), 1e-6)
                image = axis.imshow(matrix, norm=_log_norm(cap), cmap=cmap, aspect="auto")
            axis.set_xticks(range(len(labels_x)), labels_x)
            axis.set_yticks(range(len(labels_y)), labels_y)
            axis.set_title(title)
            figure.colorbar(image, ax=axis, fraction=0.046)
        figure.suptitle(f"seed {seed}, слой 1. У двух RMSE одна шкала. Отношение: 1 в центре логарифмической шкалы.")
        figure.savefig(directory / f"rmse_heatmap_seed_{seed}.png")
        plt.close(figure)


def _log_norm(cap: float):
    import matplotlib.colors as colors

    return colors.LogNorm(vmin=10 ** (-cap), vmax=10**cap)


def _distributions(directory: Path) -> None:
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)
    box_data = []
    box_labels = []
    for axis, seed in zip(axes, SEEDS):
        samples = []
        for experiment in EXPERIMENTS:
            data = np.load(_artifact() / "evaluation" / "arrays" / f"residual_{experiment}_seed_{seed}.npz")
            block, _x, _t = _target_block(data["residual_1"].astype(np.float64), data["x1"], data["t"], 0.5)
            absolute = np.abs(block).ravel()
            samples.append(absolute)
            order = np.sort(absolute)
            axis.plot(order, np.arange(1, order.size + 1) / order.size, label=experiment)
            box_data.append(np.log10(absolute + TAIL_EPS))
            box_labels.append(f"{seed}\n{experiment}")
        axis.set_xscale("log")
        axis.set_title(f"seed {seed}")
        axis.set_xlabel("|r|")
        axis.legend(fontsize=8)
    axes[0].set_ylabel("ECDF")
    figure.suptitle("Целевая ячейка слоя 1, X1×W3. Общие оси внутри seed.")
    figure.savefig(directory / "ecdf_target.png")
    plt.close(figure)
    for seed in SEEDS:
        figure, axis = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
        samples = []
        for experiment in EXPERIMENTS:
            data = np.load(_artifact() / "evaluation" / "arrays" / f"residual_{experiment}_seed_{seed}.npz")
            block, _x, _t = _target_block(data["residual_1"].astype(np.float64), data["x1"], data["t"], 0.5)
            samples.append(np.log10(np.abs(block).ravel() + TAIL_EPS))
        low = min(float(np.quantile(sample, 0.001)) for sample in samples)
        high = max(float(np.quantile(sample, 0.999)) for sample in samples)
        bins = np.linspace(low, high, 50)
        axis.hist(samples[0], bins=bins, density=True, histtype="step", linewidth=1.4, label="E4.15")
        axis.hist(samples[1], bins=bins, density=True, histtype="step", linewidth=1.4, label="E4.17")
        axis.set_xlabel("log10(|r| + 1e-6)")
        axis.set_ylabel("плотность")
        axis.set_title(f"seed {seed}, целевая ячейка")
        axis.legend()
        figure.savefig(directory / f"hist_target_seed_{seed}.png")
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    try:
        axis.boxplot(box_data, tick_labels=box_labels, showfliers=False)
    except TypeError:
        axis.boxplot(box_data, labels=box_labels, showfliers=False)
    axis.set_ylabel("log10(|r| + 1e-6)")
    axis.set_title("Целевая ячейка. Выбросы скрыты, хвост виден на ECDF и в квантилях.")
    figure.savefig(directory / "boxplot_target.png")
    plt.close(figure)


def _history_plots(directory: Path) -> None:
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((_artifact() / "history" / "loss_components.csv").open(encoding="utf-8")))
    for seed in SEEDS:
        figure, axes = plt.subplots(3, 2, figsize=(11.5, 8.0), sharex=True, constrained_layout=True)
        series = (
            (axes[0, 0], "total", "total loss"),
            (axes[0, 1], "local", "local MSE"),
            (axes[1, 0], "physics_1", "PDE loss слоя 1"),
            (axes[1, 1], "physics_2", "PDE loss слоя 2"),
            (axes[2, 0], "temperature", "interface temperature loss"),
            (axes[2, 1], "parameter_grad_norm", "норма градиента до обрезки"),
        )
        for experiment, style in (("E4.15", "-"), ("E4.17", "--")):
            chosen = [row for row in rows if row["experiment"] == experiment and int(row["seed"]) == seed and row["step"] != "-1"]
            steps = np.array([int(row["step"]) for row in chosen])
            for axis, key, title in series:
                values = np.array([float(row[key]) for row in chosen])
                axis.plot(steps, values, style, label=experiment)
                axis.set_title(title)
            best = int(_read_json(_train_path(experiment, seed))["best_index"])
            for axis, _key, _title in series:
                axis.axvline(best, color="0.5", linewidth=0.6, linestyle=":")
        axes[0, 0].legend(fontsize=8)
        axes[2, 0].set_xlabel("шаг")
        axes[2, 1].set_xlabel("шаг")
        figure.suptitle(f"seed {seed}. Сплошная линия E4.15, пунктир E4.17. Вертикаль — свой best checkpoint.")
        figure.savefig(directory / f"components_seed_{seed}.png")
        plt.close(figure)
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
        for experiment, style in (("E4.15", "-"), ("E4.17", "--")):
            chosen = [row for row in rows if row["experiment"] == experiment and int(row["seed"]) == seed and row["step"] != "-1"]
            steps = np.array([int(row["step"]) for row in chosen])
            axes[0].plot(steps, [float(row["local_weighted"]) for row in chosen], style, label=f"{experiment} λL")
            axes[0].plot(steps, [float(row["temperature_weighted"]) for row in chosen], style, alpha=0.7, label=f"{experiment} λT L_T")
            axes[1].plot(steps, [float(row["R"]) for row in chosen], style, label=experiment)
        axes[0].set_yscale("log")
        axes[0].set_title("взвешенные члены")
        axes[0].legend(fontsize=7)
        axes[1].set_title("R = λL / (λT L_T)")
        axes[1].legend(fontsize=8)
        figure.suptitle(f"seed {seed}")
        figure.savefig(directory / f"weighted_seed_{seed}.png")
        plt.close(figure)


def _interface_plots(path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 3, figsize=(12.6, 6.2), sharex=True, constrained_layout=True)
    for column, seed in enumerate(SEEDS):
        for experiment, style in (("E4.15", "-"), ("E4.17", "--")):
            data = np.load(_artifact() / "evaluation" / "arrays" / f"interface_{experiment}_seed_{seed}.npz")
            axes[0, column].plot(data["t"], np.abs(data["delta_t"]), style, label=experiment)
            axes[1, column].plot(data["t"], np.abs(data["delta_q"]), style, label=experiment)
        axes[0, column].set_title(f"seed {seed}")
        axes[1, column].set_xlabel("t")
    axes[0, 0].set_ylabel("|ΔT|")
    axes[1, 0].set_ylabel("|Δq|")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Интерфейс на равномерной сетке 8001. Знак потока не менялся: Δq = q1 − q2.")
    figure.savefig(path)
    plt.close(figure)


def _field_plots(path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    runs = _load_models()
    regions = ["domain", "layer_1", "layer_2", "layer_1_time_W2", "layer_1_time_W3", "target_cell_layer_1"]
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), constrained_layout=True)
    index = np.arange(len(regions))
    for axis, seed in zip(axes, SEEDS):
        old = [_pick(runs[("E4.15", seed)]["field_windows"], region=region)["rmse"] for region in regions]
        new = [_pick(runs[("E4.17", seed)]["field_windows"], region=region)["rmse"] for region in regions]
        axis.bar(index - 0.18, old, width=0.36, label="E4.15")
        axis.bar(index + 0.18, new, width=0.36, label="E4.17")
        axis.set_xticks(index, regions, rotation=70, ha="right", fontsize=7)
        axis.set_title(f"seed {seed}")
    axes[0].set_ylabel("RMSE температуры против FD")
    axes[0].legend(fontsize=8)
    figure.suptitle("Полная FD-сетка 800×4001. Это не прореженный headline relative L2.")
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Диагностика E4.18 без обучения")
    parser.add_argument("--phase", default="all", choices=("all", "preflight", "history", "evaluate", "tables", "plots"))
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase in {"all", "preflight"}:
        preflight()
    if arguments.phase in {"all", "history"}:
        history()
    if arguments.phase in {"all", "evaluate"}:
        evaluate(arguments.force)
    if arguments.phase in {"all", "tables"}:
        tables()
    if arguments.phase in {"all", "plots"}:
        plots()


if __name__ == "__main__":
    main()
