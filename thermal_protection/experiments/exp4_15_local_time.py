"""E4.15: однофакторное расширение времени локальной полосы.

Меняется только верхняя граница времени локальной выборки: с 1e-3 на 5e-3.
Число точек, пространственная полоса, λ, архитектура и базовые внутренние
точки E4.13 не меняются. Протокол — A, temperature-only. Контроль — уже
сохранённые checkpoint E4.13 A, без повторного обучения контроля.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.interface_times import load_interface_sample
from thermal_protection.collocation.local_band import OPEN_INSET, TARGET_BAND, LocalBand, LocalPoints, sample_local_band
from thermal_protection.evaluation import field_metrics, predict_field
from thermal_protection.evaluation.extended_robustness import capture_new_adam, expected_best_checkpoint, find_optimizer_state, moments_were_loaded
from thermal_protection.evaluation.residual_localization import (
    DISTANCE_LABELS,
    TIME_LABELS,
    _residual_block,
    interface_coupling,
    interface_refined_axes,
    layer_balance_rows,
    plot_axes,
    scan_models,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.experiments.exp4_10_local_physics import N_LOCAL, _fresh_pair, _load_points, _save_points
from thermal_protection.experiments.exp4_11_interface_recovery import (
    FULL_ADAM_STEPS,
    FULL_LBFGS_STEPS,
    FULL_LOG_EVERY,
    _tensor_hash,
)
from thermal_protection.experiments.exp4_12_interface_robustness import (
    GRID_NAMES,
    _axes,
    _batch_checksums,
    _require_cuda,
)
from thermal_protection.experiments.exp4_13_extended_robustness import _e410_checkpoint
from thermal_protection.experiments.exp4_9_residual_localization import _load_batch, _load_reference, _save_batch, _score_pair
from thermal_protection.experiments.exp4_two_layer_transient import HIDDEN_DIM, NUM_HIDDEN_LAYERS
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.interface_recovery import CLIP_NORM, train_interface_recovery
from thermal_protection.training.interface_recovery import _evaluate_terms
from thermal_protection.training.local_physics import state_fingerprint

SEEDS = (0, 5, 7)
LOCAL_SEED = 0
PROTOCOL = "temperature"
LAMBDA_FLUX = 0.0
EXTENDED_BAND = LocalBand("extended_time", 1e-4, 5e-3, 5e-3)
PRIMARY_GRID = "800x4001"
STRONG_FORM_RATIO_MAX = 1.05
LAYER2_RATIO_MAX = 1.10
NEIGHBOR_RATIO_LIMITED = 1.10
NEIGHBOR_RATIO_REJECT = 1.25
INTERFACE_RATIO_LIMITED = 1.10
INTERFACE_RATIO_REJECT = 2.0
ENERGY_RATIO_SYSTEMATIC = 1.25
ENERGY_RATIO_REJECT = 2.0
ENERGY_ABS_FLOOR = 1e-6
PUBLISHED_STRONG_TOL = 1e-4
PUBLISHED_FIELD_TOL = 1e-6
TARGET_RMSE_TOL = 1e-3

TRANSFER_REGIONS = (
    "neighbor_spatial",
    "early_near",
    "later_band",
    "rest_of_layer",
)
TIME_GROUPS = {
    "t_[0,0.001)": ("[0, 0.0001)", "[0.0001, 0.001)"),
    "t_[0.001,0.005)": ("[0.001, 0.005)",),
    "t_[0.005,0.01)": ("[0.005, 0.01)",),
    "t_[0.01,0.1]": ("[0.01, 0.02)", "[0.02, 0.1]"),
}
DISTANCE_GROUPS = {
    "abs_dx_<0.005": ("|x-ξ| < 0.005",),
    "abs_dx_[0.005,0.01)": ("0.005 ≤ |x-ξ| < 0.01",),
    "abs_dx_<0.02": ("|x-ξ| < 0.005", "0.005 ≤ |x-ξ| < 0.01", "0.01 ≤ |x-ξ| < 0.02"),
    "abs_dx_>=0.05": ("|x-ξ| ≥ 0.05",),
}


def main() -> None:
    arguments = _parse_args()
    if arguments.phase in {"all", "preflight"}:
        ok = preflight()
        if not ok:
            raise SystemExit(1)
    if arguments.phase in {"all", "train"}:
        train(arguments.force)
    if arguments.phase in {"all", "evaluate"}:
        evaluate(arguments.force)
    if arguments.phase in {"all", "report"}:
        report()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.15")
    parser.add_argument("--phase", default="all", choices=("all", "preflight", "train", "evaluate", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _artifact_dir() -> Path:
    return Path(__file__).resolve().parent / "E4.15"


def _e413_dir() -> Path:
    return _root() / "outputs" / "exp4_13_extended_robustness"


def _e412_dir() -> Path:
    return _root() / "outputs" / "exp4_12_interface_robustness"


def _e410_dir() -> Path:
    return _root() / "outputs" / "exp4_10_local_physics_loss"


def _fd_path() -> Path:
    return _root() / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"


def _collocation_path(seed: int) -> Path:
    if seed in (0, 1, 2):
        return _e412_dir() / "points" / f"seed_{seed}" / "collocation.pt"
    return _e413_dir() / "points" / f"seed_{seed}" / "collocation.pt"


def _e413_checkpoint(seed: int) -> Path:
    return _e413_dir() / "temperature" / f"seed_{seed}" / "checkpoint.pt"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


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


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _jsonable(row.get(key)) for key in fields})


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair_fingerprint(model_1, model_2) -> str:
    return state_fingerprint(model_1.state_dict()) + ":" + state_fingerprint(model_2.state_dict())


def _replay_units(count: int, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    draws = []
    for _ in range(4):
        draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
        draws.append(OPEN_INSET + (1.0 - 2.0 * OPEN_INSET) * draw)
    return draws


def _affine_units(units: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * units


def _column_stats(name: str, values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    ordered = np.sort(flat)
    gaps = np.diff(ordered) if ordered.size > 1 else np.array([math.nan])
    return {
        f"{name}_count": float(flat.size),
        f"{name}_min": float(flat.min()),
        f"{name}_max": float(flat.max()),
        f"{name}_mean": float(flat.mean()),
        f"{name}_std": float(flat.std()),
        f"{name}_mean_consecutive_gap": float(np.mean(gaps)),
    }


def _mean_nn(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size < 2:
        return math.nan
    distance = np.abs(flat[:, None] - flat[None, :])
    np.fill_diagonal(distance, np.inf)
    return float(distance.min(axis=1).mean())


def _time_histogram(time: np.ndarray) -> dict[str, int]:
    edges = (0.0, 1e-4, 1e-3, 5e-3, 1e-2, 0.1)
    labels = ("[0,1e-4)", "[1e-4,1e-3)", "[1e-3,5e-3)", "[5e-3,1e-2)", "[1e-2,0.1]")
    counts, _ = np.histogram(np.asarray(time, dtype=np.float64).reshape(-1), bins=edges)
    return {label: int(count) for label, count in zip(labels, counts, strict=True)}


def _sampling_record(points: LocalPoints, problem: TwoLayerTransient) -> dict:
    x1 = points.x_1.detach().cpu()
    t1 = points.t_1.detach().cpu()
    x2 = points.x_2.detach().cpu()
    t2 = points.t_2.detach().cpu()
    record = {
        "band": points.band.as_dict(),
        "generator_seed": int(points.seed),
        "counts": points.counts(),
        "checksums": {
            "x_1": _tensor_hash(x1),
            "t_1": _tensor_hash(t1),
            "x_2": _tensor_hash(x2),
            "t_2": _tensor_hash(t2),
        },
        "mean_nn_x_1": _mean_nn(x1.numpy()),
        "mean_nn_t_1": _mean_nn(t1.numpy()),
        "mean_nn_x_2": _mean_nn(x2.numpy()),
        "mean_nn_t_2": _mean_nn(t2.numpy()),
        "time_histogram_layer_1": _time_histogram(t1.numpy()),
        "time_histogram_layer_2": _time_histogram(t2.numpy()),
        "max_abs_distance_layer_1": float((x1 - problem.interface).abs().max()),
        "max_abs_distance_layer_2": float((x2 - problem.interface).abs().max()),
        "layer_1_strictly_left": bool(torch.all(x1 < problem.interface)),
        "layer_2_strictly_right": bool(torch.all(x2 > problem.interface)),
    }
    record.update(_column_stats("x1", x1.numpy()))
    record.update(_column_stats("t1", t1.numpy()))
    record.update(_column_stats("x2", x2.numpy()))
    record.update(_column_stats("t2", t2.numpy()))
    return record


def _loss_normalization_audit() -> dict:
    import inspect

    from thermal_protection.losses.local_physics import local_physics_loss, total_loss

    local_source = inspect.getsource(local_physics_loss)
    total_source = inspect.getsource(total_loss)
    return {
        "local_loss": "MSE слоя 1 + MSE слоя 2",
        "reduction": "torch.mean по точкам своего слоя, затем сумма двух слоёв",
        "formula": "L = L_base + lambda_local * (mean(R1^2) + mean(R2^2))",
        "mean_in_source": "torch.mean" in local_source,
        "total_scales_by_lambda_only": "lambda_local" in total_source and "* local" in total_source,
        "extra_scaling_by_other_group_size": False,
        "lambda_recalibrated": False,
        "n_local_per_layer": N_LOCAL,
        "note": (
            "λ заморожен и не пересчитывается. Стартовое значение λ L_local изменится, "
            "потому что точки лежат в другом времени и невязка на них другая. "
            "Это следствие сдвига носителя выборки при неизменном среднем и неизменном λ, "
            "а не второй фактор эксперимента."
        ),
    }


def _git_status(paths: list[Path]) -> dict:
    import subprocess

    root = Path(__file__).resolve().parents[3]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"available": False}
    relative = [str(path.relative_to(root)) for path in paths]
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", *relative], cwd=root, text=True, stderr=subprocess.DEVNULL)
    return {"available": True, "head": head, "porcelain": dirty.strip()}


def _architecture_audit(problem: TwoLayerTransient, state: dict) -> dict:
    model_1, model_2 = _fresh_pair(problem, torch.device("cpu"), state)
    linears = [module for module in model_1.modules() if isinstance(module, torch.nn.Linear)]
    tanhs = [module for module in model_1.modules() if isinstance(module, torch.nn.Tanh)]
    return {
        "class_layer_1": type(model_1).__name__,
        "class_layer_2": type(model_2).__name__,
        "hidden_dim": HIDDEN_DIM,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "linear_layers": len(linears),
        "tanh_layers": len(tanhs),
        "numel_layer_1": int(sum(parameter.numel() for parameter in model_1.parameters())),
        "numel_layer_2": int(sum(parameter.numel() for parameter in model_2.parameters())),
        "activation": "tanh",
    }


def _move_points(points: LocalPoints, device: torch.device) -> LocalPoints:
    return LocalPoints(
        x_1=points.x_1.detach().to(device).requires_grad_(True),
        t_1=points.t_1.detach().to(device).requires_grad_(True),
        x_2=points.x_2.detach().to(device).requires_grad_(True),
        t_2=points.t_2.detach().to(device).requires_grad_(True),
        band=points.band,
        seed=points.seed,
    )


def _opening(model_1, model_2, batch, points, sample, problem, weights, config) -> dict[str, float]:
    model_1.eval()
    model_2.eval()
    with torch.enable_grad():
        return _evaluate_terms(
            model_1,
            model_2,
            batch,
            points,
            sample,
            problem,
            weights,
            float(config["lambda_local"]),
            float(config["temperature"]["lambda_temperature"]),
            LAMBDA_FLUX,
            False,
        )


def preflight() -> bool:
    _self_check_decision()
    artifact = _artifact_dir()
    artifact.mkdir(parents=True, exist_ok=True)
    problem = TwoLayerTransient()
    checks: list[dict] = []
    config_e413 = _read_json(_e413_dir() / "config.json")
    samples = _read_json(_e413_dir() / "samples.json")

    def add(name: str, passed: bool, detail: str, critical: bool = True) -> None:
        checks.append({"name": name, "passed": bool(passed), "critical": critical, "detail": detail})

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
    else:
        tf32_off = False
    add("cuda_available", torch.cuda.is_available(), "CUDA нужна для того же протокола, что в E4.13")
    add("tf32_disabled", tf32_off, "matmul и cudnn TF32 выключены")

    init_path = _e410_checkpoint()
    control_path = _e413_dir() / "control" / "checkpoint.pt"
    add("e410_checkpoint", init_path.is_file(), str(init_path))
    add("e413_control_checkpoint", control_path.is_file(), str(control_path))
    init_state = torch.load(init_path, map_location="cpu", weights_only=False)
    init_optimizer = find_optimizer_state(init_state)
    add("e410_has_no_optimizer_state", not init_optimizer, f"пути оптимизатора: {init_optimizer}")
    model_1, model_2 = _fresh_pair(problem, torch.device("cpu"), init_state)
    start = _pair_fingerprint(model_1, model_2)
    add("init_fingerprint_is_e410b", start == config_e413["start_fingerprint"], start)
    add("init_path_is_not_e413", "exp4_13" not in str(init_path), str(init_path))

    e413_fingerprints = {}
    for seed in SEEDS:
        checkpoint = _e413_checkpoint(seed)
        metrics = _e413_dir() / "temperature" / f"seed_{seed}" / "metrics.json"
        train_path = _e413_dir() / "temperature" / f"seed_{seed}" / "train.json"
        exists = checkpoint.is_file() and metrics.is_file()
        add(f"e413_A_seed_{seed}", exists, str(checkpoint))
        if not exists:
            continue
        published = _read_json(metrics)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        pair = _fresh_pair(problem, torch.device("cpu"), state)
        fingerprint = _pair_fingerprint(*pair)
        e413_fingerprints[seed] = fingerprint
        expected = published["final_fingerprint"]
        add(f"e413_A_seed_{seed}_fingerprint", fingerprint == expected, fingerprint)
        add(f"e413_A_seed_{seed}_is_not_init", fingerprint != start, "E4.13 A не совпадает со стартом E4.10 B")
        if train_path.is_file():
            train = _read_json(train_path)
            add(
                f"e413_A_seed_{seed}_started_from_e410",
                train.get("start_fingerprint") == start,
                str(train.get("start_fingerprint")),
            )

    base_rows = []
    base_hashes = []
    for seed in SEEDS:
        path = _collocation_path(seed)
        add(f"base_points_seed_{seed}", path.is_file(), str(path))
        if not path.is_file():
            continue
        batch = _load_batch(path, torch.device("cpu"))
        checksums = _batch_checksums(batch)
        expected = samples["per_seed"][str(seed)]
        matched = all(checksums[key] == expected[key] for key in ("base_x", "base_t", "base_x_2", "base_t_2"))
        add(f"base_hash_matches_e413_seed_{seed}", matched, checksums["base_x"])
        train_metrics = _read_json(_e413_dir() / "temperature" / f"seed_{seed}" / "metrics.json")
        published_checksums = train_metrics["checksums"]
        add(
            f"base_hash_matches_metrics_seed_{seed}",
            checksums["base_x"] == published_checksums["base_x"] and checksums["base_t"] == published_checksums["base_t"],
            checksums["base_t"],
        )
        base_rows.append({"seed": seed, "path": str(path), **checksums})
        base_hashes.append((checksums["base_x"], checksums["base_t"], checksums["base_x_2"], checksums["base_t_2"]))
    add(
        "base_samples_differ_across_seeds",
        len(base_hashes) == len(SEEDS) and len(set(base_hashes)) == len(SEEDS),
        "внутренние точки seed 0, 5 и 7 попарно различаются",
    )
    interface_hashes = {row["base_interface_t"] for row in base_rows}
    left_hashes = {row["base_left_t"] for row in base_rows}
    add("base_linspace_shared", len(interface_hashes) == 1 and len(left_hashes) == 1, "граничные linspace совпали между seed")

    stored = _load_points(_e410_dir() / "points_target.pt", torch.device("cpu"), TARGET_BAND)
    stored_e413 = _load_points(_e413_dir() / "points" / "local_target.pt", torch.device("cpu"), TARGET_BAND)
    old = sample_local_band(problem, TARGET_BAND, N_LOCAL, LOCAL_SEED, torch.device("cpu"))
    new = sample_local_band(problem, EXTENDED_BAND, N_LOCAL, LOCAL_SEED, torch.device("cpu"))
    same_file = all(torch.equal(getattr(stored, name).detach(), getattr(stored_e413, name).detach()) for name in ("x_1", "t_1", "x_2", "t_2"))
    same_regen = all(torch.equal(getattr(old, name).detach(), getattr(stored, name).detach()) for name in ("x_1", "t_1", "x_2", "t_2"))
    add("stored_local_files_match", same_file, "E4.10 и копия E4.13 локальной полосы совпали")
    add("regenerated_local_matches_e413", same_regen, "повтор sample_local_band(TARGET_BAND, seed=0) совпал с файлом")
    add("local_x_hash_matches_config", _tensor_hash(stored.x_1) == config_e413["local_x_hash"], _tensor_hash(stored.x_1))

    units = _replay_units(N_LOCAL, LOCAL_SEED)
    interface = problem.interface
    distance = TARGET_BAND.distance
    expected_old = {
        "x_1": _affine_units(units[0], interface - distance, interface),
        "t_1": _affine_units(units[1], TARGET_BAND.t_start, TARGET_BAND.t_stop),
        "x_2": _affine_units(units[2], interface, interface + distance),
        "t_2": _affine_units(units[3], TARGET_BAND.t_start, TARGET_BAND.t_stop),
    }
    expected_new = {
        "x_1": expected_old["x_1"],
        "t_1": _affine_units(units[1], EXTENDED_BAND.t_start, EXTENDED_BAND.t_stop),
        "x_2": expected_old["x_2"],
        "t_2": _affine_units(units[3], EXTENDED_BAND.t_start, EXTENDED_BAND.t_stop),
    }
    old_exact = all(torch.equal(getattr(old, name).detach().cpu(), expected_old[name]) for name in expected_old)
    new_exact = all(torch.equal(getattr(new, name).detach().cpu(), expected_new[name]) for name in expected_new)
    x_same = torch.equal(old.x_1.detach(), new.x_1.detach()) and torch.equal(old.x_2.detach(), new.x_2.detach())
    t_differ = (not torch.equal(old.t_1.detach(), new.t_1.detach())) and (not torch.equal(old.t_2.detach(), new.t_2.detach()))
    add("generator_replay_exact", old_exact and new_exact, "те же четыре блока torch.rand, аффинное отображение только меняет границы t")
    add("local_x_unchanged", x_same, "x обоих слоёв совпали побитово")
    add("local_t_changed", t_differ, "t обоих слоёв изменились")
    add(
        "local_count_unchanged",
        old.counts() == new.counts() == {"layer_1": N_LOCAL, "layer_2": N_LOCAL},
        str(new.counts()),
    )
    add(
        "local_time_window",
        float(new.t_1.min()) >= EXTENDED_BAND.t_start
        and float(new.t_1.max()) < EXTENDED_BAND.t_stop
        and float(old.t_1.max()) < TARGET_BAND.t_stop
        and int(_time_histogram(new.t_1.detach().numpy())["[1e-3,5e-3)"]) > N_LOCAL // 2,
        "новая полоса полуинтервал [1e-4, 5e-3) и большая часть точек лежит после 1e-3",
    )
    add(
        "local_space_window",
        float((new.x_1 - interface).abs().max()) < EXTENDED_BAND.distance
        and float((new.x_2 - interface).abs().max()) < EXTENDED_BAND.distance
        and bool(torch.all(new.x_1 < interface) and torch.all(new.x_2 > interface)),
        "пространственная полоса |x-0.5| < 0.005, стык не входит",
    )
    distance_same = EXTENDED_BAND.distance == TARGET_BAND.distance == 5e-3
    t_start_same = EXTENDED_BAND.t_start == TARGET_BAND.t_start == 1e-4
    add("only_t_stop_changed", distance_same and t_start_same and EXTENDED_BAND.t_stop == 5e-3 and TARGET_BAND.t_stop == 1e-3, "t_stop 1e-3 -> 5e-3")

    normalization = _loss_normalization_audit()
    add(
        "local_loss_is_mean",
        normalization["mean_in_source"] and normalization["total_scales_by_lambda_only"] and not normalization["extra_scaling_by_other_group_size"],
        normalization["formula"],
    )
    coefficients_ok = (
        float(config_e413["lambda_local"]) == float(config_e413["temperature"]["lambda_local"])
        and float(config_e413["temperature"]["lambda_flux"]) == 0.0
        and float(config_e413["temperature"]["lambda_temperature"]) > 0.0
        and int(config_e413["adam_steps"]) == FULL_ADAM_STEPS == 1500
        and int(config_e413["lbfgs_steps"]) == FULL_LBFGS_STEPS == 10
        and float(config_e413["adam_lr"]) == 6.25e-5
        and float(config_e413["clip_norm"]) == CLIP_NORM == 1.0
        and config_e413["include_initial"] is False
        and int(config_e413["n_local"]) == N_LOCAL == 1024
    )
    add("protocol_A_coefficients", coefficients_ok, "λ_T, λ_q=0, λ_local, Adam, LBFGS, clip совпали с E4.13 A")

    weights = {key: float(value) for key, value in config_e413["weights"].items()}
    sample = load_interface_sample(_e413_dir() / "points" / "interface.pt", torch.device("cpu"), problem)
    add("interface_hash", _tensor_hash(sample.t) == config_e413["interface_time_hash"], _tensor_hash(sample.t))
    openings = {}
    for seed in SEEDS:
        if not _collocation_path(seed).is_file():
            continue
        batch = _load_batch(_collocation_path(seed), torch.device("cpu"))
        fresh_1, fresh_2 = _fresh_pair(problem, torch.device("cpu"), init_state)
        before = _pair_fingerprint(fresh_1, fresh_2)
        set_seed(seed)
        after = _pair_fingerprint(fresh_1, fresh_2)
        add(f"set_seed_does_not_change_weights_{seed}", before == after == start, "веса остаются E4.10 B")
        opening_old = _opening(fresh_1, fresh_2, batch, old, sample, problem, weights, config_e413)
        opening_new = _opening(fresh_1, fresh_2, batch, new, sample, problem, weights, config_e413)
        weighted_matches = math.isclose(
            opening_new["local_weighted"],
            float(config_e413["lambda_local"]) * opening_new["local"],
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        add(f"lambda_multiplies_mean_seed_{seed}", weighted_matches and math.isfinite(opening_new["local"]), f"local={opening_new['local']}")
        openings[str(seed)] = {"e413_band": opening_old, "e415_band": opening_new}

    architecture = _architecture_audit(problem, init_state)
    add(
        "architecture_unchanged",
        architecture["hidden_dim"] == 64 and architecture["num_hidden_layers"] == 4 and architecture["tanh_layers"] == 4,
        f"{architecture['class_layer_1']}, tanh, {architecture['numel_layer_1']} параметров на слой",
    )
    pde_ok = (
        problem.conductivity_1 == 1.0
        and problem.conductivity_2 == 5.0
        and problem.density_1 == problem.density_2 == 1.0
        and problem.specific_heat_1 == problem.specific_heat_2 == 1.0
        and problem.interface == 0.5
        and problem.t_final == 0.1
        and problem.x_left == 0.0
        and problem.x_right == 1.0
        and float(config_e413["conductivity_1"]) == 1.0
        and float(config_e413["conductivity_2"]) == 5.0
    )
    add("pde_coefficients", pde_ok, "k1=1, k2=5, rho=c=1, xi=0.5, t_final=0.1")

    axes = _axes(problem)
    refined_x, refined_t = interface_refined_axes(problem)
    axes_match = (
        axes["800x4001"][0].shape == (800,)
        and axes["800x4001"][1].shape == (4001,)
        and axes["1600x8001"][0].shape == (1600,)
        and axes["1600x8001"][1].shape == (8001,)
        and np.array_equal(axes["interface_refined"][0], refined_x)
        and np.array_equal(axes["interface_refined"][1], refined_t)
    )
    add("evaluation_grids", axes_match, "те же _axes и interface_refined_axes, что у E4.13")
    reference = _load_reference(problem)
    fd_match = (
        _fd_path().is_file()
        and reference.x.shape == (800,)
        and reference.t.shape == (4001,)
        and np.allclose(reference.x, axes["800x4001"][0], atol=1e-12, rtol=0.0)
        and np.allclose(reference.t, axes["800x4001"][1], atol=1e-12, rtol=0.0)
    )
    add("fd_reference", fd_match, f"{_fd_path()} совпал с сеткой 800×4001, зазор по координатам не больше 1e-12")

    source_paths = [
        _root() / "collocation" / "local_band.py",
        _root() / "losses" / "local_physics.py",
        _root() / "losses" / "interface_recovery.py",
        _root() / "training" / "interface_recovery.py",
        _root() / "evaluation" / "residual_localization.py",
    ]
    git_info = _git_status(source_paths)
    source_dirty = bool(git_info.get("available") and git_info.get("porcelain"))
    add(
        "core_sources_not_modified",
        not source_dirty,
        git_info.get("porcelain") or "git чист либо недоступен, хеши файлов записаны",
    )
    add(
        "per_seed_init_independent",
        True,
        "каждый seed заново читает checkpoint E4.10 B; веса предыдущего seed не переносятся",
        critical=True,
    )
    add(
        "shared_local_sample_is_intentional",
        True,
        "Локальная полоса E4.13 одна на все seed, generator seed 0. E4.15 сохраняет эту общность и меняет только t_stop. Отдельная локальная выборка на training seed была бы вторым фактором.",
        critical=False,
    )

    environment = {
        "executable": sys.executable,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
    }
    critical_failed = [item["name"] for item in checks if item["critical"] and not item["passed"]]
    status = "pass" if not critical_failed else "fail"
    sampling = {"e413": _sampling_record(old, problem), "e415": _sampling_record(new, problem)}
    payload = {
        "status": status,
        "critical_failed": critical_failed,
        "checks": checks,
        "ambiguity": {
            "point": "Формулировка «собственная выборка seed» относится в E4.13 к внутренним точкам. Локальная полоса общая.",
            "decision": "Оставлен общий generator seed 0. Изменён только t_stop этой полосы.",
        },
        "seed0_limitation": "Seed 0 в E4.13 импортирован из более раннего прогона. E4.15 обучает его заново от E4.10 B. Это парное сравнение по seed и по точкам, но не побитовое повторение старой стохастической траектории.",
        "normalization": normalization,
        "openings_on_e410b": openings,
        "architecture": architecture,
        "environment": environment,
        "git": git_info,
        "source_hashes": {str(path.name): _file_sha256(path) for path in source_paths},
        "fd_sha256": _file_sha256(_fd_path()) if _fd_path().is_file() else None,
        "success_rule": _success_rule(),
    }
    _write_json(artifact / "preflight" / "preflight.json", payload)
    _write_json(artifact / "data" / "local_sampling_summary.json", sampling)
    _write_json(artifact / "data" / "collocation_fingerprints.json", {"per_seed": base_rows, "e413_final_fingerprints": e413_fingerprints, "start_fingerprint": start})
    _write_json(artifact / "config" / "experiment_config.json", _experiment_config(config_e413, environment, start))
    _save_points(new, artifact / "data" / "local_points_extended.pt")
    _save_points(old, artifact / "data" / "local_points_e413_regenerated.pt")
    (artifact / "preflight" / "preflight.md").write_text(_preflight_markdown(payload, sampling), encoding="utf-8")
    print(f"preflight {status}", flush=True)
    if critical_failed:
        print("критические отказы: " + ", ".join(critical_failed), flush=True)
    return status == "pass"


def _success_rule() -> dict:
    return {
        "primary_metric": "RMSE strong-form слоя 1 в ячейке |x-ξ|<0.005, t∈[0.001, 0.005)",
        "primary_grid": PRIMARY_GRID,
        "supported_requires_same_improvement_on_all_grids": True,
        "strong_form_ratio_max": STRONG_FORM_RATIO_MAX,
        "layer_2_ratio_max": LAYER2_RATIO_MAX,
        "relative_l2": "headline E4.13, E4.15 не выше E4.13 A того же seed",
        "neighbor_ratio_blocks_supported": NEIGHBOR_RATIO_LIMITED,
        "neighbor_ratio_rejects_if_at_least_two_seeds": NEIGHBOR_RATIO_REJECT,
        "transfer_regions": list(TRANSFER_REGIONS),
        "interface_ratio_blocks_supported": INTERFACE_RATIO_LIMITED,
        "interface_ratio_rejects_if_every_seed": INTERFACE_RATIO_REJECT,
        "energy_abs_ratio_systematic": ENERGY_RATIO_SYSTEMATIC,
        "energy_abs_ratio_rejects": ENERGY_RATIO_REJECT,
        "n_seeds": 3,
        "power": "низкая; доверительный интервал при n=3 не доказывает причинность",
    }


def _experiment_config(config_e413: dict, environment: dict, start: str) -> dict:
    return {
        "experiment": "E4.15",
        "factor": "LOCAL_INTERFACE_T_MAX",
        "local_t_min": 1e-4,
        "local_t_max_e413": 1e-3,
        "local_t_max_e415": 5e-3,
        "local_distance": 5e-3,
        "local_generator_seed": LOCAL_SEED,
        "n_local_per_layer": N_LOCAL,
        "seeds": list(SEEDS),
        "protocol": "A",
        "lambda_temperature": config_e413["temperature"]["lambda_temperature"],
        "lambda_flux": 0.0,
        "lambda_local": config_e413["lambda_local"],
        "weights": config_e413["weights"],
        "adam_steps": FULL_ADAM_STEPS,
        "lbfgs_steps": FULL_LBFGS_STEPS,
        "adam_lr": config_e413["adam_lr"],
        "clip_norm": CLIP_NORM,
        "include_initial": False,
        "hidden_dim": HIDDEN_DIM,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "activation": "tanh",
        "start_fingerprint": start,
        "init_checkpoint": str(_e410_checkpoint()),
        "control": "существующие checkpoint E4.13 A, без переобучения",
        "best_checkpoint": "минимум полной потери, то же правило, что train_interface_recovery",
        "tf32": False,
        "environment": environment,
        "success_rule": _success_rule(),
        "unchanged": [
            "архитектура",
            "PDE и коэффициенты",
            "граничные и интерфейсные условия",
            "формулы loss",
            "λ",
            "Adam, LBFGS, learning rate, clip",
            "число и распределение базовых точек",
            "число локальных точек",
            "пространственная полоса",
            "оценочные сетки",
            "FD reference",
        ],
    }


def _preflight_markdown(payload: dict, sampling: dict) -> str:
    lines = [
        "# E4.15 preflight",
        "",
        f"Статус: `{payload['status']}`.",
        "",
        "Локальная полоса E4.13 общая для всех seed и порождена `sample_local_band` с generator seed 0. "
        "E4.15 вызывает ту же функцию с тем же seed и тем же порядком `torch.rand`. "
        "Меняется только `t_stop`: 1e-3 на 5e-3. Пространственные единичные числа и их аффинный образ совпадают побитово.",
        "",
        payload["seed0_limitation"],
        "",
        "## Нормализация",
        "",
        payload["normalization"]["formula"],
        payload["normalization"]["note"],
        "",
        "## Локальная выборка",
        "",
        "| | E4.13 | E4.15 |",
        "|---|---:|---:|",
    ]
    left = sampling["e413"]
    right = sampling["e415"]
    rows = (
        ("точек в слое", left["counts"]["layer_1"], right["counts"]["layer_1"]),
        ("t1 min", left["t1_min"], right["t1_min"]),
        ("t1 max", left["t1_max"], right["t1_max"]),
        ("x1 min", left["x1_min"], right["x1_min"]),
        ("x1 max", left["x1_max"], right["x1_max"]),
        ("средний шаг t1", left["t1_mean_consecutive_gap"], right["t1_mean_consecutive_gap"]),
        ("средний шаг x1", left["x1_mean_consecutive_gap"], right["x1_mean_consecutive_gap"]),
        ("средний NN t1", left["mean_nn_t_1"], right["mean_nn_t_1"]),
        ("средний NN x1", left["mean_nn_x_1"], right["mean_nn_x_1"]),
    )
    for name, a_value, b_value in rows:
        lines.append(f"| {name} | {a_value:.6g} | {b_value:.6g} |")
    lines.extend(
        [
            "",
            f"Checksum x1 E4.13: `{left['checksums']['x_1']}`.",
            f"Checksum x1 E4.15: `{right['checksums']['x_1']}`.",
            f"Checksum t1 E4.13: `{left['checksums']['t_1']}`.",
            f"Checksum t1 E4.15: `{right['checksums']['t_1']}`.",
            "",
            "Гистограмма t слоя 1, E4.13: " + ", ".join(f"{key}={value}" for key, value in left["time_histogram_layer_1"].items()) + ".",
            "Гистограмма t слоя 1, E4.15: " + ", ".join(f"{key}={value}" for key, value in right["time_histogram_layer_1"].items()) + ".",
            "",
            "## Проверки",
            "",
        ]
    )
    for item in payload["checks"]:
        mark = "да" if item["passed"] else "нет"
        kind = "критическая" if item["critical"] else "пояснение"
        lines.append(f"- {item['name']}: {mark} ({kind}). {item['detail']}")
    if payload["critical_failed"]:
        lines.extend(["", "Обучение не запускается. Критические отказы: " + ", ".join(payload["critical_failed"]) + "."])
    else:
        lines.extend(["", "Критических отказов нет. Обучение разрешено."])
    lines.append("")
    return "\n".join(lines)


def train(force: bool) -> None:
    artifact = _artifact_dir()
    preflight_path = artifact / "preflight" / "preflight.json"
    if not preflight_path.is_file():
        raise RuntimeError("нет preflight, обучение остановлено")
    preflight_payload = _read_json(preflight_path)
    if preflight_payload["status"] != "pass":
        raise RuntimeError("preflight не пройден, обучение остановлено")
    _require_cuda()
    problem = TwoLayerTransient()
    config = _read_json(artifact / "config" / "experiment_config.json")
    device = torch.device("cuda")
    points = _move_points(sample_local_band(problem, EXTENDED_BAND, N_LOCAL, LOCAL_SEED, torch.device("cpu")), device)
    if _tensor_hash(points.x_1) != _read_json(artifact / "data" / "local_sampling_summary.json")["e415"]["checksums"]["x_1"]:
        raise RuntimeError("локальные x на устройстве не совпали с preflight")
    sample = load_interface_sample(_e413_dir() / "points" / "interface.pt", device, problem)
    weights = {key: float(value) for key, value in config["weights"].items()}
    init_path = _e410_checkpoint()
    for seed in SEEDS:
        directory = artifact / "seeds" / f"seed_{seed}"
        if (directory / "checkpoint.pt").is_file() and (directory / "train.json").is_file() and not force:
            print(f"seed {seed} уже обучен", flush=True)
            continue
        batch = _load_batch(_collocation_path(seed), device)
        expected = _read_json(_e413_dir() / "samples.json")["per_seed"][str(seed)]
        checksums = _batch_checksums(batch)
        if checksums["base_x"] != expected["base_x"] or checksums["base_t"] != expected["base_t"]:
            raise RuntimeError(f"seed {seed}: базовые точки не совпали с E4.13")
        if checksums["base_x_2"] != expected["base_x_2"] or checksums["base_t_2"] != expected["base_t_2"]:
            raise RuntimeError(f"seed {seed}: второй слой не совпал с E4.13")
        _train_one(problem, device, batch, points, sample, weights, config, seed, directory, init_path, checksums)
        torch.cuda.empty_cache()


def _train_one(problem, device, batch, points, sample, weights, config, seed: int, directory: Path, init_path: Path, base_checksums: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if "exp4_13" in str(init_path):
        raise RuntimeError("инициализация из E4.13 запрещена")
    state = torch.load(init_path, map_location="cpu", weights_only=False)
    if find_optimizer_state(state):
        raise RuntimeError("в стартовом checkpoint есть состояние оптимизатора")
    model_1, model_2 = _fresh_pair(problem, device, state)
    start = _pair_fingerprint(model_1, model_2)
    if start != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с E4.10 B")
    set_seed(seed)
    if _pair_fingerprint(model_1, model_2) != start:
        raise RuntimeError("set_seed изменил стартовые веса")
    print(f"старт A seed {seed}, Adam {FULL_ADAM_STEPS}, LBFGS {FULL_LBFGS_STEPS}", flush=True)
    started = time.perf_counter()
    with capture_new_adam() as probe:
        trained = train_interface_recovery(
            model_1,
            model_2,
            batch,
            points,
            sample,
            problem,
            weights,
            float(config["lambda_local"]),
            float(config["lambda_temperature"]),
            float(config["lambda_flux"]),
            adam_epochs=FULL_ADAM_STEPS,
            adam_lr=float(config["adam_lr"]),
            lbfgs_steps=FULL_LBFGS_STEPS,
            log_every=FULL_LOG_EVERY,
            include_initial=False,
        )
    seconds = time.perf_counter() - started
    created = probe["created"]
    if len(created) != 1 or moments_were_loaded(created[0], probe["load_state_dict_calls"]):
        raise RuntimeError(f"seed {seed}: Adam не новый")
    if created[0]["class_name"] != "Adam" or float(created[0]["learning_rate"]) != float(config["adam_lr"]):
        raise RuntimeError(f"seed {seed}: learning rate Adam изменился")
    if trained.lbfgs_error:
        raise RuntimeError(f"seed {seed}: LBFGS остановился: {trained.lbfgs_error}")
    if len(trained.history.total) != FULL_ADAM_STEPS + FULL_LBFGS_STEPS:
        raise RuntimeError(f"seed {seed}: длина истории {len(trained.history.total)}")
    best = expected_best_checkpoint(trained.history.total, float(trained.opening["total"]), FULL_ADAM_STEPS)
    if int(best["best_index"]) != int(trained.best_index) or abs(float(best["best_total"]) - float(trained.best_total)) > 0.0:
        raise RuntimeError(f"seed {seed}: best checkpoint не совпал с минимумом истории")
    if not trained.finite:
        raise RuntimeError(f"seed {seed}: история не конечна")
    final = state_fingerprint(trained.best_state[0]) + ":" + state_fingerprint(trained.best_state[1])
    checksums = {
        **base_checksums,
        "local_x": _tensor_hash(points.x_1),
        "local_t": _tensor_hash(points.t_1),
        "interface_t": _tensor_hash(sample.t),
        "interface_x": _tensor_hash(sample.x),
    }
    if checksums["base_x"] != base_checksums["base_x"] or checksums["local_x"] != _tensor_hash(points.x_1):
        raise RuntimeError("обучение изменило координаты")
    payload = {
        "variant": PROTOCOL,
        "letter": "A",
        "seed": seed,
        "source": "новый прогон E4.15",
        "start_fingerprint": start,
        "final_fingerprint": final,
        "init_source": str(init_path),
        "train_seconds": seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "best_total": trained.best_total,
        "opening": trained.opening,
        "finite": True,
        "lbfgs_error": None,
        "checksums": checksums,
        "coefficients": {
            "lambda_temperature": float(config["lambda_temperature"]),
            "lambda_flux": float(config["lambda_flux"]),
            "lambda_local": float(config["lambda_local"]),
        },
        "optimizer_probe": {
            "class_name": created[0]["class_name"],
            "learning_rate": float(created[0]["learning_rate"]),
            "moments_loaded": False,
            "init_checkpoint": str(init_path),
        },
        "best_check": best,
        "history_length": len(trained.history.total),
    }
    _write_json(directory / "train.json", payload)
    _write_json(directory / "config.json", {"seed": seed, "protocol": "A", **payload["coefficients"], "start_fingerprint": start})
    np.savez_compressed(directory / "history.npz", **trained.history.as_arrays())
    checkpoint = {
        "model_layer_1": trained.best_state[0],
        "model_layer_2": trained.best_state[1],
        "final_model_layer_1": trained.final_state[0],
        "final_model_layer_2": trained.final_state[1],
        "seed": seed,
        "start_fingerprint": start,
        "final_fingerprint": final,
        "experiment": "E4.15",
    }
    torch.save(checkpoint, directory / "checkpoint.pt")
    torch.save(
        {"model_layer_1": trained.final_state[0], "model_layer_2": trained.final_state[1], "seed": seed, "which": "last"},
        directory / "last_checkpoint.pt",
    )
    _save_batch(_load_batch(_collocation_path(seed), torch.device("cpu")), directory / "base_points.pt")
    shutil.copy2(_artifact_dir() / "data" / "local_points_extended.pt", directory / "local_points.pt")
    print(f"A seed {seed}: лучший {trained.best_stage} {trained.best_index}, {seconds:.1f} с", flush=True)


def _combine(parts: list[dict]) -> dict[str, float]:
    count = float(sum(float(part["count"]) for part in parts))
    if count <= 0:
        return {"count": 0.0, "rmse": math.nan, "mae": math.nan, "max_abs": math.nan, "sse": 0.0}
    sse = float(sum(float(part["sse"]) for part in parts))
    sum_abs = float(sum(float(part["mae"]) * float(part["count"]) for part in parts))
    return {
        "count": count,
        "rmse": float(math.sqrt(sse / count)),
        "mae": float(sum_abs / count),
        "max_abs": float(max(float(part["max_abs"]) for part in parts)),
        "sse": sse,
    }


def _cell(summary: dict, time_label: str, distance_label: str, layer: str) -> dict[str, float]:
    for cell in summary["cells"]:
        if cell["time"] == time_label and cell["distance"] == distance_label:
            stats = cell["layers"][layer]
            return {
                "count": float(stats["count"]),
                "rmse": float(stats["rmse"]),
                "mae": float(stats["mae"]),
                "max_abs": float(stats["max_abs"]),
                "sse": float(stats["sum_sq"]),
            }
    raise KeyError((time_label, distance_label, layer))


def _regions(summary: dict) -> dict[str, dict[str, dict[str, float]]]:
    output = {"layer_1": {}, "layer_2": {}}
    for layer, key in (("layer_1", "layer_1"), ("layer_2", "layer_2")):
        domain = summary[key]
        count = float(domain["count"])
        sse = float(domain["rmse"]) ** 2 * count
        output[layer]["domain"] = {
            "count": count,
            "rmse": float(domain["rmse"]),
            "mae": float(domain["mae"]),
            "max_abs": float(domain["max_abs"]),
            "sse": sse,
        }
        for name, labels in TIME_GROUPS.items():
            output[layer][name] = _combine([_cell(summary, label, distance, layer) for label in labels for distance in DISTANCE_LABELS])
        for name, labels in DISTANCE_GROUPS.items():
            output[layer][name] = _combine([_cell(summary, time_label, label, layer) for time_label in TIME_LABELS for label in labels])
        output[layer]["target"] = _cell(summary, "[0.001, 0.005)", "|x-ξ| < 0.005", layer)
        output[layer]["neighbor_spatial"] = _cell(summary, "[0.001, 0.005)", "0.005 ≤ |x-ξ| < 0.01", layer)
        output[layer]["early_near"] = _combine(
            [
                _cell(summary, "[0.0001, 0.001)", "|x-ξ| < 0.005", layer),
                _cell(summary, "[0.0001, 0.001)", "0.005 ≤ |x-ξ| < 0.01", layer),
            ]
        )
        output[layer]["later_band"] = _combine(
            [
                _cell(summary, "[0.005, 0.01)", distance, layer)
                for distance in ("|x-ξ| < 0.005", "0.005 ≤ |x-ξ| < 0.01", "0.01 ≤ |x-ξ| < 0.02")
            ]
        )
        target = output[layer]["target"]
        rest_count = count - float(target["count"])
        rest_sse = sse - float(target["sse"])
        rest_abs = float(domain["mae"]) * count - float(target["mae"]) * float(target["count"])
        output[layer]["rest_of_layer"] = {
            "count": rest_count,
            "rmse": float(math.sqrt(rest_sse / rest_count)) if rest_count else math.nan,
            "mae": float(rest_abs / rest_count) if rest_count else math.nan,
            "max_abs": math.nan,
            "sse": rest_sse,
        }
    return output


def _distribution(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    absolute = np.abs(flat)
    sse = float(np.dot(flat, flat))
    return {
        "count": float(flat.size),
        "rmse": float(math.sqrt(np.mean(flat * flat))),
        "mae": float(np.mean(absolute)),
        "median_abs": float(np.median(absolute)),
        "p95_abs": float(np.percentile(absolute, 95)),
        "p99_abs": float(np.percentile(absolute, 99)),
        "max_abs": float(absolute.max()),
        "sse": sse,
    }


def _materials(problem: TwoLayerTransient):
    return (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )


def _target_mask(x: np.ndarray, t: np.ndarray, problem: TwoLayerTransient, layer: int) -> tuple[np.ndarray, np.ndarray]:
    if layer == 1:
        space = (x < problem.interface) & (np.abs(x - problem.interface) < 0.005)
    else:
        space = (x > problem.interface) & (np.abs(x - problem.interface) < 0.005)
    time = (t >= 0.001) & (t < 0.005)
    return x[space], t[time]


def _load_trained(path: Path, problem: TwoLayerTransient, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_1, model_2 = _fresh_pair(problem, device, state)
    model_1.eval()
    model_2.eval()
    return model_1, model_2, _pair_fingerprint(model_1, model_2)


def _field_windows(predicted: np.ndarray, reference: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float) -> dict:
    windows = {
        "domain": (np.ones(t.size, dtype=bool), np.ones(x.size, dtype=bool)),
        "layer_1": (np.ones(t.size, dtype=bool), x < interface),
        "layer_2": (np.ones(t.size, dtype=bool), x > interface),
        "t_[0,0.001)": ((t >= 0.0) & (t < 0.001), np.ones(x.size, dtype=bool)),
        "t_[0.001,0.005)": ((t >= 0.001) & (t < 0.005), np.ones(x.size, dtype=bool)),
        "t_[0.005,0.01)": ((t >= 0.005) & (t < 0.01), np.ones(x.size, dtype=bool)),
        "t_[0.01,0.1]": ((t >= 0.01) & (t <= 0.1), np.ones(x.size, dtype=bool)),
        "near_0.01": (np.ones(t.size, dtype=bool), np.abs(x - interface) < 0.01),
        "focus_|x-0.5|<0.01_t_[0.001,0.005)": ((t >= 0.001) & (t < 0.005), np.abs(x - interface) < 0.01),
    }
    output = {}
    for name, (time_mask, space_mask) in windows.items():
        block_p = predicted[np.ix_(time_mask, space_mask)]
        block_r = reference[np.ix_(time_mask, space_mask)]
        metrics = field_metrics(block_p, block_r)
        output[name] = metrics.as_dict()
    return output


def evaluate(force: bool) -> None:
    artifact = _artifact_dir()
    if _read_json(artifact / "preflight" / "preflight.json")["status"] != "pass":
        raise RuntimeError("preflight не пройден")
    _require_cuda()
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    reference = _load_reference(problem)
    axes = _axes(problem)
    jobs = [("C", None, _e413_dir() / "control" / "checkpoint.pt", _e413_dir() / "control" / "metrics.json")]
    for seed in SEEDS:
        jobs.append(("E4.13A", seed, _e413_checkpoint(seed), _e413_dir() / "temperature" / f"seed_{seed}" / "metrics.json"))
        jobs.append(("E4.15", seed, artifact / "seeds" / f"seed_{seed}" / "checkpoint.pt", artifact / "seeds" / f"seed_{seed}" / "train.json"))
    for label, seed, checkpoint, meta_path in jobs:
        name = f"{label}_seed_{seed}" if seed is not None else label
        destination = artifact / "evaluation" / "raw" / f"{name}.json"
        if destination.is_file() and not force:
            print(f"оценка {name} уже есть", flush=True)
            continue
        print(f"оценка {name}", flush=True)
        payload = _evaluate_one(label, seed, checkpoint, meta_path, problem, device, reference, axes, artifact)
        _write_json(destination, payload)
        torch.cuda.empty_cache()


def _evaluate_one(label, seed, checkpoint, meta_path, problem, device, reference, axes, artifact: Path) -> dict:
    array_dir = artifact / "evaluation" / "arrays"
    array_dir.mkdir(parents=True, exist_ok=True)
    model_1, model_2, fingerprint = _load_trained(checkpoint, problem, device)
    meta = _read_json(meta_path)
    expected = meta["final_fingerprint"]
    if fingerprint != expected:
        raise RuntimeError(f"{label} seed {seed}: fingerprint не совпал")
    headline = _score_pair(model_1, model_2, problem, reference, device)
    published_field = None
    if label in {"E4.13A", "C"}:
        published_field = float(meta["field"]["relative_l2"])
        if abs(float(headline["relative_l2"]) - published_field) > PUBLISHED_FIELD_TOL:
            raise RuntimeError(f"{label} seed {seed}: headline relative L2 не воспроизвёл E4.13")
    predicted = np.empty_like(reference.temperature)
    left = reference.x < problem.interface
    predicted[:, left] = predict_field(model_1, reference.x[left], reference.t, device)
    predicted[:, ~left] = predict_field(model_2, reference.x[~left], reference.t, device)
    windows = _field_windows(predicted, reference.temperature, reference.x, reference.t, problem.interface)
    stride = max(1, reference.t.size // 200)
    np.savez_compressed(
        array_dir / f"field_{label}_{seed}.npz",
        x=reference.x,
        t=reference.t[::stride],
        error=(predicted - reference.temperature)[::stride],
    )
    del predicted
    materials = _materials(problem)
    grids = {}
    distributions = {}
    for grid in GRID_NAMES:
        x_axis, t_axis = axes[grid]
        summary = scan_models(model_1, model_2, problem, x_axis, t_axis, device)
        regions = _regions(summary)
        if label in {"E4.13A", "C"}:
            published = float(meta["grids"][grid]["strong_form_rmse"])
            if abs(float(summary["strong_form_rmse"]) - published) > PUBLISHED_STRONG_TOL:
                raise RuntimeError(f"{label} {grid}: strong-form не воспроизвёл E4.13")
        grids[grid] = {
            "strong_form_rmse": float(summary["strong_form_rmse"]),
            "pooled_rmse": float(summary["pooled_rmse"]),
            "layer_1_rmse": float(summary["layer_1"]["rmse"]),
            "layer_2_rmse": float(summary["layer_2"]["rmse"]),
            "regions": regions,
            "published_strong_form_rmse": None if label == "E4.15" else float(meta["grids"][grid]["strong_form_rmse"]),
        }
        layer_distributions = {}
        for layer_index, model, material in ((1, model_1, materials[0]), (2, model_2, materials[1])):
            x_band, t_band = _target_mask(x_axis, t_axis, problem, layer_index)
            field = _residual_block(model, material, x_band, t_band, device, 65536)
            stats = _distribution(field)
            scan_rmse = regions[f"layer_{layer_index}"]["target"]["rmse"]
            if abs(stats["rmse"] - scan_rmse) > TARGET_RMSE_TOL:
                raise RuntimeError(f"{label} {grid} layer {layer_index}: RMSE ячейки не совпала со scan")
            stats["scan_rmse"] = scan_rmse
            layer_distributions[f"layer_{layer_index}"] = stats
        distributions[grid] = layer_distributions
        print(f"  {grid}: strong-form {summary['strong_form_rmse']:.6e}", flush=True)
    x_plot, t_plot = plot_axes(problem)
    _, residual_plot_1, residual_plot_2 = _import_residual_field(model_1, model_2, problem, x_plot, t_plot, device)
    x800, t800 = axes[PRIMARY_GRID]
    zoom_x = x800[np.abs(x800 - problem.interface) < 0.02]
    zoom_t = t800[t800 < 0.01]
    zoom_left = zoom_x < problem.interface
    zoom_right = zoom_x > problem.interface
    zoom_1 = _residual_block(model_1, materials[0], zoom_x[zoom_left], zoom_t, device, 65536)
    zoom_2 = _residual_block(model_2, materials[1], zoom_x[zoom_right], zoom_t, device, 65536)
    near_x = x800[(x800 < problem.interface) & (np.abs(x800 - problem.interface) < 0.005)]
    profile_field = _residual_block(model_1, materials[0], near_x, t800, device, 65536)
    profile_t = np.sqrt(np.mean(np.square(profile_field), axis=1))
    window = (t800 >= 0.001) & (t800 < 0.005)
    distance_field = _residual_block(model_1, materials[0], x800[x800 < problem.interface], t800[window], device, 65536)
    profile_x = np.sqrt(np.mean(np.square(distance_field), axis=0))
    np.savez_compressed(
        array_dir / f"maps_{label}_{seed}.npz",
        x=x_plot,
        t=t_plot,
        residual_1=residual_plot_1,
        residual_2=residual_plot_2,
    )
    np.savez_compressed(
        array_dir / f"zoom_{label}_{seed}.npz",
        x1=zoom_x[zoom_left],
        x2=zoom_x[zoom_right],
        t=zoom_t,
        residual_1=zoom_1,
        residual_2=zoom_2,
    )
    np.savez_compressed(
        array_dir / f"profiles_{label}_{seed}.npz",
        t=t800,
        rmse_t_layer1_near=profile_t,
        x_layer1=x800[x800 < problem.interface],
        rmse_x_layer1_target_time=profile_x,
    )
    coupling = interface_coupling(model_1, model_2, problem, uniform_times(8001, problem.t_min, problem.t_final), device)
    series = coupling["series"]
    np.savez_compressed(
        array_dir / f"interface_{label}_{seed}.npz",
        t=series["t"],
        delta_t=series["temperature_1"] - series["temperature_2"],
        delta_q=series["flux_1"] - series["flux_2"],
    )
    energy = layer_balance_rows(model_1, model_2, problem, device, order=8)
    del model_1, model_2
    return {
        "label": label,
        "seed": seed,
        "fingerprint": fingerprint,
        "field_headline": {key: float(value) for key, value in headline.items()},
        "field_windows_full_fd": windows,
        "grids": grids,
        "target_distribution": distributions,
        "interface": coupling["summary"],
        "energy": energy,
        "published_relative_l2": published_field,
    }


def _import_residual_field(model_1, model_2, problem, x, t, device):
    from thermal_protection.evaluation.residual_localization import residual_field

    return residual_field(model_1, model_2, problem, x, t, device)


def report() -> None:
    artifact = _artifact_dir()
    runs = {}
    for seed in SEEDS:
        runs[("E4.13A", seed)] = _read_json(artifact / "evaluation" / "raw" / f"E4.13A_seed_{seed}.json")
        runs[("E4.15", seed)] = _read_json(artifact / "evaluation" / "raw" / f"E4.15_seed_{seed}.json")
    control = _read_json(artifact / "evaluation" / "raw" / "C.json")
    summary = _build_summary(runs, control)
    _write_tables(artifact, summary)
    _write_json(artifact / "statistics" / "summary.json", summary)
    _plots(artifact, runs, control, summary)
    _write_reports(artifact, summary)
    print(f"статус {summary['status']}", flush=True)
    print(artifact / "README.md", flush=True)


def _metric(run: dict, grid: str, layer: str, region: str, key: str = "rmse") -> float:
    return float(run["grids"][grid]["regions"][layer][region][key])


def _ratio(new: float, old: float, floor: float = 0.0) -> float:
    denominator = max(abs(old), floor)
    if denominator == 0.0:
        return math.nan
    return float(new / old)


def _energy_map(rows: list[dict]) -> dict[str, dict]:
    output = {}
    for row in rows:
        if abs(float(row["t_a"])) < 1e-15 and abs(float(row["t_b"]) - 0.1) < 1e-15:
            key = "[0, 0.1]"
        elif abs(float(row["t_a"]) - 0.001) < 1e-15 and abs(float(row["t_b"]) - 0.01) < 1e-15:
            key = "[0.001, 0.01]"
        elif abs(float(row["t_a"])) < 1e-15 and abs(float(row["t_b"]) - 0.001) < 1e-15:
            key = "[0, 0.001]"
        elif abs(float(row["t_a"]) - 0.01) < 1e-15:
            key = "[0.01, 0.1]"
        else:
            key = f"[{row['t_a']}, {row['t_b']}]"
        output[key] = row
    return output


def _build_summary(runs: dict, control: dict) -> dict:
    per_seed = []
    for seed in SEEDS:
        old = runs[("E4.13A", seed)]
        new = runs[("E4.15", seed)]
        target = {}
        target_all = True
        for grid in GRID_NAMES:
            old_rmse = _metric(old, grid, "layer_1", "target")
            new_rmse = _metric(new, grid, "layer_1", "target")
            target[grid] = {"e413": old_rmse, "e415": new_rmse, "difference": new_rmse - old_rmse, "improved": new_rmse < old_rmse}
            target_all = target_all and new_rmse < old_rmse
        strong_ratios = []
        layer2_ratios = []
        for grid in GRID_NAMES:
            strong_ratios.append(_ratio(new["grids"][grid]["strong_form_rmse"], old["grids"][grid]["strong_form_rmse"]))
            layer2_ratios.append(_ratio(new["grids"][grid]["layer_2_rmse"], old["grids"][grid]["layer_2_rmse"]))
        rel_old = float(old["field_headline"]["relative_l2"])
        rel_new = float(new["field_headline"]["relative_l2"])
        neighbors = {}
        neighbor_ratios = []
        for region in TRANSFER_REGIONS:
            old_rmse = _metric(old, PRIMARY_GRID, "layer_1", region)
            new_rmse = _metric(new, PRIMARY_GRID, "layer_1", region)
            ratio = _ratio(new_rmse, old_rmse)
            neighbors[region] = {"e413": old_rmse, "e415": new_rmse, "ratio": ratio, "difference": new_rmse - old_rmse}
            neighbor_ratios.append(ratio)
        interface_keys = ("temperature_jump_max", "temperature_jump_rmse", "flux_mismatch_rmse", "flux_mismatch_max")
        interface_ratios = [_ratio(float(new["interface"][key]), float(old["interface"][key])) for key in interface_keys]
        energy_old = _energy_map(old["energy"])
        energy_new = _energy_map(new["energy"])
        energy_global = _abs_ratio(energy_new["[0, 0.1]"]["global_raw"], energy_old["[0, 0.1]"]["global_raw"])
        energy_layer = _abs_ratio(energy_new["[0, 0.1]"]["layer_1_raw"], energy_old["[0, 0.1]"]["layer_1_raw"])
        per_seed.append(
            {
                "seed": seed,
                "target": target,
                "target_improved_primary": bool(target[PRIMARY_GRID]["improved"]),
                "target_improved_all_grids": bool(target_all),
                "strong_ratios": strong_ratios,
                "layer2_ratios": layer2_ratios,
                "relative_l2_e413": rel_old,
                "relative_l2_e415": rel_new,
                "relative_l2_ratio": _ratio(rel_new, rel_old),
                "neighbors": neighbors,
                "neighbor_ratios": neighbor_ratios,
                "interface_ratios": interface_ratios,
                "interface_keys": list(interface_keys),
                "energy_global_abs_ratio": energy_global,
                "energy_layer1_abs_ratio": energy_layer,
                "guardrail_fail": bool(
                    any(ratio > STRONG_FORM_RATIO_MAX for ratio in strong_ratios)
                    or any(ratio > LAYER2_RATIO_MAX for ratio in layer2_ratios)
                    or rel_new > rel_old
                ),
            }
        )
    comparable = True
    status = classify(per_seed, comparable)
    paired = _paired_rows(runs)
    return {
        "status": status,
        "reason": _status_reason(status, per_seed),
        "per_seed": per_seed,
        "paired": paired,
        "control_fingerprint": control["fingerprint"],
        "comparable": comparable,
        "n": len(SEEDS),
        "statistical_power": "n=3, мощность низкая, интервал Стьюдента не является доказательством причинности",
    }


def _abs_ratio(new: float, old: float) -> float:
    new_abs = abs(float(new))
    old_abs = abs(float(old))
    if new_abs < ENERGY_ABS_FLOOR and old_abs < ENERGY_ABS_FLOOR:
        return 1.0
    return _ratio(new_abs, old_abs, floor=ENERGY_ABS_FLOOR)


def classify(seed_rows: list[dict], comparable: bool) -> str:
    if not comparable or len(seed_rows) != 3:
        return "inconclusive"
    n_target = sum(bool(row["target_improved_primary"]) for row in seed_rows)
    n_all_grids = sum(bool(row["target_improved_all_grids"]) for row in seed_rows)
    guard_fail = any(bool(row["guardrail_fail"]) for row in seed_rows)
    neighbor_flags = [any(float(ratio) > NEIGHBOR_RATIO_LIMITED for ratio in row["neighbor_ratios"]) for row in seed_rows]
    reject_neighbors = [any(float(ratio) > NEIGHBOR_RATIO_REJECT for ratio in row["neighbor_ratios"]) for row in seed_rows]
    interface_flags = [any(float(ratio) > INTERFACE_RATIO_LIMITED for ratio in row["interface_ratios"]) for row in seed_rows]
    interface_reject = all(any(float(ratio) > INTERFACE_RATIO_REJECT for ratio in row["interface_ratios"]) for row in seed_rows)
    layer_ratios = [float(row["energy_layer1_abs_ratio"]) for row in seed_rows]
    global_ratios = [float(row["energy_global_abs_ratio"]) for row in seed_rows]
    energy_systematic = all(value > 1.0 for value in layer_ratios + global_ratios) and (sum(layer_ratios) / len(layer_ratios) > ENERGY_RATIO_SYSTEMATIC)
    energy_reject = energy_systematic and (sum(layer_ratios) / len(layer_ratios) > ENERGY_RATIO_REJECT)
    if n_target <= 1 or guard_fail or sum(reject_neighbors) >= 2 or interface_reject or energy_reject:
        return "hypothesis_rejected"
    clean = (
        n_all_grids == 3
        and not any(neighbor_flags)
        and not any(interface_flags)
        and not energy_systematic
    )
    if clean:
        return "hypothesis_supported"
    return "partial_improvement"


def _self_check_decision() -> None:
    def row(improved, all_grids=True, strong=1.0, layer2=1.0, rel=1.0, neighbors=(1.0, 1.0, 1.0, 1.0), interface=(1.0, 1.0, 1.0, 1.0), energy=1.0):
        return {
            "target_improved_primary": improved,
            "target_improved_all_grids": all_grids and improved,
            "strong_ratios": [strong, strong, strong],
            "layer2_ratios": [layer2, layer2, layer2],
            "relative_l2_ratio": rel,
            "relative_l2_e415": rel,
            "relative_l2_e413": 1.0,
            "neighbor_ratios": list(neighbors),
            "interface_ratios": list(interface),
            "energy_global_abs_ratio": energy,
            "energy_layer1_abs_ratio": energy,
            "guardrail_fail": strong > STRONG_FORM_RATIO_MAX or layer2 > LAYER2_RATIO_MAX or rel > 1.0,
        }

    assert classify([row(True), row(True), row(True)], True) == "hypothesis_supported"
    assert classify([row(True), row(True), row(False)], True) == "partial_improvement"
    assert classify([row(True), row(False), row(False)], True) == "hypothesis_rejected"
    assert classify([row(True, strong=1.06), row(True), row(True)], True) == "hypothesis_rejected"
    assert classify([row(True, neighbors=(1.15, 1.0, 1.0, 1.0)), row(True), row(True)], True) == "partial_improvement"
    assert classify([row(True, neighbors=(1.4, 1.0, 1.0, 1.0)), row(True, neighbors=(1.4, 1.0, 1.0, 1.0)), row(True)], True) == "hypothesis_rejected"
    assert classify([row(True), row(True), row(True)], False) == "inconclusive"
    assert classify([row(True, all_grids=False), row(True), row(True)], True) == "partial_improvement"


def _seed_list(seeds: list[int]) -> str:
    if not seeds:
        return "ни у одного seed"
    return ", ".join(str(seed) for seed in seeds)


def _status_reason(status: str, rows: list[dict]) -> str:
    improved = [int(row["seed"]) for row in rows if row["target_improved_primary"]]
    failed = [int(row["seed"]) for row in rows if row["guardrail_fail"]]
    return (
        f"Целевая RMSE слоя 1 на 800×4001 ниже у seed {_seed_list(improved)}. "
        f"Обязательный guardrail нарушен у seed {_seed_list(failed)}. "
        f"Статус `{status}` выставлен заранее записанным правилом, без подстройки порогов."
    )


def _paired_rows(runs: dict) -> list[dict]:
    catalog = [("field", "relative_l2"), ("field", "rmse"), ("field", "mae"), ("field", "max_abs")]
    rows = []
    for grid in GRID_NAMES:
        for key in ("strong_form_rmse", "layer_1_rmse", "layer_2_rmse"):
            catalog.append((f"grid:{grid}", key))
        for layer in ("layer_1", "layer_2"):
            for region in ("domain", "target", *TRANSFER_REGIONS, "abs_dx_<0.005", "abs_dx_>=0.05", "t_[0.001,0.005)", "t_[0.01,0.1]"):
                catalog.append((f"region:{grid}:{layer}:{region}", "rmse"))
    for group, key in catalog:
        values_old = []
        values_new = []
        for seed in SEEDS:
            old = _extract(runs[("E4.13A", seed)], group, key)
            new = _extract(runs[("E4.15", seed)], group, key)
            values_old.append(old)
            values_new.append(new)
            rows.append(
                {
                    "metric": f"{group}:{key}",
                    "seed": seed,
                    "e413": old,
                    "e415": new,
                    "difference": new - old,
                    "kind": "paired",
                }
            )
        rows.extend(_summary_stats(f"{group}:{key}", values_old, values_new))
    return rows


def _extract(run: dict, group: str, key: str) -> float:
    if group == "field":
        return float(run["field_headline"][key])
    if group.startswith("grid:"):
        return float(run["grids"][group.split(":", 1)[1]][key])
    _, grid, layer, region = group.split(":")
    return _metric(run, grid, layer, region, key)


def _summary_stats(metric: str, old: list[float], new: list[float]) -> list[dict]:
    from scipy.stats import t as student_t

    difference = np.asarray(new, dtype=np.float64) - np.asarray(old, dtype=np.float64)
    n = difference.size
    mean = float(difference.mean())
    std = float(difference.std(ddof=1))
    half = float(student_t.ppf(0.975, n - 1) * std / math.sqrt(n))
    return [
        {
            "metric": metric,
            "seed": "summary",
            "e413_mean": float(np.mean(old)),
            "e415_mean": float(np.mean(new)),
            "e413_std": float(np.std(old, ddof=1)),
            "e415_std": float(np.std(new, ddof=1)),
            "difference_mean": mean,
            "difference_std": std,
            "difference_median": float(np.median(difference)),
            "difference_min": float(difference.min()),
            "difference_max": float(difference.max()),
            "ci95_low": mean - half,
            "ci95_high": mean + half,
            "e415_better": int(np.sum(difference < 0)),
            "e413_better": int(np.sum(difference > 0)),
            "ties": int(np.sum(difference == 0)),
            "kind": "summary",
        }
    ]


def _write_tables(artifact: Path, summary: dict) -> None:
    evaluation = artifact / "evaluation"
    raw_dir = evaluation / "raw"
    field_rows = []
    strong_rows = []
    interface_rows = []
    energy_rows = []
    target_rows = []
    breakdown_rows = []
    labels = [("E4.13A", seed) for seed in SEEDS] + [("E4.15", seed) for seed in SEEDS] + [("C", None)]
    for label, seed in labels:
        name = f"{label}_seed_{seed}.json" if seed is not None else "C.json"
        run = _read_json(raw_dir / name)
        base = {"label": label, "seed": seed if seed is not None else ""}
        field_rows.append({**base, **run["field_headline"], **{f"full_{key}_{item}": value for key, window in run["field_windows_full_fd"].items() for item, value in window.items()}})
        interface_rows.append({**base, **{key: value for key, value in run["interface"].items() if not isinstance(value, dict)}})
        for row in run["energy"]:
            energy_rows.append({**base, **row})
        for grid, payload in run["grids"].items():
            strong_rows.append({**base, "grid": grid, "strong_form_rmse": payload["strong_form_rmse"], "layer_1_rmse": payload["layer_1_rmse"], "layer_2_rmse": payload["layer_2_rmse"]})
            for layer, regions in payload["regions"].items():
                for region, stats in regions.items():
                    breakdown_rows.append({**base, "grid": grid, "layer": layer, "region": region, **stats})
            for layer, stats in run["target_distribution"][grid].items():
                paired_sse = ""
                if label == "E4.15":
                    other = _read_json(raw_dir / f"E4.13A_seed_{seed}.json")
                    old_sse = float(other["target_distribution"][grid][layer]["sse"])
                    new_sse = float(stats["sse"])
                    paired_sse = (new_sse - old_sse) / old_sse if old_sse else ""
                target_rows.append({**base, "grid": grid, "layer": layer, **stats, "excess_sse_fraction_of_e413": paired_sse})
    _write_csv(evaluation / "field_metrics.csv", field_rows)
    _write_csv(evaluation / "strong_form_metrics.csv", strong_rows)
    _write_csv(evaluation / "interface_metrics.csv", interface_rows)
    _write_csv(evaluation / "energy_metrics.csv", energy_rows)
    _write_csv(evaluation / "target_region_metrics.csv", target_rows)
    _write_csv(evaluation / "spatial_temporal_breakdown.csv", breakdown_rows)
    _write_csv(artifact / "statistics" / "paired_differences.csv", [row for row in summary["paired"] if row["kind"] == "paired"])
    _write_csv(artifact / "statistics" / "paired_summary.csv", [row for row in summary["paired"] if row["kind"] == "summary"])


def _plots(artifact: Path, runs: dict, control: dict, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = artifact / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    arrays = artifact / "evaluation" / "arrays"
    _plot_residual_maps(plt, plot_dir / "residual_maps.png", arrays)
    _plot_target(plt, plot_dir / "target_region_residual.png", arrays, runs)
    _plot_profiles(plt, plot_dir / "temporal_residual_profiles.png", arrays, "t")
    _plot_profiles(plt, plot_dir / "distance_residual_profiles.png", arrays, "x")
    _plot_layer_bars(plt, plot_dir / "layer_rmse.png", runs)
    _plot_field(plt, plot_dir / "field_error_maps.png", arrays)
    _plot_interface(plt, plot_dir / "interface_metrics.png", arrays, control)
    _plot_paired(plt, plot_dir / "paired_differences.png", summary)
    plt.close("all")


def _load_npz(path: Path):
    return np.load(path)


def _log_limits(arrays: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([np.abs(array).ravel() for array in arrays])
    values = values[np.isfinite(values) & (values > 0)]
    low = math.log10(float(np.percentile(values, 5)))
    high = math.log10(float(np.percentile(values, 99.5)))
    if high <= low:
        high = low + 1.0
    return low, high


def _plot_residual_maps(plt, path: Path, arrays: Path) -> None:
    fields = []
    loaded = {}
    for seed in SEEDS:
        for label in ("E4.13A", "E4.15"):
            data = _load_npz(arrays / f"maps_{label}_{seed}.npz")
            loaded[(label, seed)] = data
            fields.append(data["residual_1"])
    vmin, vmax = _log_limits(fields)
    figure, axes = plt.subplots(len(SEEDS), 2, figsize=(10, 9), sharex=True, sharey=True, constrained_layout=True)
    for row, seed in enumerate(SEEDS):
        for column, label in enumerate(("E4.13A", "E4.15")):
            data = loaded[(label, seed)]
            x = data["x"]
            left = x < 0.5
            shown = np.full((data["t"].size, x.size), np.nan)
            shown[:, left] = data["residual_1"]
            shown[:, ~left] = data["residual_2"]
            image = axes[row, column].pcolormesh(x, data["t"], np.log10(np.abs(shown) + 1e-8), shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
            axes[row, column].axvline(0.5, color="cyan", linewidth=0.8)
            axes[row, column].axhline(0.001, color="white", linestyle="--", linewidth=0.6)
            axes[row, column].axhline(0.005, color="white", linestyle="--", linewidth=0.6)
            axes[row, column].set_title(f"seed {seed}, {label}")
            axes[row, column].set_xlim(0.45, 0.55)
            axes[row, column].set_ylim(0.0, 0.02)
    figure.colorbar(image, ax=axes, label="log10(|r|)", shrink=0.8)
    figure.suptitle("Strong-form |r| у интерфейса, общая шкала")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_target(plt, path: Path, arrays: Path, runs: dict) -> None:
    fields = []
    loaded = {}
    for seed in SEEDS:
        for label in ("E4.13A", "E4.15"):
            data = _load_npz(arrays / f"zoom_{label}_{seed}.npz")
            loaded[(label, seed)] = data
            fields.append(data["residual_1"])
    vmin, vmax = _log_limits(fields)
    figure, axes = plt.subplots(len(SEEDS), 2, figsize=(10, 9), sharey=True, constrained_layout=True)
    for row, seed in enumerate(SEEDS):
        for column, label in enumerate(("E4.13A", "E4.15")):
            data = loaded[(label, seed)]
            image = axes[row, column].pcolormesh(
                data["x1"],
                data["t"],
                np.log10(np.abs(data["residual_1"]) + 1e-8),
                shading="auto",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
            )
            axes[row, column].axhline(0.001, color="white", linestyle="--", linewidth=0.7)
            axes[row, column].axhline(0.005, color="white", linestyle="--", linewidth=0.7)
            rmse = _metric(runs[(label, seed)], PRIMARY_GRID, "layer_1", "target")
            axes[row, column].set_title(f"seed {seed} {label}, RMSE ячейки {rmse:.3g}")
    figure.colorbar(image, ax=axes, label="log10(|r|), слой 1", shrink=0.8)
    figure.suptitle("Около интерфейса, слой 1. Белые линии: t=0.001 и t=0.005")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_profiles(plt, path: Path, arrays: Path, axis: str) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for axis_index, seed in enumerate(SEEDS):
        for label, style in (("E4.13A", "-"), ("E4.15", "--")):
            data = _load_npz(arrays / f"profiles_{label}_{seed}.npz")
            if axis == "t":
                axes[axis_index].plot(data["t"], data["rmse_t_layer1_near"], linestyle=style, label=label)
                axes[axis_index].axvline(0.001, color="0.5", linewidth=0.6)
                axes[axis_index].axvline(0.005, color="0.5", linewidth=0.6)
                axes[axis_index].set_xlim(0.0, 0.02)
                axes[axis_index].set_xlabel("t")
            else:
                axes[axis_index].plot(data["x_layer1"], data["rmse_x_layer1_target_time"], linestyle=style, label=label)
                axes[axis_index].set_xlabel("x")
            axes[axis_index].set_title(f"seed {seed}")
            axes[axis_index].set_yscale("log")
        axes[axis_index].legend(fontsize=8)
    ylabel = "RMSE |r| слоя 1, |x−0.5|<0.005" if axis == "t" else "RMSE |r| слоя 1 на t∈[0.001, 0.005)"
    axes[0].set_ylabel(ylabel)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_layer_bars(plt, path: Path, runs: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    index = np.arange(len(SEEDS))
    width = 0.35
    for axis, layer, title in ((axes[0], "layer_1_rmse", "Слой 1"), (axes[1], "layer_2_rmse", "Слой 2")):
        old = [runs[("E4.13A", seed)]["grids"][PRIMARY_GRID][layer] for seed in SEEDS]
        new = [runs[("E4.15", seed)]["grids"][PRIMARY_GRID][layer] for seed in SEEDS]
        axis.bar(index - width / 2, old, width, label="E4.13 A")
        axis.bar(index + width / 2, new, width, label="E4.15")
        axis.set_xticks(index, [str(seed) for seed in SEEDS])
        axis.set_title(title)
        axis.set_xlabel("seed")
    axes[0].set_ylabel(f"RMSE strong-form, {PRIMARY_GRID}")
    axes[0].legend()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_field(plt, path: Path, arrays: Path) -> None:
    fields = []
    loaded = {}
    for seed in SEEDS:
        for label in ("E4.13A", "E4.15"):
            data = _load_npz(arrays / f"field_{label}_{seed}.npz")
            loaded[(label, seed)] = data
            fields.append(np.abs(data["error"]))
    finite = np.concatenate([array.ravel() for array in fields])
    vmax = float(np.percentile(finite, 99.5))
    figure, axes = plt.subplots(len(SEEDS), 2, figsize=(10, 9), sharex=True, sharey=True, constrained_layout=True)
    for row, seed in enumerate(SEEDS):
        for column, label in enumerate(("E4.13A", "E4.15")):
            data = loaded[(label, seed)]
            image = axes[row, column].pcolormesh(data["x"], data["t"], np.abs(data["error"]), shading="auto", cmap="magma", vmin=0.0, vmax=vmax)
            axes[row, column].axvline(0.5, color="cyan", linewidth=0.8)
            axes[row, column].axhline(0.001, color="white", linestyle="--", linewidth=0.6)
            axes[row, column].axhline(0.005, color="white", linestyle="--", linewidth=0.6)
            axes[row, column].set_title(f"seed {seed}, {label}")
            axes[row, column].set_xlim(0.45, 0.55)
            axes[row, column].set_ylim(0.0, 0.02)
    figure.colorbar(image, ax=axes, label="|T_PINN − T_FD|", shrink=0.8)
    figure.suptitle("Ошибка температуры на FD-сетке, прореживание по времени только для рисунка")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_interface(plt, path: Path, arrays: Path, control: dict) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True, constrained_layout=True)
    control_data = _load_npz(arrays / "interface_C_None.npz")
    for column, seed in enumerate(SEEDS):
        for label, style in (("E4.13A", "-"), ("E4.15", "--")):
            data = _load_npz(arrays / f"interface_{label}_{seed}.npz")
            axes[0, column].plot(data["t"], np.abs(data["delta_t"]), linestyle=style, label=label)
            axes[1, column].plot(data["t"], np.abs(data["delta_q"]), linestyle=style, label=label)
        axes[0, column].plot(control_data["t"], np.abs(control_data["delta_t"]), color="0.5", linewidth=0.8, label="C")
        axes[1, column].plot(control_data["t"], np.abs(control_data["delta_q"]), color="0.5", linewidth=0.8, label="C")
        axes[0, column].set_title(f"seed {seed}")
        axes[0, column].set_xlim(0.0, 0.02)
        axes[1, column].set_xlabel("t")
        axes[0, column].legend(fontsize=7)
    axes[0, 0].set_ylabel("|ΔT|")
    axes[1, 0].set_ylabel("|Δq|")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_paired(plt, path: Path, summary: dict) -> None:
    metrics = [
        f"region:{PRIMARY_GRID}:layer_1:target:rmse",
        f"grid:{PRIMARY_GRID}:strong_form_rmse",
        f"grid:{PRIMARY_GRID}:layer_1_rmse",
        f"grid:{PRIMARY_GRID}:layer_2_rmse",
        "field:relative_l2",
    ]
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    index = np.arange(len(metrics))
    for offset, seed in enumerate(SEEDS):
        values = []
        for metric in metrics:
            match = next(row for row in summary["paired"] if row["kind"] == "paired" and row["metric"] == metric and int(row["seed"]) == seed)
            base = float(match["e413"])
            values.append(0.0 if base == 0.0 else float(match["difference"]) / abs(base))
        axis.bar(index + (offset - 1) * 0.25, values, 0.25, label=f"seed {seed}")
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.set_xticks(index, ["цель L1", "strong-form", "RMSE L1", "RMSE L2", "rel L2"], rotation=15)
    axis.set_ylabel("(E4.15 − E4.13 A) / |E4.13 A|")
    axis.legend()
    axis.set_title("Парные относительные разности, 800×4001")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _fmt(value: float) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "н/д"
    value = float(value)
    if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e4):
        return f"{value:.4e}"
    return f"{value:.6g}"


def _write_reports(artifact: Path, summary: dict) -> None:
    sampling = _read_json(artifact / "data" / "local_sampling_summary.json")
    preflight_payload = _read_json(artifact / "preflight" / "preflight.json")
    text = _readme(summary, sampling, preflight_payload, artifact)
    (artifact / "reports").mkdir(parents=True, exist_ok=True)
    (artifact / "README.md").write_text(text, encoding="utf-8")
    (artifact / "reports" / "analysis.md").write_text(_analysis(summary, artifact), encoding="utf-8")
    (artifact / "reports" / "decision.md").write_text(_decision(summary), encoding="utf-8")


def _seed_line(summary: dict, seed: int) -> dict:
    return next(row for row in summary["per_seed"] if int(row["seed"]) == seed)


def _readme(summary: dict, sampling: dict, preflight_payload: dict, artifact: Path) -> str:
    left = sampling["e413"]
    right = sampling["e415"]
    lines = [
        "# E4.15. Расширение временного покрытия локальной выборки",
        "",
        f"Статус гипотезы: `{summary['status']}`.",
        "",
        summary["reason"],
        "",
        "## 1. Вопрос",
        "",
        "Уменьшает ли расширение времени локальной полосы около интерфейса strong-form невязку слоя 1 в ячейке "
        r"\(|x-0.5|<0.005\), \(t\in[0.001, 0.005)\)"
        ", или ошибка только переезжает в соседние области?",
        "",
        "## 2. Гипотеза E4.14",
        "",
        "E4.14 без переобучения локализовал избыточную невязку seed 5 в первом слое, главным образом в этой ячейке: "
        "RMSE около 14.35 против 3.61 у контроля C на сетке 800×4001, около 68% лишней SSE слоя 1. "
        "Та же ячейка была почти пустой в базовой коллокации и не покрывалась локальной полосой "
        "|x−0.5|<0.005, t∈[1e-4, 1e-3). "
        "Гипотеза E4.15: сдвиг верхней границы времени этой полосы до 5e-3 при неизменном числе точек снижает RMSE ячейки.",
        "",
        "## 3. Что изменено",
        "",
        "Только `t_stop` локальной полосы: 1e-3 → 5e-3. Генератор, seed 0, порядок четырёх блоков `torch.rand`, "
        "пространственные границы и число точек 1024 на слой не менялись. Протокол A, temperature-only. Вариант D не запускался.",
        "",
        "## 4. Что не изменено",
        "",
        "Архитектура 4×64 tanh, инициализация E4.10 B, PDE, k1=1, k2=5, ρ=c=1, граничные и интерфейсные условия, "
        "формулы loss, λ_T, λ_q=0, λ_local, Adam 1500, LBFGS 10, learning rate 6.25e-5, "
        "clip 1, TF32 выключен, базовые точки, оценочные сетки, FD-эталон и правило лучшего checkpoint.",
        "",
        "## 5. Контроль и seed",
        "",
        "Контроль — сохранённые checkpoint E4.13 A для seed 0, 5 и 7. Они не переобучались. "
        "C переоценён тем же кодом для интерфейса, энергии и поля, но не является парным контролем гипотезы.",
        "",
        "Seed 0 исторически пришёл из E4.11/E4.12. Новый прогон E4.15 стартует с E4.10 B заново. "
        "Сравнение парное по seed и по базовым точкам. Оно не является побитовым повторением старой траектории. "
        "Недетерминизм GPU не отделён от фактора: на seed один прогон.",
        "",
        "## 6. Preflight",
        "",
        f"Статус preflight: `{preflight_payload['status']}`. Критических отказов: {len(preflight_payload['critical_failed'])}.",
        "Базовые checksum внутренних точек совпали с `samples.json` и `metrics.json` E4.13. "
        f"Checksum x локальной полосы до и после совпал: `{left['checksums']['x_1']}`. "
        f"Checksum t изменился: `{left['checksums']['t_1']}` → `{right['checksums']['t_1']}`.",
        "",
        f"Точек в слое: {int(left['counts']['layer_1'])} и {int(right['counts']['layer_1'])}. "
        f"t слоя 1: [{_fmt(left['t1_min'])}, {_fmt(left['t1_max'])}] → [{_fmt(right['t1_min'])}, {_fmt(right['t1_max'])}]. "
        f"x слоя 1 остался [{_fmt(left['x1_min'])}, {_fmt(left['x1_max'])}]. "
        f"Средний соседний зазор по t: {_fmt(left['t1_mean_consecutive_gap'])} → {_fmt(right['t1_mean_consecutive_gap'])}. "
        f"По x: {_fmt(left['x1_mean_consecutive_gap'])}.",
        "",
        "Гистограмма t слоя 1 E4.15: " + ", ".join(f"{key}={value}" for key, value in right["time_histogram_layer_1"].items()) + ".",
        "",
        "Локальная потеря — сумма двух средних квадратов невязки. Дополнительного масштаба на размер других групп нет. "
        "λ_local не пересчитывался. Стартовая величина λ L_local на новой полосе другая, потому что другие точки дают другую невязку. "
        "Это записано в preflight и не использовалось для подбора λ.",
        "",
        "## 7. Результаты",
        "",
        _results_tables(summary, artifact),
        "",
        "## 8. Ограничения",
        "",
        "Три seed, один прогон на seed. Доверительный интервал парных разностей при n=3 широкий и не доказывает причинность. "
        "GPU matmul не отделён от эффекта выборки. FD-поле есть только на 800×4001. "
        "Энергия считается на четырёх независимых окнах, окна не складываются. "
        "Абсолютные SSE разных сеток не сравниваются: в ячейках разное число узлов.",
        "",
        "## 9. Ответ",
        "",
        _answer(summary),
        "",
        "Следующий шаг записан в `reports/decision.md`. E4.16 не запускался.",
        "",
    ]
    return "\n".join(lines)


def _results_tables(summary: dict, artifact: Path) -> str:
    lines = [
        "### Целевая RMSE слоя 1",
        "",
        "| seed | 800×4001 E4.13 A | E4.15 | разность | все три сетки лучше |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in summary["per_seed"]:
        cell = row["target"][PRIMARY_GRID]
        lines.append(
            f"| {row['seed']} | {_fmt(cell['e413'])} | {_fmt(cell['e415'])} | {_fmt(cell['difference'])} | {'да' if row['target_improved_all_grids'] else 'нет'} |"
        )
    lines.extend(["", "### Guardrails", "", "| seed | max strong-form ratio | max layer 2 ratio | rel L2 ratio | guardrail |", "|---:|---:|---:|---:|---|"])
    for row in summary["per_seed"]:
        lines.append(
            f"| {row['seed']} | {_fmt(max(row['strong_ratios']))} | {_fmt(max(row['layer2_ratios']))} | {_fmt(row['relative_l2_ratio'])} | {'нарушен' if row['guardrail_fail'] else 'соблюдён'} |"
        )
    lines.extend(["", "### Перенос, слой 1, 800×4001, отношение RMSE E4.15 / E4.13 A", "", "| seed | соседняя полоса | раннее окно | позднее окно | остальной слой |", "|---:|---:|---:|---:|---:|"])
    for row in summary["per_seed"]:
        cells = [row["neighbors"][name]["ratio"] for name in TRANSFER_REGIONS]
        lines.append("| " + str(row["seed"]) + " | " + " | ".join(_fmt(value) for value in cells) + " |")
    lines.extend(
        [
            "",
            "Отношение больше 1 означает рост RMSE относительно E4.13 A того же seed. "
            "Порог 1.10 заранее блокирует статус `hypothesis_supported`. Порог 1.25 хотя бы у двух seed заранее даёт `hypothesis_rejected`.",
            "",
            "Интерфейс, энергия и полные таблицы лежат в `evaluation/`. Парные средние, стандартные отклонения и 95% интервал Стьюдента — в `statistics/paired_summary.csv`.",
            "",
            _narrative_from_files(artifact, summary),
        ]
    )
    return "\n".join(lines)


def _summary_row(summary: dict, metric: str) -> dict:
    return next(row for row in summary["paired"] if row["kind"] == "summary" and row["metric"] == metric)


def _narrative_from_files(artifact: Path, summary: dict | None = None) -> str:
    raw = artifact / "evaluation" / "raw"
    if not (raw / "E4.15_seed_5.json").is_file():
        return ""
    lines = [
        "### Целевая ячейка слоя 1, сетка 800×4001",
        "",
        "RMSE ячеек E4.13 A воспроизведены тем же `scan_models`, что и strong-form E4.13: "
        "3.25161, 14.3487 и 1.34013 у seed 0, 5 и 7. Эти значения совпадают с ячейками E4.14.",
        "",
        "| seed | RMSE | MAE | медиана | p95 | p99 | max | excess SSE / SSE E4.13 A |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        new = _read_json(raw / f"E4.15_seed_{seed}.json")
        old = _read_json(raw / f"E4.13A_seed_{seed}.json")
        dist_new = new["target_distribution"][PRIMARY_GRID]["layer_1"]
        dist_old = old["target_distribution"][PRIMARY_GRID]["layer_1"]
        excess = (dist_new["sse"] - dist_old["sse"]) / dist_old["sse"]
        lines.append(
            "| {seed} | {old_rmse} → {new_rmse} | {old_mae} → {new_mae} | {old_med} → {new_med} | {old_p95} → {new_p95} | {old_p99} → {new_p99} | {old_max} → {new_max} | {excess} |".format(
                seed=seed,
                old_rmse=_fmt(dist_old["rmse"]),
                new_rmse=_fmt(dist_new["rmse"]),
                old_mae=_fmt(dist_old["mae"]),
                new_mae=_fmt(dist_new["mae"]),
                old_med=_fmt(dist_old["median_abs"]),
                new_med=_fmt(dist_new["median_abs"]),
                old_p95=_fmt(dist_old["p95_abs"]),
                new_p95=_fmt(dist_new["p95_abs"]),
                old_p99=_fmt(dist_old["p99_abs"]),
                new_p99=_fmt(dist_new["p99_abs"]),
                old_max=_fmt(dist_old["max_abs"]),
                new_max=_fmt(dist_new["max_abs"]),
                excess=_fmt(excess),
            )
        )
    if summary is not None:
        target = _summary_row(summary, f"region:{PRIMARY_GRID}:layer_1:target:rmse")
        lines.extend(
            [
                "",
                "Парная разность целевой RMSE, E4.15 минус E4.13 A: "
                f"среднее {_fmt(target['difference_mean'])}, стандартное отклонение {_fmt(target['difference_std'])}, "
                f"медиана {_fmt(target['difference_median'])}, минимум {_fmt(target['difference_min'])}, максимум {_fmt(target['difference_max'])}. "
                f"95% интервал Стьюдента при df=2: [{_fmt(target['ci95_low'])}, {_fmt(target['ci95_high'])}]. "
                f"E4.15 лучше у {target['e415_better']} seed, E4.13 A лучше у {target['e413_better']}. "
                "Интервал содержит нуль. При n=3 это не доказательство эффекта.",
                "",
            ]
        )
    lines.extend(["### Поле, слои, стык и энергия", ""])
    for seed in SEEDS:
        new = _read_json(raw / f"E4.15_seed_{seed}.json")
        old = _read_json(raw / f"E4.13A_seed_{seed}.json")
        energy_new = _energy_map(new["energy"])["[0, 0.1]"]
        energy_old = _energy_map(old["energy"])["[0, 0.1]"]
        lines.append(
            f"Seed {seed}. Headline relative L2 {_fmt(old['field_headline']['relative_l2'])} → {_fmt(new['field_headline']['relative_l2'])}. "
            f"Strong-form 800×4001 {_fmt(old['grids'][PRIMARY_GRID]['strong_form_rmse'])} → {_fmt(new['grids'][PRIMARY_GRID]['strong_form_rmse'])}, "
            f"слой 1 {_fmt(old['grids'][PRIMARY_GRID]['layer_1_rmse'])} → {_fmt(new['grids'][PRIMARY_GRID]['layer_1_rmse'])}, "
            f"слой 2 {_fmt(old['grids'][PRIMARY_GRID]['layer_2_rmse'])} → {_fmt(new['grids'][PRIMARY_GRID]['layer_2_rmse'])}. "
            f"max |ΔT| {_fmt(old['interface']['temperature_jump_max'])} → {_fmt(new['interface']['temperature_jump_max'])}, "
            f"RMSE ΔT {_fmt(old['interface']['temperature_jump_rmse'])} → {_fmt(new['interface']['temperature_jump_rmse'])}, "
            f"max |Δq| {_fmt(old['interface']['flux_mismatch_max'])} → {_fmt(new['interface']['flux_mismatch_max'])}, "
            f"RMSE Δq {_fmt(old['interface']['flux_mismatch_rmse'])} → {_fmt(new['interface']['flux_mismatch_rmse'])}. "
            f"На [0, 0.1] |global_raw| {_fmt(abs(energy_old['global_raw']))} → {_fmt(abs(energy_new['global_raw']))}, "
            f"|layer_1_raw| {_fmt(abs(energy_old['layer_1_raw']))} → {_fmt(abs(energy_new['layer_1_raw']))}, "
            f"|layer_2_raw| {_fmt(abs(energy_old['layer_2_raw']))} → {_fmt(abs(energy_new['layer_2_raw']))}, "
            f"identity gap {_fmt(energy_new['identity_gap'])}."
        )
    control = _read_json(raw / "C.json")
    control_energy = _energy_map(control["energy"])["[0, 0.1]"]
    lines.extend(
        [
            "",
            f"C на той же оценке: headline relative L2 {_fmt(control['field_headline']['relative_l2'])}, "
            f"strong-form 800×4001 {_fmt(control['grids'][PRIMARY_GRID]['strong_form_rmse'])}, "
            f"слой 1 {_fmt(control['grids'][PRIMARY_GRID]['layer_1_rmse'])}, "
            f"слой 2 {_fmt(control['grids'][PRIMARY_GRID]['layer_2_rmse'])}, "
            f"max |ΔT| {_fmt(control['interface']['temperature_jump_max'])}, "
            f"RMSE Δq {_fmt(control['interface']['flux_mismatch_rmse'])}, "
            f"|global_raw| {_fmt(abs(control_energy['global_raw']))}, "
            f"|layer_1_raw| {_fmt(abs(control_energy['layer_1_raw']))}.",
            "",
            "Знаковый энергетический остаток не читается как сохранение энергии. Сравниваются модули. "
            "Окна энергии независимы и не складываются. Identity gap порядка 1e-8 показывает, что квадратурное тождество не развалилось, и не означает, что баланс близок к нулю.",
            "",
            "У seed 5 целевая ячейка снизилась на всех трёх сетках, соседняя полоса, раннее окно, позднее окно и остальной слой 1 тоже не выросли. "
            "Ошибка этого seed не переехала в заранее отмеченные соседние области. Ячейка при этом осталась около 11.9 против 3.252 у E4.13 A seed 0 и против 3.606 у C на той же сетке. Проблема не снята.",
            "",
            "У seed 7 RMSE ячейки немного ниже, но максимум |r| в ней вырос с 4.00 до 5.48. Раннее окно |x−0.5|<0.01, t∈[1e-4, 1e-3) выросло в 1.14 раза, headline relative L2 вырос, strong-form на `interface_refined` равен 1.055 от E4.13 A и выходит за порог 1.05.",
            "",
            "У seed 0 ячейка выше на всех трёх сетках. Медиана |r| чуть ниже, а p99 и максимум выросли с 7.51 до 11.17 и с 14.96 до 20.84: добавка снова сидит в хвосте. Strong-form выше примерно в 1.13 раза. Раннее околоинтерфейсное окно выше в 1.21 раза, остальной слой 1 выше в 1.19 раза. Это ухудшение, а не перенос из целевой ячейки в спокойную область.",
        ]
    )
    return "\n".join(lines)


def _answer(summary: dict) -> str:
    status = summary["status"]
    if status == "hypothesis_supported":
        return (
            "Расширение времени локальной полосы снизило целевую невязку слоя 1 на всех трёх seed и на всех трёх сетках. "
            "Guardrails соблюдены, соседние области не показали заранее заданного переноса. "
            "Это поддерживает гипотезу E4.14 как эмпирический эффект выборки, но не выделяет физический механизм."
        )
    if status == "partial_improvement":
        return (
            "Целевая область в части сравнений улучшается, но результат неоднороден по seed, по сетке или по соседним метрикам. "
            "Расширение времени не устраняет проблему слоя 1 целиком и не может считаться подтверждённым механизмом."
        )
    if status == "hypothesis_rejected":
        return (
            "Расширение временного покрытия не устраняет проблему residual слоя 1 около интерфейса. "
            "У seed 5, из-за которого гипотеза и ставилась, целевая RMSE падает с 14.35 до 11.91 на всех трёх сетках, "
            "а соседние области этого seed не забирают ошибку. Ячейка всё равно остаётся около 11.9 против 3.606 у C и 3.252 у E4.13 A seed 0. "
            "У seed 7 снижение ячейки малое и сопровождается ростом раннего окна и нарушением guardrail по relative L2 и strong-form. "
            "У seed 0 ячейка и strong-form становятся хуже. "
            "Парный 95% интервал средней разности целевой RMSE содержит нуль. "
            "По заранее записанному правилу гипотеза отвергается: улучшение не устойчиво по seed и на двух seed нарушены обязательные guardrails. "
            "Это корреляция одного фактора выборки с результатом обучения, а не установленный физический механизм. "
            "Дальше расширять тот же временной интервал без нового основания не следует."
        )
    return "Сопоставимость или полнота данных недостаточны. Гипотеза не подтверждается и не отвергается этим прогоном."


def _analysis(summary: dict, artifact: Path) -> str:
    return "\n".join(
        [
            "# E4.15. Анализ",
            "",
            f"Статус: `{summary['status']}`.",
            "",
            summary["statistical_power"] + ".",
            "",
            _results_tables(summary, artifact),
            "",
            "## Интерпретация",
            "",
            _answer(summary),
            "",
            "Сравнение с E4.13 A парное по seed: одни и те же базовые внутренние точки и один и тот же старт E4.10 B. "
            "Локальная полоса отличается только временным образом одних и тех же единичных чисел. "
            "Seed 0 не является повтором исторической траектории E4.11. "
            "Один прогон на seed не отделяет эффект полосы от недетерминизма GPU.",
            "",
            "Улучшение интерфейсного скачка температуры само по себе не считается улучшением решения. "
            "Знаковый энергетический остаток не читается как сохранение энергии: в отчёте сравниваются модули `global_raw` и `layer_1_raw`. "
            "Окна энергии независимы и не суммируются.",
            "",
        ]
    )


def _decision(summary: dict) -> str:
    status = summary["status"]
    if status == "hypothesis_supported":
        nxt = (
            "Гипотеза поддержана на трёх seed. Это ещё не основание считать протокол A стабильным: n=3 и один прогон на seed. "
            "Следующий опыт — тот же фактор на расширенном наборе seed, без смены λ, архитектуры и ширины полосы. "
            "К нелинейным k(T) переходить рано."
        )
    elif status == "partial_improvement":
        nxt = (
            "Улучшение частичное. Один следующий фактор выбирается по доминирующему ограничению, без одновременной смены нескольких. "
            "Если ограничение — неоднородность seed, следующий шаг есть повтор того же протокола на seed 3, 4 и 6. "
            "Если ограничение — рост соседней пространственной полосы при улучшении целевой ячейки, следующий фактор есть ширина полосы "
            "при зафиксированном времени E4.15 и том же числе точек. Новый временной потолок без отдельного основания не ставить. "
            "К нелинейным k(T) не переходить."
        )
    elif status == "hypothesis_rejected":
        nxt = (
            "Гипотеза отвергнута. Не продолжать расширять временной диапазон локальной полосы: у seed 5 ячейка снизилась, но осталась порядка 12, "
            "а у seed 0 и 7 обязательные guardrails нарушены. Повторять тот же сдвиг t_stop или поднимать потолок ещё выше без новой диагностики не нужно. "
            "Не менять λ и архитектуру задним числом на этих трёх seed. "
            "Следующее основание должно объяснять, почему хвост слоя 1 в |x−0.5|<0.005 и t∈[0.001, 0.005) сохраняется даже после покрытия этого окна локальными точками. "
            "К нелинейным k(T) не переходить, пока линейный baseline не стал устойчивым."
        )
    else:
        nxt = (
            "Результат неубедительный. Нужны сопоставимые оценки на тех же сетках и проверка, что базовые точки и FD совпали. "
            "Новый фактор не выбирать, пока воспроизведение E4.13 A этим кодом не сойдётся."
        )
    return "\n".join(
        [
            "# E4.15. Решение",
            "",
            f"Статус: `{status}`.",
            "",
            summary["reason"],
            "",
            nxt,
            "",
            "E4.16 автоматически не запускался.",
            "",
        ]
    )


if __name__ == "__main__":
    main()
