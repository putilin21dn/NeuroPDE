"""E4.20. Где осталась невязка seed 4 и где у seed 2 выросло поле.

Обучения нет. Веса, точки и checkpoint E4.19 не меняются.
Seed 7 читается из уже посчитанных массивов E4.18.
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
    _residual_block,
    interface_coupling,
    mean_layer_rmse,
    uniform_times,
)
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair
from thermal_protection.experiments.exp4_15_local_time import _pair_fingerprint
from thermal_protection.experiments.exp4_18_local_weight_diagnostic import (
    BANDS,
    WINDOWS,
    _breakdown,
    _materials,
    _predict_field,
    _stats,
    _target_block,
    _target_record,
)
from thermal_protection.experiments.exp4_9_residual_localization import _load_reference
from thermal_protection.physics.multilayer import TwoLayerTransient

SEEDS = (2, 3, 4)
LEVELS = ("old", "new")
FOCUS = (2, 4)
CONTRAST = (3, 4, 7)
PRIMARY_QUESTION_SEED = 4
FIELD_SEED = 2
TARGET_TOL = 1e-4
STRONG_TOL = 1e-4
FIELD_TOL = 1e-5
MOVE_FRACTION = 0.25
BULK_MEDIAN = 0.95


def _artifact() -> Path:
    return Path(__file__).resolve().parent / "E4.20"


def _e419() -> Path:
    return Path(__file__).resolve().parent / "E4.19"


def _e418() -> Path:
    return Path(__file__).resolve().parent / "E4.18"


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


def _rule() -> dict:
    return {
        "training": False,
        "seeds_recomputed": list(SEEDS),
        "seed7_source": "experiments/E4.18 arrays and tables, no new residual",
        "leftover_cell": "ячейка слоя 1 с наибольшей SSE среди X1..X5 и W1..W5 на новом весе",
        "redistribution_inside": "SSE ячейки X1×W3 снизилась, а сумма положительных ΔSSE остальных ячеек слоя 1 меньше 0.25 этой убыли",
        "redistribution_moved_out": "сумма положительных ΔSSE остальных ячеек не меньше убыли X1×W3",
        "redistribution_partial": "убыль X1×W3 есть, но положительный перенос в остальные ячейки между этими двумя порогами",
        "move_fraction": MOVE_FRACTION,
        "bulk_reduction": "доля узлов с упавшим |r| не меньше 0.5, отношение медиан меньше 0.95 и winsor RMSE тоже ниже",
        "tail_only": "RMSE ячейки ниже, а медиана и winsor RMSE не ниже 0.95 от старого веса",
        "field_payment": "вклад в ||T-T_fd||^2 на полной сетке 800×4001. Победитель раздела — область с наибольшей положительной ΔSSE. Разделы: слой; окна времени внутри слоя 1 и внутри слоя 2; полосы X1..X5 внутри слоя 1 и W3",
        "headline_relative_l2": "не пересчитывается, берётся из E4.19. Разложение SSE — полная сетка, не прореженный headline",
        "locked_before_evaluation": True,
    }


def _checkpoint(seed: int, level: str) -> Path:
    return _e419() / "seeds" / f"seed_{seed}" / level / "checkpoint.pt"


def _published(seed: int, level: str) -> dict:
    return _read_json(_e419() / "evaluation" / f"seed_{seed}_{level}.json")


def preflight() -> bool:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    problem = TwoLayerTransient()
    reference = _load_reference(problem)
    add("fd_800", reference.temperature.shape == (4001, 800), str(reference.temperature.shape))
    for seed in SEEDS:
        for level in LEVELS:
            path = _checkpoint(seed, level)
            train = _read_json(path.parent / "train.json")
            state = torch.load(path, map_location="cpu", weights_only=False)
            fingerprint = _pair_fingerprint(*_fresh_pair(problem, torch.device("cpu"), state))
            published = _published(seed, level)
            add(
                f"seed_{seed}_{level}_best",
                path.is_file() and fingerprint == train["final_fingerprint"] == published["fingerprint"],
                fingerprint[:16],
            )
            add(f"seed_{seed}_{level}_target_count", int(published["target_count"]) == 640 and int(published["early_count"]) == 144, "640 и 144")
    seed7_old = _e418() / "evaluation" / "arrays" / "residual_E4.15_seed_7.npz"
    seed7_new = _e418() / "evaluation" / "arrays" / "residual_E4.17_seed_7.npz"
    add("seed7_arrays", seed7_old.is_file() and seed7_new.is_file(), "E4.18 residual npz")
    failed = [item["name"] for item in checks if not item["passed"]]
    _write_json(_artifact() / "config" / "experiment_config.json", {"experiment": "E4.20", "rule": _rule(), "move_fraction": MOVE_FRACTION, "bulk_median": BULK_MEDIAN})
    _write_json(_artifact() / "preflight" / "preflight.json", {"status": "pass" if not failed else "fail", "failed": failed, "checks": checks})
    print(f"preflight {'pass' if not failed else 'fail'}", flush=True)
    return not failed


def _require_preflight() -> None:
    if _read_json(_artifact() / "preflight" / "preflight.json")["status"] != "pass":
        raise RuntimeError("preflight не пройден")


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.16g}" if isinstance(value, float) else value for key, value in row.items()})


def evaluate(force: bool) -> None:
    _require_preflight()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA нужна для той же невязки, что в E4.19")
    problem = TwoLayerTransient()
    device = torch.device("cuda")
    reference = _load_reference(problem)
    materials = _materials(problem)
    x800 = reference.x
    t800 = reference.t
    x1 = x800[x800 < problem.interface]
    x2 = x800[x800 > problem.interface]
    array_dir = _artifact() / "evaluation" / "arrays"
    array_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for level in LEVELS:
            destination = _artifact() / "evaluation" / f"seed_{seed}_{level}.json"
            if destination.is_file() and not force:
                print(f"оценка seed {seed} {level} уже есть", flush=True)
                continue
            path = _checkpoint(seed, level)
            sha_before = _sha256(path)
            published = _published(seed, level)
            model_1, model_2 = _fresh_pair(problem, device, torch.load(path, map_location="cpu", weights_only=False))
            model_1.eval()
            model_2.eval()
            if _pair_fingerprint(model_1, model_2) != published["fingerprint"]:
                raise RuntimeError(f"seed {seed} {level}: не best checkpoint")
            residual_1 = _residual_block(model_1, materials[0], x1, t800, device, 65536)
            residual_2 = _residual_block(model_2, materials[1], x2, t800, device, 65536)
            temporal_1, spatial_1, crossed_1 = _breakdown(residual_1, x1, t800, problem.interface, "layer_1")
            temporal_2, spatial_2, crossed_2 = _breakdown(residual_2, x2, t800, problem.interface, "layer_2")
            target = _target_record(residual_1, x1, t800, problem.interface)
            strong = mean_layer_rmse(_stats(residual_1)["rmse"], _stats(residual_2)["rmse"])
            target_gap = abs(target["rmse"] - float(published["target_rmse"]))
            strong_gap = abs(strong - float(published["strong_form_rmse"]))
            if target_gap > TARGET_TOL or strong_gap > STRONG_TOL:
                raise RuntimeError(f"seed {seed} {level}: зазор target {target_gap:.3e}, strong {strong_gap:.3e}")
            predicted = np.empty_like(reference.temperature)
            predicted[:, x800 < problem.interface] = _predict_field(model_1, x1, t800, device)
            predicted[:, x800 > problem.interface] = _predict_field(model_2, x2, t800, device)
            error = predicted - reference.temperature
            domain = field_metrics(predicted, reference.temperature)
            field_gap = abs(domain.relative_l2 - float(published["relative_l2"]))
            coupling = interface_coupling(model_1, model_2, problem, uniform_times(8001, problem.t_min, problem.t_final), device)
            if _sha256(path) != sha_before:
                raise RuntimeError(f"seed {seed} {level}: checkpoint изменился")
            if _pair_fingerprint(model_1, model_2) != published["fingerprint"]:
                raise RuntimeError(f"seed {seed} {level}: оценка изменила веса")
            np.savez_compressed(
                array_dir / f"residual_seed_{seed}_{level}.npz",
                x1=x1,
                x2=x2,
                t=t800,
                residual_1=residual_1.astype(np.float32),
                residual_2=residual_2.astype(np.float32),
            )
            regions = _temperature_regions(error, x800, t800, problem.interface)
            payload = {
                "seed": seed,
                "level": level,
                "fingerprint": published["fingerprint"],
                "checkpoint_sha256": sha_before,
                "target_gap": target_gap,
                "strong_gap": strong_gap,
                "full_grid_relative_l2": domain.relative_l2,
                "full_grid_relative_l2_gap_vs_headline": field_gap,
                "headline_relative_l2": float(published["relative_l2"]),
                "temperature_sse": float(np.square(error).sum()),
                "target": target,
                "strong_form_rmse": strong,
                "temporal": temporal_1 + temporal_2,
                "spatial": spatial_1 + spatial_2,
                "spatial_temporal": crossed_1 + crossed_2,
                "temperature_regions": regions,
                "interface": {key: float(coupling["summary"][key]) for key in ("temperature_jump_rmse", "temperature_jump_max", "temperature_jump_mean_abs", "flux_mismatch_rmse", "flux_mismatch_max", "flux_mismatch_mean_abs")},
            }
            _write_json(destination, payload)
            print(
                f"seed {seed} {level}: target {target['rmse']:.6g}, зазор {target_gap:.3e}, full L2 {domain.relative_l2:.6g}, headline {published['relative_l2']:.6g}",
                flush=True,
            )
            del model_1, model_2, residual_1, residual_2, predicted, error
            torch.cuda.empty_cache()


def _temperature_regions(error: np.ndarray, x: np.ndarray, t: np.ndarray, interface: float) -> list[dict]:
    from thermal_protection.evaluation.residual_localization import distance_bin_index, time_bin_index

    time_ids = time_bin_index(t)
    distance_ids = distance_bin_index(np.abs(x - interface))
    rows = []

    def add(partition: str, name: str, time_mask: np.ndarray, space_mask: np.ndarray) -> None:
        block = error[np.ix_(time_mask, space_mask)]
        flat = block.ravel()
        sse = float(np.dot(flat, flat))
        rows.append(
            {
                "partition": partition,
                "name": name,
                "count": int(flat.size),
                "sse": sse,
                "rmse": float(math.sqrt(np.mean(np.square(flat)))) if flat.size else math.nan,
            }
        )

    layer_1 = x < interface
    layer_2 = x > interface
    add("layer", "layer_1", np.ones(t.size, dtype=bool), layer_1)
    add("layer", "layer_2", np.ones(t.size, dtype=bool), layer_2)
    for name, bins, _label in WINDOWS:
        mask = np.isin(time_ids, bins)
        add("layer_1_time", name, mask, layer_1)
        add("layer_2_time", name, mask, layer_2)
    w3 = time_ids == 2
    for name, bins, _label in BANDS:
        add("layer_1_W3_band", name, w3, layer_1 & np.isin(distance_ids, bins))
    add("marker", "X1_W2", time_ids == 1, layer_1 & (distance_ids == 0))
    add("marker", "X1_W3", w3, layer_1 & (distance_ids == 0))
    return rows


def _cell(run: dict, window: str, band: str, layer: str = "layer_1") -> dict:
    for row in run["spatial_temporal"]:
        if row["layer"] == layer and row["window"] == window and row["band"] == band:
            return row
    raise KeyError((layer, window, band))


def _region(run: dict, partition: str, name: str) -> dict:
    for row in run["temperature_regions"]:
        if row["partition"] == partition and row["name"] == name:
            return row
    raise KeyError((partition, name))


def _pointwise(seed: int, level_old: str, level_new: str, directory: Path) -> dict:
    old = np.load(directory / f"residual_seed_{seed}_{level_old}.npz")
    new = np.load(directory / f"residual_seed_{seed}_{level_new}.npz")
    block_old, _, _ = _target_block(old["residual_1"].astype(np.float64), old["x1"], old["t"], 0.5)
    block_new, _, _ = _target_block(new["residual_1"].astype(np.float64), new["x1"], new["t"], 0.5)
    stats_old = _stats(block_old)
    stats_new = _stats(block_new)
    return {
        "fraction_abs_decreased": float(np.mean(np.abs(block_new) < np.abs(block_old))),
        "fraction_abs_increased": float(np.mean(np.abs(block_new) > np.abs(block_old))),
        "pearson_signed": float(np.corrcoef(block_old.ravel(), block_new.ravel())[0, 1]),
        "rmse_ratio": stats_new["rmse"] / stats_old["rmse"],
        "median_ratio": stats_new["median_abs"] / stats_old["median_abs"],
        "p99_ratio": stats_new["p99"] / stats_old["p99"],
        "max_ratio": stats_new["max_abs"] / stats_old["max_abs"],
        "winsor_ratio": stats_new["winsor_rmse_drop_top_1pct"] / stats_old["winsor_rmse_drop_top_1pct"],
        "sse_share_top_1pct_old": stats_old["sse_share_top_1pct"],
        "sse_share_top_1pct_new": stats_new["sse_share_top_1pct"],
        "sse_old": stats_old["sse"],
        "sse_new": stats_new["sse"],
    }


def _redistribution(old: dict, new: dict) -> dict:
    rows = []
    positive_elsewhere = 0.0
    for window, _bins, _label in WINDOWS:
        for band, _bbins, _blabel in BANDS:
            before = _cell(old, window, band)
            after = _cell(new, window, band)
            delta = float(after["sse"]) - float(before["sse"])
            row = {"window": window, "band": band, "sse_old": float(before["sse"]), "sse_new": float(after["sse"]), "delta_sse": delta, "rmse_old": float(before["rmse"]), "rmse_new": float(after["rmse"])}
            rows.append(row)
            if not (window == "W3" and band == "X1") and delta > 0.0:
                positive_elsewhere += delta
    target = next(row for row in rows if row["window"] == "W3" and row["band"] == "X1")
    drop = -target["delta_sse"]
    leftover = max(rows, key=lambda row: row["sse_new"])
    if drop <= 0.0:
        label = "cell_not_lower"
    elif positive_elsewhere < MOVE_FRACTION * drop:
        label = "inside"
    elif positive_elsewhere >= drop:
        label = "moved_out"
    else:
        label = "partial"
    return {
        "label": label,
        "target_delta_sse": target["delta_sse"],
        "target_drop": drop,
        "positive_elsewhere": positive_elsewhere,
        "elsewhere_over_drop": positive_elsewhere / drop if drop > 0.0 else math.nan,
        "leftover_window": leftover["window"],
        "leftover_band": leftover["band"],
        "leftover_sse": leftover["sse_new"],
        "cells": rows,
    }


def _distribution_label(point: dict) -> str:
    if point["rmse_ratio"] > 1.0:
        return "rose"
    bulk = point["fraction_abs_decreased"] >= 0.5 and point["median_ratio"] < BULK_MEDIAN and point["winsor_ratio"] < 1.0
    tail = point["median_ratio"] >= BULK_MEDIAN and point["winsor_ratio"] >= BULK_MEDIAN
    if bulk:
        return "bulk_reduction"
    if tail:
        return "tail_only"
    return "mixed"


def _payment(old: dict, new: dict, partition: str) -> dict:
    rows = []
    for name, _bins, _label in (WINDOWS if partition.endswith("time") or partition.endswith("band") else ()):
        pass
    names = []
    if partition == "layer":
        names = ["layer_1", "layer_2"]
    elif partition in {"layer_1_time", "layer_2_time"}:
        names = [item[0] for item in WINDOWS]
    elif partition == "layer_1_W3_band":
        names = [item[0] for item in BANDS]
    for name in names:
        before = _region(old, partition, name)
        after = _region(new, partition, name)
        rows.append(
            {
                "name": name,
                "sse_old": float(before["sse"]),
                "sse_new": float(after["sse"]),
                "delta_sse": float(after["sse"]) - float(before["sse"]),
                "rmse_old": float(before["rmse"]),
                "rmse_new": float(after["rmse"]),
                "count": int(before["count"]),
            }
        )
    positive = [row for row in rows if row["delta_sse"] > 0.0]
    winner = max(positive, key=lambda row: row["delta_sse"]) if positive else None
    return {"winner": None if winner is None else winner["name"], "winner_delta_sse": 0.0 if winner is None else winner["delta_sse"], "rows": rows}


def _seed7_pointwise() -> dict:
    directory = _e418() / "evaluation" / "arrays"
    old = np.load(directory / "residual_E4.15_seed_7.npz")
    new = np.load(directory / "residual_E4.17_seed_7.npz")
    block_old, _, _ = _target_block(old["residual_1"].astype(np.float64), old["x1"], old["t"], 0.5)
    block_new, _, _ = _target_block(new["residual_1"].astype(np.float64), new["x1"], new["t"], 0.5)
    stats_old = _stats(block_old)
    stats_new = _stats(block_new)
    return {
        "fraction_abs_decreased": float(np.mean(np.abs(block_new) < np.abs(block_old))),
        "fraction_abs_increased": float(np.mean(np.abs(block_new) > np.abs(block_old))),
        "rmse_ratio": stats_new["rmse"] / stats_old["rmse"],
        "median_ratio": stats_new["median_abs"] / stats_old["median_abs"],
        "winsor_ratio": stats_new["winsor_rmse_drop_top_1pct"] / stats_old["winsor_rmse_drop_top_1pct"],
        "sse_old": stats_old["sse"],
        "sse_new": stats_new["sse"],
        "source": "E4.18 float32 residual arrays",
    }


def classify() -> dict:
    _require_preflight()
    runs = {(seed, level): _read_json(_artifact() / "evaluation" / f"seed_{seed}_{level}.json") for seed in SEEDS for level in LEVELS}
    array_dir = _artifact() / "evaluation" / "arrays"
    points = {seed: _pointwise(seed, "old", "new", array_dir) for seed in SEEDS}
    moves = {seed: _redistribution(runs[(seed, "old")], runs[(seed, "new")]) for seed in SEEDS}
    seed4_point = points[4]
    seed4_move = moves[4]
    seed4 = {
        "distribution": _distribution_label(seed4_point),
        "redistribution": seed4_move["label"],
        "leftover": f"{seed4_move['leftover_band']}×{seed4_move['leftover_window']}",
        "elsewhere_over_drop": seed4_move["elsewhere_over_drop"],
        "target_delta_sse": seed4_move["target_delta_sse"],
        "positive_elsewhere": seed4_move["positive_elsewhere"],
        **seed4_point,
    }
    payments = {
        "layer": _payment(runs[(2, "old")], runs[(2, "new")], "layer"),
        "layer_1_time": _payment(runs[(2, "old")], runs[(2, "new")], "layer_1_time"),
        "layer_2_time": _payment(runs[(2, "old")], runs[(2, "new")], "layer_2_time"),
        "layer_1_W3_band": _payment(runs[(2, "old")], runs[(2, "new")], "layer_1_W3_band"),
    }
    marker_old = _region(runs[(2, "old")], "marker", "X1_W3")
    marker_new = _region(runs[(2, "new")], "marker", "X1_W3")
    seed2 = {
        "headline_relative_l2_ratio": runs[(2, "new")]["headline_relative_l2"] / runs[(2, "old")]["headline_relative_l2"],
        "full_grid_relative_l2_old": runs[(2, "old")]["full_grid_relative_l2"],
        "full_grid_relative_l2_new": runs[(2, "new")]["full_grid_relative_l2"],
        "full_grid_relative_l2_ratio": runs[(2, "new")]["full_grid_relative_l2"] / runs[(2, "old")]["full_grid_relative_l2"],
        "temperature_sse_old": runs[(2, "old")]["temperature_sse"],
        "temperature_sse_new": runs[(2, "new")]["temperature_sse"],
        "temperature_sse_delta": runs[(2, "new")]["temperature_sse"] - runs[(2, "old")]["temperature_sse"],
        "target_temperature_sse_delta": float(marker_new["sse"]) - float(marker_old["sse"]),
        "target_temperature_rmse_old": float(marker_old["rmse"]),
        "target_temperature_rmse_new": float(marker_new["rmse"]),
        "interface_temperature_rmse_ratio": runs[(2, "new")]["interface"]["temperature_jump_rmse"] / runs[(2, "old")]["interface"]["temperature_jump_rmse"],
        "interface_flux_rmse_ratio": runs[(2, "new")]["interface"]["flux_mismatch_rmse"] / runs[(2, "old")]["interface"]["flux_mismatch_rmse"],
        "payments": {key: {"winner": value["winner"], "winner_delta_sse": value["winner_delta_sse"], "rows": value["rows"]} for key, value in payments.items()},
    }
    contrast = []
    for seed in (3, 4):
        contrast.append({"seed": seed, "distribution": _distribution_label(points[seed]), "redistribution": moves[seed]["label"], "leftover": f"{moves[seed]['leftover_band']}×{moves[seed]['leftover_window']}", **points[seed]})
    contrast.append({"seed": 7, "distribution": _distribution_label(_seed7_pointwise()), "redistribution": "not_recomputed", "leftover": "from_E4.18", **_seed7_pointwise()})
    payload = {"rule": _rule(), "seed4": seed4, "seed2": seed2, "moves": {str(seed): {key: value for key, value in moves[seed].items() if key != "cells"} for seed in SEEDS}, "contrast": contrast}
    _write_json(_artifact() / "statistics" / "classification.json", payload)
    cell_rows = []
    for seed in SEEDS:
        for row in moves[seed]["cells"]:
            cell_rows.append({"seed": seed, **row})
    _csv(_artifact() / "evaluation" / "residual_cells.csv", cell_rows)
    temp_rows = []
    for seed in FOCUS:
        for level in LEVELS:
            for row in runs[(seed, level)]["temperature_regions"]:
                temp_rows.append({"seed": seed, "level": level, **row})
    _csv(_artifact() / "evaluation" / "temperature_regions.csv", temp_rows)
    _plots(runs, moves, points)
    print(
        f"seed 4: остаток {seed4['leftover']}, перенос {seed4['redistribution']}, распределение {seed4['distribution']}, "
        f"доля убыли снаружи {seed4['elsewhere_over_drop']:.3f}",
        flush=True,
    )
    print(
        f"seed 2: headline L2 {seed2['headline_relative_l2_ratio']:.3f}, полная сетка {seed2['full_grid_relative_l2_ratio']:.3f}, "
        f"плата слоя {payments['layer']['winner']}, окно слоя 1 {payments['layer_1_time']['winner']}, полоса W3 {payments['layer_1_W3_band']['winner']}",
        flush=True,
    )
    return payload


def _plots(runs: dict, moves: dict, points: dict) -> None:
    import matplotlib.pyplot as plt

    directory = _artifact() / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    _style()
    figure, axis = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    for level, style in (("old", "-"), ("new", "--")):
        data = np.load(_artifact() / "evaluation" / "arrays" / f"residual_seed_4_{level}.npz")
        from thermal_protection.evaluation.residual_localization import time_bin_index

        mask = time_bin_index(data["t"]) == 2
        residual = data["residual_1"].astype(np.float64)[mask]
        distance = np.abs(data["x1"] - 0.5)
        order = np.argsort(distance)
        rmse = np.sqrt(np.mean(np.square(residual), axis=0))
        axis.plot(distance[order], rmse[order], style, label="старый λ" if level == "old" else "новый λ")
    for edge in (0.005, 0.01, 0.02, 0.05):
        axis.axvline(edge, color="0.5", linewidth=0.6, linestyle=":")
    axis.set_xlabel("|x − 0.5|")
    axis.set_ylabel("RMSE слоя 1 в W3")
    axis.legend()
    axis.set_title("Seed 4. Вертикали — границы X1…X4.")
    figure.savefig(directory / "seed4_rmse_vs_distance_W3.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
    for level, label in (("old", "старый λ"), ("new", "новый λ")):
        data = np.load(_artifact() / "evaluation" / "arrays" / f"residual_seed_4_{level}.npz")
        block, _, _ = _target_block(data["residual_1"].astype(np.float64), data["x1"], data["t"], 0.5)
        order = np.sort(np.abs(block).ravel())
        axis.plot(order, np.arange(1, order.size + 1) / order.size, label=label)
    axis.set_xscale("log")
    axis.set_xlabel("|r|")
    axis.set_ylabel("ECDF")
    axis.legend()
    axis.set_title("Seed 4, ячейка X1×W3")
    figure.savefig(directory / "seed4_target_ecdf.png")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    for axis, partition, title in (
        (axes[0], "layer_1_time", "Слой 1"),
        (axes[1], "layer_2_time", "Слой 2"),
    ):
        rows = _payment(runs[(2, "old")], runs[(2, "new")], partition)["rows"]
        names = [row["name"] for row in rows]
        delta = [row["delta_sse"] for row in rows]
        colors = ["#d95f02" if value > 0.0 else "#7570b3" for value in delta]
        axis.bar(names, delta, color=colors)
        axis.axhline(0.0, color="0.3", linewidth=0.6)
        axis.set_title(title)
        axis.set_ylabel("ΔSSE температуры")
    figure.suptitle("Seed 2. Прирост суммы квадратов ошибки температуры, новый вес минус старый.")
    figure.savefig(directory / "seed2_temperature_sse_by_window.png")
    plt.close(figure)
    del points


def _style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "axes.unicode_minus": False})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="E4.20, диагностика остатка без обучения")
    parser.add_argument("--phase", default="all", choices=("all", "preflight", "evaluate", "classify"))
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase in {"all", "preflight"}:
        if not preflight():
            raise SystemExit(1)
    if arguments.phase in {"all", "evaluate"}:
        evaluate(arguments.force)
    if arguments.phase in {"all", "classify"}:
        classify()


if __name__ == "__main__":
    main()
