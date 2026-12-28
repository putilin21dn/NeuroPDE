"""Инвентаризация, коллокация и истории E4.14. Новые точки не генерируются."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from e414_common import (
    BATCH_FIELDS,
    DIAG,
    E410,
    E410_CHECKPOINT,
    E411,
    E412,
    E413,
    E48,
    FD_PATH,
    IMPORTED_SEEDS,
    INTERFACE,
    OUT,
    ROOT,
    SEEDS,
    T_FINAL,
    apply_style,
    collocation_path,
    ensure_dirs,
    file_sha256,
    read_json,
    save_figure,
    seed_color,
    tensor_hash,
    write_csv,
    write_json,
)
from thermal_protection.training.local_physics import state_fingerprint

X_BINS = 10
T_BINS = 10
NEAR_BANDS = (0.005, 0.02, 0.05)
TIME_WINDOWS = (
    ("[0, 0.001)", 0.0, 0.001, False),
    ("[0.001, 0.01)", 0.001, 0.01, False),
    ("[0.01, 0.1)", 0.01, 0.1, False),
)


def run_cpu() -> None:
    ensure_dirs()
    apply_style()
    inventory = _inventory()
    write_csv(OUT / "artifacts_inventory.csv", inventory)
    points = _points()
    write_csv(DIAG / "collocation_summary.csv", points["summary"])
    write_csv(DIAG / "collocation_cells.csv", points["cells"])
    write_json(DIAG / "collocation_rules.json", points["rules"])
    _plot_points(points)
    write_csv(DIAG / "collocation_joint_windows.csv", _joint_windows(points["loaded"]))
    history = _history()
    write_csv(DIAG / "history_summary.csv", history["summary"])
    write_csv(DIAG / "history_long.csv", history["long"])
    write_csv(DIAG / "opening_loss.csv", history["opening"])
    write_csv(DIAG / "history_seed5_separation.csv", history["separation"])
    write_json(DIAG / "history_gaps.json", history["gaps"])
    _plot_history(history)
    published = _published_reference()
    write_csv(DIAG / "published_e413_reference.csv", published)
    print(f"CPU-диагностика записана в {OUT}", flush=True)


def _inventory() -> list[dict]:
    rows: list[dict] = []

    def add(path: Path, kind: str, experiment: str, variant: str, seed: str, note: str) -> None:
        rows.append(
            {
                "path": str(path),
                "kind": kind,
                "experiment": experiment,
                "variant": variant,
                "seed": seed,
                "exists": int(path.is_file()),
                "bytes": path.stat().st_size if path.is_file() else 0,
                "note": note,
            }
        )

    add(E413 / "README.md", "readme", "E4.13", "", "", "отчёт эксперимента")
    add(E413 / "audit.md", "audit", "E4.13", "", "", "аудит чисел")
    add(E413 / "audit_changes.md", "audit", "E4.13", "", "", "правки аудита")
    add(E413 / "metrics.csv", "metrics", "E4.13", "", "", "сводная таблица, только чтение")
    add(E413 / "paired_differences.csv", "paired", "E4.13", "", "", "парные разности, только чтение")
    add(E413 / "summary.json", "summary", "E4.13", "", "", "решение E4.13")
    add(E413 / "samples.json", "samples", "E4.13", "", "", "хеши коллокации")
    add(E413 / "config.json", "config", "E4.13", "", "", "коэффициенты и seed")
    add(FD_PATH, "fd_reference", "E4", "", "", "эталон 800 x 4001")
    add(E410_CHECKPOINT, "checkpoint", "E4.10", "B", "", "стартовые веса")
    add(E48 / "collocation.pt", "collocation", "E4.8", "seed0", "0", "исходная выборка seed 0")
    for name, path in (
        ("exp4_13_extended_robustness.py", ROOT / "experiments" / "exp4_13_extended_robustness.py"),
        ("residual_localization.py", ROOT / "evaluation" / "residual_localization.py"),
        ("interface_robustness.py", ROOT / "evaluation" / "interface_robustness.py"),
        ("transient_two_layer.py", ROOT / "losses" / "transient_two_layer.py"),
        ("conservative.py", ROOT / "losses" / "conservative.py"),
        ("collocation_transient.py", ROOT / "collocation" / "transient_two_layer.py"),
        ("local_band.py", ROOT / "collocation" / "local_band.py"),
        ("interface_times.py", ROOT / "collocation" / "interface_times.py"),
    ):
        add(path, "script", "code", "", "", name)

    identity: list[dict] = []
    control_fp = _fingerprint(E413 / "control" / "checkpoint.pt")
    e410_fp = _fingerprint(E410_CHECKPOINT)
    e412_control = E412 / "control" / "checkpoint.pt"
    identity.append(_identity_row("C", E413 / "control" / "checkpoint.pt", control_fp, e410_fp, "E4.10 B"))
    if e412_control.is_file():
        identity.append(
            {
                "tag": "E4.12 control",
                "path": str(e412_control),
                "fingerprint": _fingerprint(e412_control),
                "expected_fingerprint": e410_fp,
                "fingerprint_match": int(_fingerprint(e412_control) == e410_fp),
                "sha256": file_sha256(e412_control),
                "sha256_matches_e410": int(file_sha256(e412_control) == file_sha256(E410_CHECKPOINT)),
                "note": "копия контроля в E4.12",
            }
        )
    samples = read_json(E413 / "samples.json")["per_seed"]
    for variant, letter in (("temperature", "A"), ("both", "D")):
        for seed in SEEDS:
            directory = E413 / variant / f"seed_{seed}"
            add(directory / "checkpoint.pt", "checkpoint", "E4.13", letter, str(seed), "оцениваемый checkpoint")
            add(directory / "history.npz", "history", "E4.13", letter, str(seed), "история Adam и LBFGS")
            add(directory / "train.json", "train", "E4.13", letter, str(seed), "fingerprint и checksum точек")
            add(directory / "metrics.json", "metrics", "E4.13", letter, str(seed), "метрики E4.13, только чтение")
            add(directory / "config.json", "config", "E4.13", letter, str(seed), "коэффициенты варианта")
            train = read_json(directory / "train.json")
            got = _fingerprint(directory / "checkpoint.pt")
            row = _identity_row(f"{letter}{seed}", directory / "checkpoint.pt", got, train["final_fingerprint"], "train.json final_fingerprint")
            row["start_fingerprint_match"] = int(train["start_fingerprint"] == e410_fp)
            row["provenance"] = "imported_e412" if seed in IMPORTED_SEEDS else "trained_e413"
            if seed in IMPORTED_SEEDS:
                source = E412 / variant / f"seed_{seed}" / "checkpoint.pt"
                row["sha256_matches_e412"] = int(source.is_file() and file_sha256(source) == row["sha256"])
            else:
                row["sha256_matches_e412"] = ""
            checksums = train["checksums"]
            published = samples[str(seed)]
            row["collocation_checksum_match"] = int(all(checksums[key] == published[key] for key in ("base_x", "base_t", "base_x_2", "base_t_2", "local_x", "interface_t", "interface_x")))
            identity.append(row)
            point_path = collocation_path(seed)
            note = "файл E4.12, seed импортирован" if seed in IMPORTED_SEEDS else "файл E4.13"
            add(point_path, "collocation", "E4.12" if seed in IMPORTED_SEEDS else "E4.13", "A=D", str(seed), note)
    add(E413 / "points" / "interface.pt", "interface_points", "E4.13", "frozen", "", "копия сетки E4.11")
    add(E413 / "points" / "local_target.pt", "local_points", "E4.13", "frozen", "", "копия локальной полосы E4.10")
    add(E411 / "points_interface.pt", "interface_points", "E4.11", "frozen", "", "источник интерфейсной сетки")
    add(E410 / "points_target.pt", "local_points", "E4.10", "frozen", "", "источник локальной полосы")
    for seed in IMPORTED_SEEDS:
        e413_point = E413 / "points" / f"seed_{seed}" / "collocation.pt"
        add(e413_point, "collocation", "E4.13", "A=D", str(seed), "в каталоге E4.13 этого файла нет: точки лежат в E4.12")
    write_csv(DIAG / "checkpoint_identity.csv", identity)
    return rows


def _fingerprint(path: Path) -> str:
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state_fingerprint(state["model_layer_1"]) + ":" + state_fingerprint(state["model_layer_2"])


def _identity_row(tag: str, path: Path, got: str, expected: str, note: str) -> dict:
    return {
        "tag": tag,
        "path": str(path),
        "fingerprint": got,
        "expected_fingerprint": expected,
        "fingerprint_match": int(got == expected),
        "sha256": file_sha256(path),
        "note": note,
    }


def _points() -> dict:
    samples = read_json(E413 / "samples.json")["per_seed"]
    loaded = {seed: _load_interior(seed, samples[str(seed)]) for seed in SEEDS}
    edges = _edges()
    summary = []
    cells = []
    for seed, item in loaded.items():
        for layer, x, t, x_lo, x_hi in (
            ("layer_1", item["x1"], item["t1"], 0.0, INTERFACE),
            ("layer_2", item["x2"], item["t2"], INTERFACE, 1.0),
        ):
            stats = _layer_stats(x, t, x_lo, x_hi, edges[layer])
            stats.update({"seed": seed, "layer": layer, "provenance": item["provenance"], "hash_match": item["hash_match"]})
            summary.append(stats)
            for cell in stats.pop("cell_rows"):
                cells.append({"seed": seed, "layer": layer, **cell})
    _add_outlier_scores(summary)
    pair_rows = []
    for seed in SEEDS:
        left = read_json(E413 / "temperature" / f"seed_{seed}" / "train.json")["checksums"]
        right = read_json(E413 / "both" / f"seed_{seed}" / "train.json")["checksums"]
        pair_rows.append(
            {
                "seed": seed,
                "a_d_checksums_equal": int(left == right),
                "shared_file": str(collocation_path(seed)),
            }
        )
    write_csv(DIAG / "collocation_pair_checksums.csv", pair_rows)
    frozen = _frozen_points()
    rules = {
        "coordinate_system": "физические x и t задачи, без перехода в tau",
        "x_domain": "[0, 1], интерфейс x=0.5",
        "t_domain": "[0, 0.1), внутреннее время — torch.rand, правый конец не включается",
        "layer_1_x": "[0, 0.5)",
        "layer_2_x": "[0.5, 1)",
        "n_interior_per_layer": 4096,
        "neighbor_distance": "евклидово расстояние в прямоугольнике слоя после нормировки x на ширину слоя и t на 0.1",
        "neighbor_distance_raw": "дополнительно евклидово расстояние в исходных (x, t); оси имеют разный масштаб",
        "density_cells": f"{X_BINS} равных интервалов x на слой и {T_BINS} равных интервалов t на [0, 0.1]",
        "cv": "std/mean чисел в ячейках, включая пустые, ddof=0",
        "tv_distance": "половина L1 между плотностью seed и средней плотностью остальных семи seed на тех же ячейках",
        "outlier_z": "(значение seed − среднее остальных семи) / их выборочное std, ddof=1",
        "time_windows": "[0, 0.001), [0.001, 0.01), [0.01, 0.1); t=0.1 во внутренних точках не встречается",
        "a_and_d": "один файл внутренних точек на seed; checksum A и D сравниваются по train.json",
        "imported_seeds": "0–2 читаются из outputs/exp4_12_interface_robustness/points",
        "new_seeds": "3–7 читаются из outputs/exp4_13_extended_robustness/points",
        "frozen": frozen,
        "not_regenerated": True,
    }
    interface_identical = all(np.array_equal(loaded[seed]["t_interface"], loaded[0]["t_interface"]) for seed in SEEDS)
    left_identical = all(np.array_equal(loaded[seed]["t_left"], loaded[0]["t_left"]) for seed in SEEDS)
    rules["base_interface_time_identical_across_seeds"] = bool(interface_identical)
    rules["base_left_time_identical_across_seeds"] = bool(left_identical)
    return {"summary": summary, "cells": cells, "rules": rules, "loaded": loaded, "edges": edges}


def _load_interior(seed: int, expected: dict) -> dict:
    path = collocation_path(seed)
    data = torch.load(path, map_location="cpu", weights_only=False)
    hashes = {
        "base_x": tensor_hash(data["x_interior_1"]),
        "base_t": tensor_hash(data["t_interior_1"]),
        "base_x_2": tensor_hash(data["x_interior_2"]),
        "base_t_2": tensor_hash(data["t_interior_2"]),
        "base_interface_t": tensor_hash(data["t_interface"]),
        "base_left_t": tensor_hash(data["t_left"]),
    }
    match = all(hashes[key] == expected[key] for key in hashes)
    if not match:
        raise RuntimeError(f"хеш коллокации seed {seed} не совпал с samples.json E4.13")
    same_boundary = None
    return {
        "x1": data["x_interior_1"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        "t1": data["t_interior_1"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        "x2": data["x_interior_2"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        "t2": data["t_interior_2"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        "t_interface": data["t_interface"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        "t_left": data["t_left"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        "hash_match": int(match),
        "provenance": "E4.12" if seed in IMPORTED_SEEDS else "E4.13",
        "path": str(path),
        "same_boundary_placeholder": same_boundary,
    }


def _edges() -> dict:
    return {
        "layer_1": (np.linspace(0.0, INTERFACE, X_BINS + 1), np.linspace(0.0, T_FINAL, T_BINS + 1)),
        "layer_2": (np.linspace(INTERFACE, 1.0, X_BINS + 1), np.linspace(0.0, T_FINAL, T_BINS + 1)),
    }


def _layer_stats(x: np.ndarray, t: np.ndarray, x_lo: float, x_hi: float, edges: tuple[np.ndarray, np.ndarray]) -> dict:
    if x.shape != t.shape:
        raise RuntimeError("x и t внутреннего слоя разной длины")
    width = x_hi - x_lo
    xn = (x - x_lo) / width
    tn = t / T_FINAL
    nn_norm, nn_raw = _nearest(xn, tn, x, t)
    counts, _, _ = np.histogram2d(x, t, bins=edges)
    density = counts / counts.sum()
    flat = counts.ravel()
    mean = float(flat.mean())
    unique_rows, unique_counts = np.unique(np.column_stack((x, t)), axis=0, return_counts=True)
    x_gaps = np.diff(np.sort(x))
    t_gaps = np.diff(np.sort(t))
    row = {
        "count": int(x.size),
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "t_min": float(t.min()),
        "t_max": float(t.max()),
        "duplicate_extra_points": int(np.sum(unique_counts - 1)),
        "duplicate_locations": int(np.sum(unique_counts > 1)),
        "nn_min_normalized": float(nn_norm.min()),
        "nn_median_normalized": float(np.median(nn_norm)),
        "nn_max_normalized": float(nn_norm.max()),
        "nn_min_raw": float(nn_raw.min()),
        "nn_median_raw": float(np.median(nn_raw)),
        "nn_max_raw": float(nn_raw.max()),
        "x_gap_min": float(x_gaps.min()),
        "x_gap_median": float(np.median(x_gaps)),
        "x_gap_max": float(x_gaps.max()),
        "t_gap_min": float(t_gaps.min()),
        "t_gap_median": float(np.median(t_gaps)),
        "t_gap_max": float(t_gaps.max()),
        "cell_count": int(flat.size),
        "empty_cell_fraction": float(np.mean(flat == 0)),
        "max_cell_count": int(flat.max()),
        "density_cv": float(flat.std(ddof=0) / mean) if mean else math.nan,
        "density": density,
    }
    distance = np.abs(x - INTERFACE)
    for band in NEAR_BANDS:
        row[f"fraction_abs_dx_lt_{band:.3f}"] = float(np.mean(distance < band))
        row[f"count_abs_dx_lt_{band:.3f}"] = int(np.sum(distance < band))
    for label, start, stop, _closed in TIME_WINDOWS:
        mask = (t >= start) & (t < stop)
        row[f"count_t_{label}"] = int(np.sum(mask))
        row[f"fraction_t_{label}"] = float(np.mean(mask))
    cell_rows = []
    x_edges, t_edges = edges
    for i in range(X_BINS):
        for j in range(T_BINS):
            cell_rows.append(
                {
                    "ix": i,
                    "it": j,
                    "x_left": float(x_edges[i]),
                    "x_right": float(x_edges[i + 1]),
                    "t_left": float(t_edges[j]),
                    "t_right": float(t_edges[j + 1]),
                    "count": int(counts[i, j]),
                }
            )
    row["cell_rows"] = cell_rows
    return row


def _nearest(xn: np.ndarray, tn: np.ndarray, x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    norm = cKDTree(np.column_stack((xn, tn))).query(np.column_stack((xn, tn)), k=2)[0][:, 1]
    raw = cKDTree(np.column_stack((x, t))).query(np.column_stack((x, t)), k=2)[0][:, 1]
    return norm, raw


def _add_outlier_scores(rows: list[dict]) -> None:
    keys = [
        "nn_median_normalized",
        "nn_max_normalized",
        "empty_cell_fraction",
        "density_cv",
        "max_cell_count",
        "fraction_abs_dx_lt_0.020",
        "fraction_abs_dx_lt_0.005",
        "count_t_[0, 0.001)",
        "count_t_[0.001, 0.01)",
        "count_t_[0.01, 0.1)",
        "x_gap_max",
        "t_gap_max",
    ]
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["layer"], []).append(row)
    for layer, group in grouped.items():
        densities = [row["density"] for row in group]
        for index, row in enumerate(group):
            others = [item for item_index, item in enumerate(densities) if item_index != index]
            mean_other = np.mean(np.stack(others, axis=0), axis=0)
            row["tv_to_other_mean"] = float(0.5 * np.abs(row["density"] - mean_other).sum())
        for key in [*keys, "tv_to_other_mean"]:
            values = np.asarray([float(row[key]) for row in group], dtype=np.float64)
            for index, row in enumerate(group):
                others = np.delete(values, index)
                std = float(others.std(ddof=1))
                row[f"z_{key}"] = float((values[index] - others.mean()) / std) if std > 0 else math.nan
                row[f"rank_{key}"] = int(np.sum(values < values[index]) + 1)
        for row in group:
            del row["density"]
        _ = layer


def _frozen_points() -> dict:
    local = torch.load(E413 / "points" / "local_target.pt", map_location="cpu", weights_only=False)
    interface = torch.load(E413 / "points" / "interface.pt", map_location="cpu", weights_only=False)
    source_local = torch.load(E410 / "points_target.pt", map_location="cpu", weights_only=False)
    source_interface = torch.load(E411 / "points_interface.pt", map_location="cpu", weights_only=False)
    return {
        "local_count_layer_1": int(local["x_1"].shape[0]),
        "local_count_layer_2": int(local["x_2"].shape[0]),
        "local_band": {key: float(value) if not isinstance(value, str) else value for key, value in local["band"].items()},
        "local_hash_matches_e410": tensor_hash(local["x_1"]) == tensor_hash(source_local["x_1"]),
        "interface_count": int(interface["t"].shape[0]),
        "interface_t_hash_matches_e411": tensor_hash(interface["t"]) == tensor_hash(source_interface["t"]),
        "interface_x_hash_matches_e411": tensor_hash(interface["x"]) == tensor_hash(source_interface["x"]),
        "same_for_every_seed": True,
    }


def _plot_points(points: dict) -> None:
    import matplotlib.pyplot as plt

    loaded = points["loaded"]
    for layer, key_x, key_t, title in (
        ("layer_1", "x1", "t1", "Слой 1, внутренние точки"),
        ("layer_2", "x2", "t2", "Слой 2, внутренние точки"),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True, sharey=True)
        for ax, seed in zip(axes.ravel(), SEEDS, strict=True):
            item = loaded[seed]
            ax.scatter(item[key_x], item[key_t], s=4, c=seed_color(seed), alpha=0.45, linewidths=0)
            ax.axvline(INTERFACE, color="black", lw=0.6)
            ax.set_title(f"seed {seed}")
        fig.suptitle(f"{title}. Общие оси. Красный — seed 5.")
        fig.supxlabel("x, безразмерная координата")
        fig.supylabel("t, безразмерное время")
        save_figure(fig, f"collocation_scatter_{layer}.png")
        x_edges = np.linspace(0.0 if layer == "layer_1" else INTERFACE, INTERFACE if layer == "layer_1" else 1.0, 41)
        t_edges = np.linspace(0.0, T_FINAL, 41)
        histograms = []
        for seed in SEEDS:
            counts, _, _ = np.histogram2d(loaded[seed][key_x], loaded[seed][key_t], bins=(x_edges, t_edges))
            histograms.append(counts.T)
        vmax = max(float(np.percentile(item, 99.5)) for item in histograms)
        fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True, sharey=True)
        image = None
        for ax, seed, counts in zip(axes.ravel(), SEEDS, histograms, strict=True):
            image = ax.imshow(
                counts,
                origin="lower",
                aspect="auto",
                extent=(x_edges[0], x_edges[-1], t_edges[0], t_edges[-1]),
                vmin=0,
                vmax=vmax,
                cmap="viridis",
            )
            ax.set_title(f"seed {seed}")
        fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="точек в ячейке")
        fig.suptitle(f"{title}: плотность, общая шкала по 99.5 перцентилю ячеек")
        save_figure(fig, f"collocation_density_{layer}.png")
    _plot_marginals(loaded)
    _plot_point_metrics(points["summary"])


def _plot_marginals(loaded: dict) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    bins = np.linspace(0.0, 1.0, 41)
    for ax, key, title in ((axes[0], "x1", "Слой 1"), (axes[1], "x2", "Слой 2")):
        for seed in SEEDS:
            if seed not in (0, 5, 7):
                ax.hist(loaded[seed][key], bins=bins, histtype="step", color="#D0D0D0", lw=0.8)
        for seed in (0, 7, 5):
            ax.hist(loaded[seed][key], bins=bins, histtype="step", color=seed_color(seed), lw=1.6, label=f"seed {seed}")
        ax.axvline(INTERFACE, color="black", lw=0.7)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.legend()
    axes[0].set_ylabel("число внутренних точек")
    fig.suptitle("Гистограмма x. Серые линии — остальные seed. Одинаковые бины.")
    save_figure(fig, "collocation_hist_x.png")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    bins = np.linspace(0.0, T_FINAL, 41)
    for ax, key, title in ((axes[0], "t1", "Слой 1"), (axes[1], "t2", "Слой 2")):
        for seed in SEEDS:
            if seed not in (0, 5, 7):
                ax.hist(loaded[seed][key], bins=bins, histtype="step", color="#D0D0D0", lw=0.8)
        for seed in (0, 7, 5):
            ax.hist(loaded[seed][key], bins=bins, histtype="step", color=seed_color(seed), lw=1.6, label=f"seed {seed}")
        ax.set_title(title)
        ax.set_xlabel("t")
        ax.legend()
    axes[0].set_ylabel("число внутренних точек")
    fig.suptitle("Гистограмма t. Серые линии — остальные seed.")
    save_figure(fig, "collocation_hist_t.png")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    bins = np.linspace(0.0, 0.5, 41)
    for ax, key, title in ((axes[0], "x1", "Слой 1"), (axes[1], "x2", "Слой 2")):
        for seed in SEEDS:
            distance = np.abs(loaded[seed][key] - INTERFACE)
            if seed not in (0, 5, 7):
                ax.hist(distance, bins=bins, histtype="step", color="#D0D0D0", lw=0.8)
        for seed in (0, 7, 5):
            distance = np.abs(loaded[seed][key] - INTERFACE)
            ax.hist(distance, bins=bins, histtype="step", color=seed_color(seed), lw=1.6, label=f"seed {seed}")
        ax.set_title(title)
        ax.set_xlabel("|x − 0.5|")
        ax.legend()
    axes[0].set_ylabel("число внутренних точек")
    fig.suptitle("Расстояние внутренних точек до интерфейса")
    save_figure(fig, "collocation_distance_to_interface.png")


def _plot_point_metrics(summary: list[dict]) -> None:
    import matplotlib.pyplot as plt

    metrics = (
        ("fraction_abs_dx_lt_0.020", "доля |x−0.5| < 0.02"),
        ("count_t_[0, 0.001)", "точек на [0, 0.001)"),
        ("density_cv", "CV плотности 10×10"),
        ("tv_to_other_mean", "TV к среднему остальных"),
        ("nn_median_normalized", "медиана NN, норм."),
        ("empty_cell_fraction", "доля пустых ячеек"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
    for ax, (key, title) in zip(axes.ravel(), metrics, strict=True):
        for offset, layer in ((-0.15, "layer_1"), (0.15, "layer_2")):
            rows = [row for row in summary if row["layer"] == layer]
            xs = [row["seed"] + offset for row in rows]
            ys = [row[key] for row in rows]
            ax.bar(xs, ys, width=0.28, label=layer, color="#4C78A8" if layer == "layer_1" else "#F58518")
        ax.set_xticks(list(SEEDS))
        ax.set_title(title)
        ax.set_xlabel("seed")
    axes[0, 0].legend()
    fig.suptitle("Количественное покрытие внутренних точек. Seed 5 не выделен отдельной шкалой.")
    save_figure(fig, "collocation_coverage_metrics.png")


def _history() -> dict:
    summary = []
    long_rows = []
    opening_rows = []
    gaps = {"per_component_gradient_norm": "в history.npz есть только суммарная parameter_grad_norm", "opening_missing": []}
    series: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    keys = (
        "total",
        "physics_1",
        "physics_2",
        "temperature",
        "flux",
        "local",
        "interface_temperature",
        "interface_flux",
        "learning_rate",
        "parameter_grad_norm",
    )
    for variant, letter in (("temperature", "A"), ("both", "D")):
        for seed in SEEDS:
            path = E413 / variant / f"seed_{seed}" / "history.npz"
            train_path = E413 / variant / f"seed_{seed}" / "train.json"
            data = np.load(path)
            train = read_json(train_path)
            stage = np.asarray(data["stage"]).astype(str)
            adam = stage == "adam"
            lbfgs = stage == "lbfgs"
            best = int(train["best_index"])
            record = {
                "variant": variant,
                "letter": letter,
                "seed": seed,
                "provenance": "imported_e412" if seed in IMPORTED_SEEDS else "trained_e413",
                "length": int(stage.size),
                "adam_steps": int(np.sum(adam)),
                "lbfgs_steps": int(np.sum(lbfgs)),
                "best_index": best,
                "best_stage": train["best_stage"],
                "best_is_last": int(best == stage.size - 1),
                "steps_after_best": int(stage.size - 1 - best),
            }
            for key in keys:
                values = np.asarray(data[key], dtype=np.float64)
                record[f"{key}_step0"] = float(values[0])
                record[f"{key}_adam_end"] = float(values[np.flatnonzero(adam)[-1]])
                record[f"{key}_at_best"] = float(values[best])
                record[f"{key}_end"] = float(values[-1])
                record[f"{key}_max_jump_adam"] = _max_jump(values[adam])
                record[f"{key}_max_jump_lbfgs"] = _max_jump(values[lbfgs])
            total = np.asarray(data["total"], dtype=np.float64)
            for key in ("physics_1", "physics_2", "temperature", "flux", "local"):
                values = np.asarray(data[key], dtype=np.float64)
                down = np.diff(total) < 0
                up = np.diff(values) > 0
                record[f"total_down_{key}_up"] = int(np.sum(down & up))
            grad = np.asarray(data["parameter_grad_norm"], dtype=np.float64)
            record["grad_max_adam"] = float(grad[adam].max())
            record["grad_max_lbfgs"] = float(grad[lbfgs].max())
            record["grad_fraction_above_clip_adam"] = float(np.mean(grad[adam] > 1.0))
            record["grad_fraction_above_clip_lbfgs"] = float(np.mean(grad[lbfgs] > 1.0))
            lr = np.asarray(data["learning_rate"], dtype=np.float64)
            changes = np.flatnonzero(np.diff(lr) != 0) + 1
            record["lr_unique"] = int(np.unique(lr).size)
            record["lr_first_change"] = int(changes[0]) if changes.size else -1
            record["lr_min"] = float(lr.min())
            record["lr_at_best"] = float(lr[best])
            summary.append(record)
            arrays = {key: np.asarray(data[key], dtype=np.float64) for key in keys}
            arrays["stage"] = stage
            series[(letter, seed)] = arrays
            for step, stage_name in enumerate(stage):
                long_rows.append(
                    {
                        "letter": letter,
                        "seed": seed,
                        "step": step,
                        "stage": stage_name,
                        **{key: float(arrays[key][step]) for key in keys},
                    }
                )
            opening = train.get("opening")
            if not isinstance(opening, dict):
                gaps["opening_missing"].append(f"{letter}{seed}")
                opening_rows.append({"letter": letter, "seed": seed, "present": 0})
            else:
                opening_rows.append({"letter": letter, "seed": seed, "present": 1, **{key: float(value) for key, value in opening.items() if isinstance(value, (int, float))}})
    separation = _separation(series)
    return {"summary": summary, "long": long_rows, "opening": opening_rows, "gaps": gaps, "series": series, "separation": separation}


def _max_jump(values: np.ndarray) -> float:
    if values.size < 2:
        return math.nan
    delta = np.abs(np.diff(values))
    base = np.maximum(np.abs(values[:-1]), 1e-16)
    return float(np.max(delta / base))


def _separation(series: dict[tuple[str, int], dict[str, np.ndarray]]) -> list[dict]:
    rows = []
    for letter in ("A", "D"):
        others = [series[(letter, seed)]["physics_1"] for seed in SEEDS if seed != 5]
        stack = np.vstack(others)
        seed5 = series[(letter, 5)]["physics_1"]
        total5 = series[(letter, 5)]["total"]
        total_others = np.vstack([series[(letter, seed)]["total"] for seed in SEEDS if seed != 5])
        length = min(seed5.size, stack.shape[1])
        for step in range(length):
            rows.append(
                {
                    "letter": letter,
                    "step": step,
                    "stage": series[(letter, 5)]["stage"][step],
                    "physics_1_seed5": float(seed5[step]),
                    "physics_1_median_others": float(np.median(stack[:, step])),
                    "physics_1_max_others": float(stack[:, step].max()),
                    "total_seed5": float(total5[step]),
                    "total_median_others": float(np.median(total_others[:, step])),
                }
            )
    return rows


def _plot_history(history: dict) -> None:
    import matplotlib.pyplot as plt

    series = history["series"]
    components = (
        ("total", "полная потеря"),
        ("physics_1", "physics loss, слой 1"),
        ("physics_2", "physics loss, слой 2"),
        ("temperature", "доп. потеря температуры стыка"),
        ("flux", "доп. потеря потока стыка"),
        ("local", "локальная потеря"),
        ("interface_temperature", "базовая потеря температуры стыка"),
        ("interface_flux", "базовая потеря потока стыка"),
        ("learning_rate", "learning rate Adam"),
        ("parameter_grad_norm", "норма градиента до clip"),
    )
    for key, title in components:
        for stage_name, sl in (("adam", slice(0, 1500)), ("lbfgs", slice(1500, 1510))):
            fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
            for ax, letter in zip(axes, ("A", "D"), strict=True):
                for seed in SEEDS:
                    values = series[(letter, seed)][key]
                    steps = np.arange(values.size)
                    stage = series[(letter, seed)]["stage"]
                    mask = stage == stage_name
                    if seed in (0, 5, 7):
                        ax.plot(steps[mask], values[mask], color=seed_color(seed), lw=1.5, label=f"seed {seed}")
                    else:
                        ax.plot(steps[mask], values[mask], color="#C8C8C8", lw=0.8, zorder=0)
                best = int(next(row["best_index"] for row in history["summary"] if row["letter"] == letter and row["seed"] == 5))
                if stage_name == "lbfgs" or best < 1500:
                    ax.axvline(best, color="#E45756", ls="--", lw=0.8, label="best seed 5")
                ax.set_title(f"{letter}, {stage_name}")
                ax.set_xlabel("шаг истории")
                ax.legend()
            axes[0].set_ylabel(title)
            if key not in ("learning_rate",):
                for ax in axes:
                    if np.all(np.asarray([series[(letter, seed)][key] for letter in ("A", "D") for seed in SEEDS]) > 0):
                        ax.set_yscale("log")
            fig.suptitle(f"{title}. Серые линии — seed 1–4 и 6. Общая шкала A и D.")
            save_figure(fig, f"history_{stage_name}_{key}.png")
        _ = sl


def _joint_windows(loaded: dict) -> list[dict]:
    """Пересечение окон времени и расстояния до интерфейса. Новые точки не создаются."""
    time_windows = (
        ("[0, 0.001)", 0.0, 0.001),
        ("[0.001, 0.005)", 0.001, 0.005),
        ("[0.005, 0.01)", 0.005, 0.01),
        ("[0.01, 0.1)", 0.01, 0.1),
    )
    distance_windows = (
        ("|x-0.5| < 0.005", 0.0, 0.005),
        ("0.005 ≤ |x-0.5| < 0.01", 0.005, 0.01),
        ("0.01 ≤ |x-0.5| < 0.02", 0.01, 0.02),
        ("|x-0.5| ≥ 0.05", 0.05, None),
    )
    rows = []
    for seed, item in loaded.items():
        for layer, x, t in (("layer_1", item["x1"], item["t1"]), ("layer_2", item["x2"], item["t2"])):
            distance = np.abs(x - INTERFACE)
            for time_label, t0, t1 in time_windows:
                time_mask = (t >= t0) & (t < t1)
                for distance_label, d0, d1 in distance_windows:
                    distance_mask = distance >= d0 if d1 is None else (distance >= d0) & (distance < d1)
                    rows.append(
                        {
                            "seed": seed,
                            "layer": layer,
                            "time": time_label,
                            "distance": distance_label,
                            "count": int(np.sum(time_mask & distance_mask)),
                        }
                    )
    return rows


def _published_reference() -> list[dict]:
    rows = []
    control = read_json(E413 / "control" / "metrics.json")
    rows.extend(_published_rows("C", "control", None, control))
    for variant, letter in (("temperature", "A"), ("both", "D")):
        for seed in SEEDS:
            payload = read_json(E413 / variant / f"seed_{seed}" / "metrics.json")
            rows.extend(_published_rows(f"{letter}{seed}", letter, seed, payload))
    return rows


def _published_rows(tag: str, letter: str, seed: int | None, payload: dict) -> list[dict]:
    rows = []
    field = payload["field"]
    for key in ("relative_l2", "rmse", "mae", "max_abs", "late_relative_l2", "layer_1_relative_l2", "layer_2_relative_l2", "layer_1_rmse", "layer_2_rmse"):
        rows.append({"tag": tag, "letter": letter, "seed": "" if seed is None else seed, "group": "field_e413", "name": key, "value": field[key], "source": "metrics.json"})
    for grid, item in payload["grids"].items():
        for key, value in item.items():
            rows.append({"tag": tag, "letter": letter, "seed": "" if seed is None else seed, "group": f"grid:{grid}", "name": key, "value": value, "source": "metrics.json"})
    for region, item in payload["regions"].items():
        for key, value in item.items():
            rows.append({"tag": tag, "letter": letter, "seed": "" if seed is None else seed, "group": f"region:{region}", "name": key, "value": value, "source": "metrics.json"})
    return rows
