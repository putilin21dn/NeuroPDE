"""Графики локализации невязки в эксперименте 4.4.

Полная шкала карты невязки сохраняется вместе с устойчивой: максимум в угле
не должен прятать остальное поле. Доля суммы квадратов показана рядом с RMSE,
чтобы узкая зона с одним выбросом не выглядела как вся ошибка и наоборот.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.evaluation.local_residual import DISTANCE_BINS, TIME_WINDOWS
from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.physics.multilayer import TwoLayerTransient


def save_local_figures(
    directory: Path,
    evaluation: TransientEvaluation,
    diagnostics: dict[str, object],
    problem: TwoLayerTransient,
) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    names = [
        _save_robust_map(evaluation, problem, directory / "residual_map_robust.png"),
        _save_corner_zoom(evaluation, problem, directory / "residual_corner_zoom.png"),
        _save_distance(diagnostics, directory / "residual_by_distance.png"),
        _save_time_windows(diagnostics, directory / "residual_by_time.png"),
        _save_crosstab(diagnostics, directory / "residual_crosstab.png"),
        _save_profiles(diagnostics, problem, directory / "residual_profiles.png"),
    ]
    return names


def save_ratio_chart(rows: list[dict[str, object]], path: Path, *, reference_label: str) -> None:
    """Отношения к первой строке. Первая строка — выбранная опора."""
    if len(rows) < 2:
        raise ValueError("comparison needs a reference and at least one other run")
    reference = rows[0]["score_inputs"]
    assert isinstance(reference, dict)
    keys = (
        ("relative_l2", "отн. L2"),
        ("initial_flux_error", "поток t=0"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "невязка"),
        ("corner_residual_rmse", "невязка угла"),
    )
    labels = [str(row["label"]) for row in rows]
    figure, axis = plt.subplots(figsize=(11.5, 4.8))
    positions = np.arange(len(labels))
    width = 0.12
    for index, (key, label) in enumerate(keys):
        base = float(reference[key])
        if base <= 0.0:
            continue
        ratios = [float(row["score_inputs"][key]) / base for row in rows]
        axis.bar(positions + (index - 2.5) * width, ratios, width=width, label=label)
    axis.axhline(1.0, color="black", linewidth=0.8)
    collected = [
        float(value)
        for container in axis.containers
        for value in container.datavalues
        if np.isfinite(value) and float(value) > 0.0
    ]
    if collected and max(collected) / min(collected) > 50.0:
        axis.set_yscale("log")
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylabel(f"отношение к {reference_label}")
    axis.set_title(f"Сравнение с {reference_label}")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8, ncol=3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_zone_comparison(rows: list[dict[str, object]], path: Path) -> None:
    """Доля суммы квадратов невязки по расстоянию до стыка."""
    labels = [str(row["label"]) for row in rows]
    shares = []
    for row in rows:
        diagnostics = row["residual_diagnostics"]
        assert isinstance(diagnostics, dict)
        bins = diagnostics["distance_bins"]
        assert isinstance(bins, list)
        shares.append([float(item["sse_share"]) for item in bins])
    matrix = np.asarray(shares, dtype=np.float64)
    _grouped_bars(
        path,
        labels,
        matrix,
        [item[2] for item in DISTANCE_BINS],
        "Доля Σ r²",
        "Где сидит квадрат невязки: расстояние до стыка",
    )


def save_window_comparison(rows: list[dict[str, object]], path: Path) -> None:
    labels = [str(row["label"]) for row in rows]
    shares = []
    for row in rows:
        diagnostics = row["residual_diagnostics"]
        assert isinstance(diagnostics, dict)
        windows = diagnostics["time_windows"]
        assert isinstance(windows, list)
        shares.append([float(item["sse_share"]) for item in windows])
    matrix = np.asarray(shares, dtype=np.float64)
    _grouped_bars(
        path,
        labels,
        matrix,
        [item[3] for item in TIME_WINDOWS],
        "Доля Σ r²",
        "Где сидит квадрат невязки: временные окна",
    )


def _grouped_bars(
    path: Path,
    labels: list[str],
    matrix: np.ndarray,
    series_labels: list[str],
    ylabel: str,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(11.5, 4.8))
    positions = np.arange(len(labels))
    width = 0.8 / max(matrix.shape[1], 1)
    for index, series in enumerate(series_labels):
        axis.bar(positions + (index - 0.5 * (len(series_labels) - 1)) * width, matrix[:, index], width=width, label=series)
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_ylim(0.0, 1.05)
    axis.set_title(title)
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_robust_map(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    stacked = np.concatenate((np.abs(evaluation.residual_1).reshape(-1), np.abs(evaluation.residual_2).reshape(-1)))
    limit = float(np.quantile(stacked, 0.99))
    limit = max(limit, 1e-16)
    true_max = float(max(np.max(np.abs(evaluation.residual_1)), np.max(np.abs(evaluation.residual_2))))
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    image = None
    for axis, space, field, title in (
        (axes[0], evaluation.x_1, evaluation.residual_1, "Слой 1"),
        (axes[1], evaluation.x_2, evaluation.residual_2, "Слой 2"),
    ):
        image = axis.pcolormesh(space, evaluation.t, field, shading="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("t")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.suptitle(f"Невязка, цвет по квантилю 0.99 = {limit:.3e}; максимум {true_max:.3e}")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path.name


def _save_corner_zoom(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    time_mask = evaluation.t <= 0.02
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    image = None
    panels = []
    for space, field in ((evaluation.x_1, evaluation.residual_1), (evaluation.x_2, evaluation.residual_2)):
        local = np.abs(space - problem.interface) <= 0.1
        panels.append((space[local], field[np.ix_(time_mask, local)]))
    stacked = np.concatenate([np.abs(field).reshape(-1) for _space, field in panels])
    limit = max(float(np.quantile(stacked, 0.99)) if stacked.size else 1e-16, 1e-16)
    for axis, (space, field), title in zip(axes, panels, ("Слой 1", "Слой 2"), strict=True):
        image = axis.pcolormesh(space, evaluation.t[time_mask], field, shading="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("t")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.suptitle("Невязка около стыка при t ≤ 0.02, цвет по квантилю 0.99 этой области")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path.name


def _save_distance(diagnostics: dict[str, object], path: Path) -> str:
    bins = diagnostics["distance_bins"]
    assert isinstance(bins, list)
    labels = [str(item["label"]) for item in bins]
    _paired_metric_bars(path, labels, bins, "RMSE невязки", "Невязка по расстоянию до стыка")
    return path.name


def _save_time_windows(diagnostics: dict[str, object], path: Path) -> str:
    windows = diagnostics["time_windows"]
    assert isinstance(windows, list)
    labels = [str(item["label"]) for item in windows]
    _paired_metric_bars(path, labels, windows, "RMSE невязки", "Невязка по временным окнам")
    return path.name


def _paired_metric_bars(path: Path, labels: list[str], rows: list[dict[str, object]], ylabel: str, title: str) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 4.6))
    positions = np.arange(len(labels))
    width = 0.36
    left = [float(item["layer_1_rmse"]) for item in rows]
    right = [float(item["layer_2_rmse"]) for item in rows]
    axis.bar(positions - width / 2, left, width=width, label="слой 1")
    axis.bar(positions + width / 2, right, width=width, label="слой 2")
    for index, item in enumerate(rows):
        share = float(item["sse_share"])
        height = max(left[index], right[index])
        if np.isfinite(height):
            axis.text(index, height, f"{share:.0%}", ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_title(title + "; подпись — доля Σ r² обоих слоёв")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_crosstab(diagnostics: dict[str, object], path: Path) -> str:
    cross = diagnostics["cross"]
    assert isinstance(cross, dict)
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for axis, name, title in ((axes[0], "layer_1", "Слой 1"), (axes[1], "layer_2", "Слой 2")):
        rows = cross[name]
        assert isinstance(rows, list)
        matrix = np.asarray([float(item["rmse"]) for item in rows], dtype=np.float64).reshape(len(TIME_WINDOWS), len(DISTANCE_BINS))
        image = axis.imshow(matrix, aspect="auto", cmap="magma")
        axis.set_xticks(range(len(DISTANCE_BINS)), [item[2] for item in DISTANCE_BINS], rotation=20, ha="right", fontsize=8)
        axis.set_yticks(range(len(TIME_WINDOWS)), [item[3] for item in TIME_WINDOWS], fontsize=8)
        axis.set_title(title)
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                axis.text(column_index, row_index, f"{matrix[row_index, column_index]:.1e}", ha="center", va="center", color="white", fontsize=7)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("RMSE невязки: время × расстояние до стыка")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _save_profiles(diagnostics: dict[str, object], problem: TwoLayerTransient, path: Path) -> str:
    profiles = diagnostics["profiles"]
    assert isinstance(profiles, dict)
    cuts = profiles["times"]
    traces = profiles["coordinates"]
    assert isinstance(cuts, list) and isinstance(traces, list)
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
    shown = {0.0, 1.0e-3, 1.0e-2, 0.1}
    for cut in cuts:
        assert isinstance(cut, dict)
        time = float(cut["time"])
        if time not in shown:
            continue
        axes[0, 0].plot(cut["x_1"], cut["residual_1"], label=f"t={time:g}")
        axes[0, 1].plot(cut["x_2"], cut["residual_2"], label=f"t={time:g}")
    for axis, title in ((axes[0, 0], "Слой 1"), (axes[0, 1], "Слой 2")):
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=0.8)
        axis.set_xlabel("x")
        axis.set_ylabel("невязка")
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    for trace in traces:
        assert isinstance(trace, dict)
        target = axes[1, 0] if trace["side"] == "layer_1" else axes[1, 1]
        target.plot(trace["t"], trace["residual"], label=f"x={float(trace['x']):.3f}")
    for axis, title in ((axes[1, 0], "Слой 1, фиксированные x"), (axes[1, 1], "Слой 2, фиксированные x")):
        axis.set_xlabel("t")
        axis.set_ylabel("невязка")
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name
