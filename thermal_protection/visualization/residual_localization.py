"""Карты и сводки эксперимента 4.9. Постановка на графиках безразмерная."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.evaluation.residual_localization import DISTANCE_LABELS, TIME_LABELS


def save_residual_maps(
    x: np.ndarray,
    time: np.ndarray,
    interface: float,
    fields: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
) -> None:
    """Подписанная невязка двух моделей. Общая шкала — 99-й перцентиль ``|r|``."""
    names = list(fields)
    stacked = np.concatenate([np.abs(block).ravel() for pair in fields.values() for block in pair])
    limit = float(np.percentile(stacked, 99))
    limit = max(limit, 1e-8)
    true_max = float(stacked.max())
    figure, axes = plt.subplots(len(names), 2, figsize=(11.0, 3.6 * len(names)), sharex=True, sharey=True, squeeze=False)
    left = x < interface
    for row, name in enumerate(names):
        residual_1, residual_2 = fields[name]
        _mesh(axes[row, 0], x[left], time, residual_1, limit)
        _mesh(axes[row, 1], x[~left], time, residual_2, limit)
        axes[row, 0].set_ylabel(name)
        axes[row, 0].set_title("слой 1")
        axes[row, 1].set_title("слой 2")
        axes[row, 0].axvline(interface, color="black", linewidth=0.6, linestyle="--")
        for column in range(2):
            axes[row, column].set_yscale("symlog", linthresh=1e-4)
    axes[-1, 0].set_xlabel("x")
    axes[-1, 1].set_xlabel("x")
    figure.colorbar(axes[0, 0].collections[0], ax=axes, fraction=0.03, pad=0.02, label="невязка")
    figure.suptitle(f"Strong-form residual, шкала ±p99 = {limit:.3e}, максимум {true_max:.3e}")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_difference_and_ratio(
    x: np.ndarray,
    time: np.ndarray,
    interface: float,
    base: tuple[np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray],
    path: Path,
    floor: float,
) -> None:
    difference = (np.abs(candidate[0]) - np.abs(base[0]), np.abs(candidate[1]) - np.abs(base[1]))
    ratio = (
        np.abs(candidate[0]) / np.maximum(np.abs(base[0]), floor),
        np.abs(candidate[1]) / np.maximum(np.abs(base[1]), floor),
    )
    diff_stack = np.concatenate([np.abs(block).ravel() for block in difference])
    diff_limit = max(float(np.percentile(diff_stack, 99)), 1e-8)
    left = x < interface
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), sharex=True, sharey=True)
    for column, mask in enumerate((left, ~left)):
        _mesh(axes[0, column], x[mask], time, difference[column], diff_limit)
        image = axes[1, column].pcolormesh(
            x[mask],
            time,
            np.log10(np.maximum(ratio[column], 1e-6)),
            shading="auto",
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
        )
        axes[0, column].set_title("слой 1" if column == 0 else "слой 2")
        axes[0, column].set_yscale("symlog", linthresh=1e-4)
        axes[1, column].set_yscale("symlog", linthresh=1e-4)
        axes[1, column].set_xlabel("x")
    axes[0, 0].set_ylabel("|r| E4.8 − |r| E4.3 B")
    axes[1, 0].set_ylabel("log10 отношения модулей")
    figure.colorbar(axes[0, 0].collections[0], ax=axes[0, :], fraction=0.05, pad=0.02)
    figure.colorbar(image, ax=axes[1, :], fraction=0.05, pad=0.02, label="log10(|r_48| / max(|r_43|, floor))")
    figure.suptitle(f"Красный — E4.8 хуже. Порог знаменателя {floor:.1e}")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_grid_convergence(rows: dict[str, list[dict[str, float | str]]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    for name, series in rows.items():
        axis.plot([str(item["grid"]) for item in series], [float(item["strong_form_rmse"]) for item in series], marker="o", label=name)
    axis.set_ylabel("strong-form RMSE")
    axis.set_xlabel("диагностическая сетка")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_marginal_bars(
    rows: dict[str, list[dict[str, object]]],
    key: str,
    path: Path,
    ylabel: str,
) -> None:
    labels = [str(item["label"]) for item in next(iter(rows.values()))]
    figure, axis = plt.subplots(figsize=(10.5, 4.6))
    width = 0.35
    positions = np.arange(len(labels))
    for offset, (name, series) in enumerate(rows.items()):
        values = [float(item["rmse"]) for item in series]
        axis.bar(positions + (offset - 0.5) * width, values, width=width, label=name)
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel(ylabel)
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_cell_heatmap(cells: list[dict[str, object]], path: Path, value_key: str, title: str) -> None:
    grid = np.full((len(TIME_LABELS), len(DISTANCE_LABELS)), np.nan, dtype=np.float64)
    for cell in cells:
        grid[int(cell["time_index"]), int(cell["distance_index"])] = float(cell[value_key])
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    image = axis.imshow(grid, origin="lower", aspect="auto", cmap="magma")
    axis.set_xticks(np.arange(len(DISTANCE_LABELS)), DISTANCE_LABELS, rotation=20, ha="right")
    axis.set_yticks(np.arange(len(TIME_LABELS)), TIME_LABELS)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_energy_bars(rows_by_model: dict[str, list[dict[str, float]]], path: Path) -> None:
    labels = [f"[{row['t_a']:g}, {row['t_b']:g}]" for row in next(iter(rows_by_model.values()))]
    keys = ("global_raw", "layer_1_raw", "layer_2_raw")
    titles = ("глобальный", "слой 1", "слой 2")
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharey=True)
    positions = np.arange(len(labels))
    width = 0.35
    for axis, key, title in zip(axes, keys, titles, strict=True):
        for offset, (name, rows) in enumerate(rows_by_model.items()):
            values = [float(row[key]) for row in rows]
            axis.bar(positions + (offset - 0.5) * width, values, width=width, label=name)
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.set_xticks(positions, labels, rotation=20, ha="right")
        axis.set_title(title)
        axis.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("E(t_b) − E(t_a) − ∫Δq dt")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_interface_flux(
    series_by_model: dict[str, dict[str, np.ndarray]],
    reference_t: np.ndarray,
    reference_flux: np.ndarray,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    windows = ((axes[0], None, None), (axes[1], 0.0, 0.01))
    for axis, start, stop in windows:
        for name, series in series_by_model.items():
            mask = np.ones(series["t"].shape, dtype=bool) if start is None else (series["t"] >= start) & (series["t"] <= stop)
            axis.plot(series["t"][mask], series["flux_1"][mask], label=f"{name} q1")
            axis.plot(series["t"][mask], series["flux_2"][mask], linestyle="--", label=f"{name} q2")
        ref_mask = np.ones(reference_t.shape, dtype=bool) if start is None else (reference_t >= start) & (reference_t <= stop)
        axis.plot(reference_t[ref_mask], reference_flux[ref_mask], color="black", linewidth=1.0, label="FD q(ξ)")
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    axes[0].set_title("Поток на стыке")
    axes[1].set_title("Раннее окно [0, 0.01]")
    axes[0].set_ylabel("q = k T_x")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_gradient_history(
    history: dict[str, np.ndarray],
    path: Path,
) -> None:
    steps = np.arange(history["total"].shape[0])
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].semilogy(steps, np.maximum(history["total"], 1e-16), label="total")
    axes[0].semilogy(steps, np.maximum(history["physics_1"], 1e-16), label="physics 1")
    axes[0].semilogy(steps, np.maximum(history["physics_2"], 1e-16), label="physics 2")
    axes[0].set_title("Потеря E4.8, seed 0")
    axes[0].legend(fontsize=8)
    axes[1].semilogy(steps, np.maximum(history["parameter_grad_norm"], 1e-16))
    axes[1].axhline(1.0, color="black", linewidth=0.8, label="clip = 1")
    axes[1].set_title("Норма градиента до clip")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel("шаг")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_seed_bars(metrics: dict[str, dict[str, float]], path: Path) -> None:
    keys = (
        ("relative_l2", "L2"),
        ("rmse", "RMSE"),
        ("max_abs", "max |ΔT|"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "strong-form"),
        ("temperature_jump_max", "скачок T"),
        ("flux_mismatch_rmse", "скачок q"),
    )
    labels = [label for _key, label in keys]
    positions = np.arange(len(labels))
    width = 0.25
    figure, axis = plt.subplots(figsize=(11.0, 4.6))
    baseline = metrics["E4.3 B"]
    for offset, name in enumerate(metrics):
        ratios = []
        for key, _label in keys:
            base = abs(float(baseline[key]))
            ratios.append(float(metrics[name][key]) / base if base > 0.0 else np.nan)
        axis.bar(positions + (offset - 1) * width, ratios, width=width, label=name)
    axis.axhline(1.0, color="black", linewidth=0.7)
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel("значение / E4.3 B")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _mesh(axis: plt.Axes, x: np.ndarray, time: np.ndarray, values: np.ndarray, limit: float) -> None:
    axis.pcolormesh(x, time, values, shading="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    axis.set_ylim(time[0], time[-1])
