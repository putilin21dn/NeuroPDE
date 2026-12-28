"""Графики эксперимента 4.3.

Полевые рисунки одного прогона используют пределы этого прогона.
Сводный рисунок держит общий масштаб столбцов, чтобы архитектуры
сравнивались на одной шкале.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.transient_two_layer import TransientHistory
from thermal_protection.visualization.transient_two_layer import save_transient_figures


def save_run_figures(
    directory: Path,
    evaluation: TransientEvaluation,
    history: TransientHistory | None,
    problem: TwoLayerTransient,
    profiles: dict[str, object],
    probe: list[dict[str, object]],
    time_ranges: list[dict[str, object]],
) -> list[str]:
    names = save_transient_figures(directory, evaluation, history or TransientHistory(), problem)
    names.append(_save_fields(evaluation, problem, directory))
    names.append(_save_flux_profiles(profiles, problem, directory / "flux_profiles.png"))
    names.append(_save_initial_flux(evaluation, directory / "initial_flux_rise.png"))
    names.append(_save_windows(time_ranges, directory / "time_window_error.png"))
    names.append(_save_probe(probe, directory / "initial_derivatives.png"))
    return names


def save_architecture_comparison(rows: list[dict[str, object]], path: Path) -> None:
    """Отношения к checkpoint эксперимента 4. Первый ряд — этот checkpoint."""
    if len(rows) < 2:
        raise ValueError("comparison needs the baseline and at least one other run")
    labels = [str(row["label"]) for row in rows]
    reference = rows[0]["score_inputs"]
    assert isinstance(reference, dict)
    keys = (
        ("relative_l2", "отн. L2"),
        ("initial_flux_error", "поток t=0"),
        ("flux_rmse_0_001", "поток [0, 0.001]"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "невязка"),
    )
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
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylabel("отношение к checkpoint A")
    axis.set_title("Полные прогоны относительно checkpoint эксперимента 4")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8, ncol=3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_flux_overlay(curves: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], path: Path) -> None:
    """Потоки стыка на общей оси. ``curves`` — подпись, время, поток слоя 1, поток FD."""
    figure, axis = plt.subplots(figsize=(8.4, 4.6))
    reference_t, reference_q = curves[0][1], curves[0][3]
    axis.plot(reference_t, reference_q, color="black", linewidth=1.6, label="FD")
    for label, times, flux, _fd in curves:
        axis.plot(times, flux, linestyle="--", label=label)
    finite = [np.asarray(item[2], dtype=np.float64) for item in curves]
    finite.append(np.asarray(reference_q, dtype=np.float64))
    stacked = np.concatenate(finite)
    limit = float(np.max(np.abs(stacked[np.isfinite(stacked)])))
    axis.set_ylim(-1.05 * limit, 1.05 * limit)
    axis.set_xlim(0.0, 0.02)
    axis.set_xlabel("t")
    axis.set_ylabel("k dT/dx на стыке, слой 1")
    axis.set_title("Рост потока сразу после t = 0")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_fields(evaluation: TransientEvaluation, problem: TwoLayerTransient, directory: Path) -> str:
    low = float(min(evaluation.pinn.min(), evaluation.reference.min()))
    high = float(max(evaluation.pinn.max(), evaluation.reference.max()))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for axis, field, title in (
        (axes[0], evaluation.reference, "Температурное поле FD"),
        (axes[1], evaluation.pinn, "Температурное поле PINN"),
    ):
        image = axis.pcolormesh(evaluation.x, evaluation.t, field, shading="auto", cmap="viridis", vmin=low, vmax=high)
        axis.axvline(problem.interface, color="white", linestyle=":", linewidth=0.8)
        axis.set_xlabel("x")
        axis.set_title(title)
    axes[0].set_ylabel("t")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.savefig(directory / "temperature_fields.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return "temperature_fields.png"


def _save_flux_profiles(profiles: dict[str, object], problem: TwoLayerTransient, path: Path) -> str:
    x = np.asarray(profiles["x_face"], dtype=np.float64)
    times = np.asarray(profiles["time"], dtype=np.float64)
    fd = np.asarray(profiles["flux_fd"], dtype=np.float64)
    left = np.asarray(profiles["flux_1"], dtype=np.float64)
    right = np.asarray(profiles["flux_2"], dtype=np.float64)
    figure, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True, sharey=True)
    flat = axes.ravel()
    for axis, index in zip(flat, range(times.size), strict=False):
        axis.plot(x, fd[index], color="black", linewidth=1.2, label="FD")
        axis.plot(x[x <= problem.interface], left[index, x <= problem.interface], linestyle="--", label="PINN 1")
        axis.plot(x[x >= problem.interface], right[index, x >= problem.interface], linestyle="--", label="PINN 2")
        axis.axvline(problem.interface, color="gray", linestyle=":", linewidth=0.8)
        axis.set_title(f"t={times[index]:.0e}")
        axis.grid(True, alpha=0.3)
    for axis in flat[times.size :]:
        axis.axis("off")
    flat[0].legend(fontsize=7)
    flat[0].set_ylabel("k dT/dx")
    flat[4].set_ylabel("k dT/dx")
    for axis in flat[4:]:
        axis.set_xlabel("x")
    figure.suptitle("Поток в обоих слоях. Общая шкала")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _save_initial_flux(evaluation: TransientEvaluation, path: Path) -> str:
    mask = evaluation.t <= 0.01 + 1e-12
    figure, axis = plt.subplots(figsize=(8.0, 4.4))
    axis.plot(evaluation.t[mask], evaluation.interface_flux_reference[mask], color="black", label="FD")
    axis.plot(evaluation.t[mask], evaluation.interface_flux_1[mask], linestyle="--", label="слой 1")
    axis.plot(evaluation.t[mask], evaluation.interface_flux_2[mask], linestyle="--", label="слой 2")
    axis.set_xlabel("t")
    axis.set_ylabel("k dT/dx")
    axis.set_title("Поток на стыке при t ≤ 0.01")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _save_windows(time_ranges: list[dict[str, object]], path: Path) -> str:
    labels = [str(row["label"]) for row in time_ranges]
    field = [float(row["relative_l2"]) for row in time_ranges]
    flux = [float(row["flux_rmse_vs_fd"]) for row in time_ranges]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(8.4, 4.4))
    axis.bar(positions - 0.18, field, width=0.36, label="отн. L2 температуры")
    axis.bar(positions + 0.18, flux, width=0.36, label="RMSE потока против FD")
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel("ошибка")
    axis.set_title("Ошибка по временным окнам")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _save_probe(probe: list[dict[str, object]], path: Path) -> str:
    labels = [str(row["label"]) for row in probe]
    predicted = [float(row["temperature_t"]) for row in probe]
    local = [float(row["local_pde_temperature_t"]) for row in probe]
    fd = [float(row["fd_first_step_temperature_t"]) for row in probe]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(8.4, 4.4))
    width = 0.25
    axis.bar(positions - width, predicted, width=width, label="PINN, t=0")
    axis.bar(positions, local, width=width, label="k T0_xx")
    axis.bar(positions + width, fd, width=width, label="первый шаг FD")
    axis.set_xticks(positions, labels)
    axis.set_ylabel("T_t")
    axis.set_title("Начальная временная производная")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name
