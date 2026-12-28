"""Графики временной декомпозиции.

Цветовая шкала берётся по минимуму и максимуму данных. Выброс задаёт предел
и не отрезается квантилем. На полевых рисунках отмечены стык ``x = 0.5`` и
разрез ``t = t_cut``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from thermal_protection.evaluation.temporal_decomposition import TimeCutDiagnostics
from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.temporal_decomposition import DecompositionHistory


def save_decomposition_figures(
    directory: Path,
    evaluation: TransientEvaluation,
    time_cut: TimeCutDiagnostics,
    history: DecompositionHistory | None,
    problem: TwoLayerTransient,
    t_cut: float,
) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    names = [
        "temperature_comparison.png",
        "temperature_early.png",
        "temperature_late.png",
        "absolute_error.png",
        "early_interface_flux.png",
        "interface_flux.png",
        "time_interface_temperature.png",
        "time_interface_derivative.png",
        "residual_map.png",
        "temperature_3d.png",
    ]
    save_temperature_comparison(evaluation, problem, t_cut, directory / names[0])
    save_segment_profiles(evaluation, problem, t_cut, directory / names[1], side="early")
    save_segment_profiles(evaluation, problem, t_cut, directory / names[2], side="late")
    save_absolute_error(evaluation, problem, t_cut, directory / names[3])
    save_early_interface_flux(evaluation, problem, t_cut, directory / names[4])
    save_interface_flux(evaluation, problem, t_cut, directory / names[5])
    save_time_temperature(time_cut, problem, t_cut, directory / names[6])
    save_time_derivative(time_cut, problem, t_cut, directory / names[7])
    save_residual_map(evaluation, problem, t_cut, directory / names[8])
    save_temperature_3d(evaluation, problem, t_cut, directory / names[9])
    if history is not None and history.total:
        names.append("loss_history.png")
        save_loss_history(history, directory / names[-1])
    return names


def save_metrics_comparison(rows: list[dict[str, object]], path: Path) -> None:
    """Отношения к варианту A и абсолютные скачки временного разреза."""
    if len(rows) < 2:
        raise ValueError("comparison needs at least two runs")
    labels = [str(row["label"]) for row in rows]
    reference = rows[0]["score_inputs"]
    assert isinstance(reference, dict)
    keys = (
        ("relative_l2", "отн. L2"),
        ("initial_flux_error", "нач. поток"),
        ("early_flux_rmse", "ранний поток"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "невязка"),
        ("flux_mismatch_over_scale", "потоки"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(labels))
    width = 0.12
    for index, (key, label) in enumerate(keys):
        denominator = float(reference[key])
        ratios = [float(row["score_inputs"][key]) / denominator for row in rows]  # type: ignore[index]
        axes[0].bar(x + (index - 2.5) * width, ratios, width=width, label=label)
    axes[0].axhline(1.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_ylabel("отношение к варианту A")
    axes[0].set_title("Поле, поток и невязка")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, axis="y", alpha=0.3)
    jump = [float(row["score_inputs"]["time_temperature_jump_max"]) for row in rows]  # type: ignore[index]
    derivative = [float(row["score_inputs"]["time_derivative_relative"]) for row in rows]  # type: ignore[index]
    flux = [float(row["score_inputs"]["time_flux_jump_over_scale"]) for row in rows]  # type: ignore[index]
    axes[1].bar(x - 0.2, jump, width=0.2, label="скачок T")
    axes[1].bar(x, derivative, width=0.2, label="отн. скачок T_t")
    axes[1].bar(x + 0.2, flux, width=0.2, label="скачок q / масштаб")
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].set_title(f"Временной разрез, t_cut на графике каждого прогона")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_temperature_comparison(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    _profiles(axes[0], evaluation, problem, source="reference")
    _profiles(axes[1], evaluation, problem, source="pinn")
    axes[0].set_title("Конечные разности")
    axes[1].set_title("PINN")
    for axis in axes:
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=1.0)
        axis.set_xlabel("x")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("T")
    axes[1].legend(fontsize=7)
    figure.suptitle(f"Температура, разрез t = {t_cut:g}, стык x = {problem.interface:g}")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_segment_profiles(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
    side: str,
) -> None:
    if side == "early":
        chosen = [moment for moment in evaluation.snapshot_times if float(moment) <= t_cut + 1e-12]
        title = f"Ранний сегмент, t ≤ {t_cut:g}"
    else:
        chosen = [moment for moment in evaluation.snapshot_times if float(moment) >= t_cut - 1e-12]
        title = f"Поздний сегмент, t ≥ {t_cut:g}"
    if not chosen:
        chosen = [float(evaluation.t[0] if side == "early" else evaluation.t[-1])]
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    colors = cm.viridis(np.linspace(0.15, 0.85, len(chosen)))
    for color, target in zip(colors, chosen, strict=True):
        index = int(np.argmin(np.abs(evaluation.t - target)))
        label = f"t={evaluation.t[index]:.4g}"
        axis.plot(evaluation.x, evaluation.reference[index], color=color, linewidth=1.6, label=f"FD, {label}")
        _plot_pinn_segments(axis, evaluation, problem, index, color, label)
    axis.axvline(problem.interface, color="black", linestyle=":", linewidth=1.0, label="x = 0.5")
    axis.set_xlabel("x")
    axis.set_ylabel("T")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_absolute_error(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
) -> None:
    error = np.abs(evaluation.pinn - evaluation.reference)
    figure, axis = plt.subplots(figsize=(8, 4.6))
    image = axis.pcolormesh(evaluation.x, evaluation.t, error, shading="auto")
    _mark_domain(axis, problem.interface, t_cut)
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    axis.set_title(f"|T_PINN − T_FD|, максимум {float(error.max()):.3e}")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("|T_PINN − T_FD|")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_interface_flux(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
) -> None:
    gap = evaluation.interface_flux_1 - evaluation.interface_flux_2
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(evaluation.t, evaluation.interface_flux_reference, color="black", label="FD")
    axes[0].plot(evaluation.t, evaluation.interface_flux_1, linestyle="--", label="k1 T1_x")
    axes[0].plot(evaluation.t, evaluation.interface_flux_2, linestyle="--", label="k2 T2_x")
    axes[0].set_ylabel("k dT/dx")
    axes[0].set_title(f"Поток на x = {problem.interface:g}")
    axes[0].legend(fontsize=8)
    axes[1].plot(evaluation.t, gap, color="tab:red")
    axes[1].set_title("q1 − q2")
    axes[1].set_ylabel("q1 − q2")
    for axis in axes:
        axis.axvline(t_cut, color="black", linestyle=":", linewidth=1.0)
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_early_interface_flux(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
) -> None:
    limit = max(float(t_cut) * 2.0, 0.01)
    mask = evaluation.t <= limit + 1e-12
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    axis.plot(evaluation.t[mask], evaluation.interface_flux_reference[mask], color="black", label="FD")
    axis.plot(evaluation.t[mask], evaluation.interface_flux_1[mask], linestyle="--", label="k1 T1_x")
    axis.plot(evaluation.t[mask], evaluation.interface_flux_2[mask], linestyle="--", label="k2 T2_x")
    axis.axvline(t_cut, color="black", linestyle=":", linewidth=1.0, label=f"t = {t_cut:g}")
    axis.set_xlabel("t")
    axis.set_ylabel("k dT/dx")
    axis.set_title(f"Поток у нуля, x = {problem.interface:g}")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_time_temperature(time_cut: TimeCutDiagnostics, problem: TwoLayerTransient, t_cut: float, path: Path) -> None:
    gap = time_cut.temperature_early - time_cut.temperature_late
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=False)
    axes[0].plot(time_cut.x, time_cut.temperature_fd, color="black", label="FD")
    axes[0].plot(time_cut.x, time_cut.temperature_early, linestyle="--", label="ранний сегмент")
    axes[0].plot(time_cut.x, time_cut.temperature_late, linestyle=":", label="поздний сегмент")
    axes[0].set_ylabel("T")
    axes[0].set_title(f"T(x, t = {t_cut:g})")
    axes[0].legend(fontsize=8)
    axes[1].plot(time_cut.x, gap, color="tab:red")
    axes[1].set_title(f"Скачок, max {time_cut.temperature_jump_max:.3e}")
    axes[1].set_ylabel("T_early − T_late")
    for axis in axes:
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=1.0)
        axis.set_xlabel("x")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_time_derivative(time_cut: TimeCutDiagnostics, problem: TwoLayerTransient, t_cut: float, path: Path) -> None:
    gap = time_cut.derivative_early - time_cut.derivative_late
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(time_cut.x, time_cut.derivative_fd, color="black", label="FD, центральная разность")
    axes[0].plot(time_cut.x, time_cut.derivative_early, linestyle="--", label="ранний сегмент")
    axes[0].plot(time_cut.x, time_cut.derivative_late, linestyle=":", label="поздний сегмент")
    axes[0].set_ylabel("T_t")
    axes[0].set_title(f"T_t(x, t = {t_cut:g})")
    axes[0].legend(fontsize=7)
    axes[1].plot(time_cut.x, gap, color="tab:red")
    axes[1].set_title(f"Скачок T_t, RMSE {time_cut.derivative_jump_rmse:.3e}")
    axes[1].set_ylabel("ранняя − поздняя")
    for axis in axes:
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=1.0)
        axis.set_xlabel("x")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_residual_map(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
) -> None:
    limit = max(float(np.max(np.abs(evaluation.residual_1))), float(np.max(np.abs(evaluation.residual_2))), 1e-16)
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    left = axes[0].pcolormesh(
        evaluation.x_1,
        evaluation.t,
        evaluation.residual_1,
        shading="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    axes[1].pcolormesh(
        evaluation.x_2,
        evaluation.t,
        evaluation.residual_2,
        shading="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    axes[0].set_title("Невязка слоя 1")
    axes[1].set_title("Невязка слоя 2")
    for axis in axes:
        _mark_domain(axis, problem.interface, t_cut)
        axis.set_xlabel("x")
    axes[0].set_ylabel("t")
    colorbar = figure.colorbar(left, ax=axes, fraction=0.046, pad=0.04)
    colorbar.set_label("ρ c T_t − ∂x(k T_x)")
    figure.suptitle(f"Невязка, шкала ±{limit:.3e}")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_temperature_3d(
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    t_cut: float,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), subplot_kw={"projection": "3d"})
    stride_x = max(1, evaluation.x.size // 120)
    stride_t = max(1, evaluation.t.size // 80)
    x = evaluation.x[::stride_x]
    t = evaluation.t[::stride_t]
    mesh_x, mesh_t = np.meshgrid(x, t)
    z_min = float(min(evaluation.pinn.min(), evaluation.reference.min()))
    z_max = float(max(evaluation.pinn.max(), evaluation.reference.max()))
    if z_max - z_min < 1e-15:
        z_max = z_min + 1.0
    axes[0].plot_surface(mesh_x, mesh_t, evaluation.reference[::stride_t, ::stride_x], cmap="viridis", linewidth=0, antialiased=False)
    axes[1].plot_surface(mesh_x, mesh_t, evaluation.pinn[::stride_t, ::stride_x], cmap="viridis", linewidth=0, antialiased=False)
    axes[0].set_title("FD")
    axes[1].set_title("PINN")
    for axis in axes:
        axis.set_xlabel("x")
        axis.set_ylabel("t")
        axis.set_zlabel("T")
        axis.set_zlim(z_min, z_max)
    figure.suptitle(f"T(x, t), стык x = {problem.interface:g}, разрез t = {t_cut:g}. Масштаб по полным полям")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_loss_history(history: DecompositionHistory, path: Path) -> None:
    epochs = np.arange(len(history.total))
    figure, axis = plt.subplots(figsize=(9.2, 5.0))
    axis.semilogy(epochs, _positive(history.total), color="black", label="взвешенная сумма")
    for name, values in history.components.items():
        axis.semilogy(epochs, _positive(values), label=name)
    _mark_stage_changes(axis, history.stage)
    finite = np.asarray(history.total, dtype=np.float64)
    finite = np.where(np.isfinite(finite), finite, np.inf)
    axis.axvline(int(np.argmin(finite)), color="black", linestyle="--", linewidth=0.8, label="лучший checkpoint")
    axis.set_xlabel("шаг")
    axis.set_ylabel("потеря")
    axis.set_title("Компоненты функции потерь")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _profiles(axis: plt.Axes, evaluation: TransientEvaluation, problem: TwoLayerTransient, source: str) -> None:
    colors = cm.viridis(np.linspace(0.15, 0.85, evaluation.snapshot_times.size))
    for color, target in zip(colors, evaluation.snapshot_times, strict=True):
        index = int(np.argmin(np.abs(evaluation.t - target)))
        label = f"t={evaluation.t[index]:.3g}"
        if source == "reference":
            axis.plot(evaluation.x, evaluation.reference[index], color=color, linewidth=1.6, label=label)
        else:
            _plot_pinn_segments(axis, evaluation, problem, index, color, label)


def _plot_pinn_segments(
    axis: plt.Axes,
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    index: int,
    color: np.ndarray,
    label: str,
) -> None:
    left = evaluation.x < problem.interface
    axis.plot(evaluation.x[left], evaluation.pinn[index, left], color=color, linestyle="--", label=f"PINN, {label}")
    axis.plot(evaluation.x[~left], evaluation.pinn[index, ~left], color=color, linestyle="--")


def _mark_domain(axis: plt.Axes, interface: float, t_cut: float) -> None:
    axis.axvline(interface, color="black", linestyle=":", linewidth=1.0)
    axis.axhline(t_cut, color="black", linestyle="--", linewidth=0.8)


def _mark_stage_changes(axis: plt.Axes, stage: list[str]) -> None:
    marked: set[str] = set()
    for index, name in enumerate(stage):
        if index == 0 or name == stage[index - 1] or name in marked:
            continue
        axis.axvline(index, color="gray", linestyle=":", linewidth=0.8)
        marked.add(name)


def _positive(values: list[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    array = np.where(np.isfinite(array) & (array > 0.0), array, np.nan)
    return array
