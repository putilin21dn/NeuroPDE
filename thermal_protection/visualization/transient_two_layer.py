"""Графики нестационарной двухслойной задачи.

Оси остаются в масштабе данных. Постановка безразмерная, поэтому у осей
нет подставленных единиц СИ.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.transient_two_layer import TransientHistory


def save_transient_figures(
    directory: Path,
    evaluation: TransientEvaluation,
    history: TransientHistory,
    problem: TwoLayerTransient,
) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    writers = (
        ("temperature_comparison.png", save_temperature_comparison),
        ("temperature_3d.png", save_temperature_3d),
        ("absolute_error.png", save_absolute_error),
        ("interface_temperature.png", save_interface_temperature),
        ("interface_flux.png", save_interface_flux),
        ("temperature_profiles.png", save_temperature_profiles),
        ("loss_history.png", save_loss_history),
        ("energy_balance.png", save_energy_balance),
        ("residual_map.png", save_residual_map),
    )
    names: list[str] = []
    for name, writer in writers:
        path = directory / name
        if writer is save_loss_history:
            writer(history, path)
        elif writer is save_energy_balance:
            writer(evaluation, path)
        else:
            writer(evaluation, problem, path)
        names.append(name)
    return names


def save_temperature_comparison(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    _draw_profiles(axes[0], evaluation, problem, show="reference")
    _draw_profiles(axes[1], evaluation, problem, show="pinn")
    axes[0].set_title("Конечные разности")
    axes[1].set_title("PINN")
    for axis in axes:
        axis.set_xlabel("x")
        axis.grid(True, alpha=0.3)
        _mark_interface(axis, problem.interface)
    axes[0].set_ylabel("T")
    axes[1].legend(fontsize=7, loc="best")
    figure.suptitle("Температура в контрольные моменты, безразмерная постановка")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_temperature_profiles(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    _draw_profiles(axis, evaluation, problem, show="both")
    _mark_interface(axis, problem.interface)
    axis.set_xlabel("x")
    axis.set_ylabel("T")
    axis.set_title("Профили температуры: FD сплошной, PINN штриховой")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_temperature_3d(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), subplot_kw={"projection": "3d"})
    stride_x = max(1, evaluation.x.size // 120)
    stride_t = max(1, evaluation.t.size // 80)
    x = evaluation.x[::stride_x]
    t = evaluation.t[::stride_t]
    mesh_x, mesh_t = np.meshgrid(x, t)
    pinn = evaluation.pinn[::stride_t, ::stride_x]
    reference = evaluation.reference[::stride_t, ::stride_x]
    z_min = float(min(evaluation.pinn.min(), evaluation.reference.min()))
    z_max = float(max(evaluation.pinn.max(), evaluation.reference.max()))
    if z_max - z_min < 1e-15:
        z_max = z_min + 1.0
    axes[0].plot_surface(mesh_x, mesh_t, reference, cmap="viridis", linewidth=0, antialiased=False)
    axes[1].plot_surface(mesh_x, mesh_t, pinn, cmap="viridis", linewidth=0, antialiased=False)
    axes[0].set_title("FD")
    axes[1].set_title("PINN")
    for axis in axes:
        axis.set_xlabel("x")
        axis.set_ylabel("t")
        axis.set_zlabel("T")
        axis.set_zlim(z_min, z_max)
    figure.suptitle("Поле T(x, t), безразмерное. Поверхность прорежена только для рисунка")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_absolute_error(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
    error = np.abs(evaluation.pinn - evaluation.reference)
    figure, axis = plt.subplots(figsize=(8, 4.6))
    image = axis.pcolormesh(evaluation.x, evaluation.t, error, shading="auto")
    axis.axvline(problem.interface, color="white", linestyle=":", linewidth=1.0)
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    axis.set_title(f"Абсолютная ошибка |T_PINN − T_FD|, максимум {error.max():.3e}")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("|T_PINN − T_FD|")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_interface_temperature(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
    jump = evaluation.interface_temperature_1 - evaluation.interface_temperature_2
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(evaluation.t, evaluation.interface_temperature_reference, color="black", label="FD")
    axes[0].plot(evaluation.t, evaluation.interface_temperature_1, linestyle="--", label="PINN, слой 1")
    axes[0].plot(evaluation.t, evaluation.interface_temperature_2, linestyle="--", label="PINN, слой 2")
    axes[0].set_title(f"Температура на стыке x = {problem.interface:g}")
    axes[0].set_ylabel("T")
    axes[0].legend(fontsize=8)
    axes[1].plot(evaluation.t, jump, color="tab:red")
    axes[1].set_title("Скачок T1 − T2")
    axes[1].set_ylabel("T1 − T2")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_interface_flux(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
    gap = evaluation.interface_flux_1 - evaluation.interface_flux_2
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(evaluation.t, evaluation.interface_flux_reference, color="black", label="FD")
    axes[0].plot(evaluation.t, evaluation.interface_flux_1, linestyle="--", label="k1 dT1/dx")
    axes[0].plot(evaluation.t, evaluation.interface_flux_2, linestyle="--", label="k2 dT2/dx")
    axes[0].set_title("Поток k dT/dx на стыке")
    axes[0].set_ylabel("k dT/dx")
    axes[0].legend(fontsize=8)
    axes[1].plot(evaluation.t, gap, color="tab:red")
    axes[1].set_title("Рассогласование потоков")
    axes[1].set_ylabel("q1 − q2")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_loss_history(history: TransientHistory, path: Path) -> None:
    epochs = np.arange(len(history.total))
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    series = [
        ("взвешенная сумма", history.total),
        ("уравнение, слой 1", history.physics_1),
        ("уравнение, слой 2", history.physics_2),
        ("границы", history.boundary),
        ("начальное условие", history.initial),
        ("стык температуры", history.interface_temperature),
        ("стык потока", history.interface_flux),
    ]
    if history.initial_flux:
        series.append(("начальный поток", history.initial_flux))
    for label, values in series:
        axis.semilogy(epochs, _positive(values), label=label)
    if "lbfgs" in history.stage:
        axis.axvline(history.stage.index("lbfgs"), color="gray", linestyle=":", label="старт LBFGS")
    best = int(np.argmin(np.asarray(history.total, dtype=np.float64)))
    axis.axvline(best, color="black", linestyle="--", linewidth=0.8, label="лучший checkpoint")
    axis.set_xlabel("шаг")
    axis.set_ylabel("потеря")
    axis.set_title("Компоненты функции потерь")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_energy_balance(evaluation: TransientEvaluation, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(evaluation.fd_t, evaluation.energy, color="black", label="энергия ячеек")
    axes[0].plot(evaluation.fd_t, evaluation.energy_from_flux, linestyle="--", label="интеграл торцевых потоков")
    axes[0].set_ylabel("∫ ρ c T dx")
    axes[0].set_title("Энергия FD")
    axes[0].legend(fontsize=8)
    axes[1].plot(evaluation.fd_t[1:], evaluation.energy_balance_error, color="tab:red")
    gap = float(np.max(np.abs(evaluation.energy_balance_error)))
    axes[1].set_title(f"Дисбаланс, максимум {gap:.3e}")
    axes[1].set_ylabel("E − E_потоки")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_residual_map(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> None:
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
    right = axes[1].pcolormesh(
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
        axis.set_xlabel("x")
        axis.axvline(problem.interface, color="black", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("t")
    colorbar = figure.colorbar(right, ax=axes, fraction=0.046, pad=0.04)
    colorbar.set_label("ρ c T_t − ∂x(k T_x)")
    figure.suptitle("Физическая невязка PINN на сетке сравнения")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    del left


def _draw_profiles(axis: plt.Axes, evaluation: TransientEvaluation, problem: TwoLayerTransient, show: str) -> None:
    colors = cm.viridis(np.linspace(0.15, 0.85, evaluation.snapshot_times.size))
    for color, target in zip(colors, evaluation.snapshot_times, strict=True):
        index = int(np.argmin(np.abs(evaluation.t - target)))
        label_time = f"t={evaluation.t[index]:.3f}"
        if show in {"reference", "both"}:
            x_line, values = _with_boundaries(
                evaluation.x,
                evaluation.reference[index],
                problem.x_left,
                problem.x_right,
                problem.temperature_left,
                problem.temperature_right,
            )
            axis.plot(x_line, values, color=color, linewidth=1.6, label=f"FD, {label_time}" if show == "both" else label_time)
        if show in {"pinn", "both"}:
            left = evaluation.x < problem.interface
            x_left, values_left = _with_left_boundary(
                evaluation.x[left],
                evaluation.pinn[index, left],
                problem.x_left,
                evaluation.boundary_left[index],
                problem.interface,
                evaluation.interface_temperature_1[index],
            )
            x_right, values_right = _with_right_boundary(
                evaluation.x[~left],
                evaluation.pinn[index, ~left],
                problem.x_right,
                evaluation.boundary_right[index],
                problem.interface,
                evaluation.interface_temperature_2[index],
            )
            prefix = "PINN, " if show == "both" else ""
            axis.plot(x_left, values_left, color=color, linestyle="--", label=f"{prefix}{label_time}")
            axis.plot(x_right, values_right, color=color, linestyle="--")


def _with_boundaries(
    x: np.ndarray,
    values: np.ndarray,
    x_left: float,
    x_right: float,
    temperature_left: float,
    temperature_right: float,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate(([x_left], x, [x_right])),
        np.concatenate(([temperature_left], values, [temperature_right])),
    )


def _with_left_boundary(
    x: np.ndarray,
    values: np.ndarray,
    x_left: float,
    temperature_left: float,
    interface: float,
    interface_temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate(([x_left], x, [interface])),
        np.concatenate(([temperature_left], values, [interface_temperature])),
    )


def _with_right_boundary(
    x: np.ndarray,
    values: np.ndarray,
    x_right: float,
    temperature_right: float,
    interface: float,
    interface_temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate(([interface], x, [x_right])),
        np.concatenate(([interface_temperature], values, [temperature_right])),
    )


def _mark_interface(axis: plt.Axes, interface: float) -> None:
    axis.axvline(interface, color="gray", linestyle=":", linewidth=1.0)


def _positive(values: list[float]) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=np.float64), 1e-16)
