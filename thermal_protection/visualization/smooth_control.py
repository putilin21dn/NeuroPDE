"""Рисунки эксперимента 4.6 с аналитическим эталоном в подписях."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.evaluation.transient_two_layer import TransientEvaluation
from thermal_protection.physics.multilayer import TwoLayerTransient
from matplotlib import cm

from thermal_protection.visualization.transient_two_layer import (
    _draw_profiles,
    _mark_interface,
    _with_boundaries,
    _with_left_boundary,
    _with_right_boundary,
)


def save_analytical_figures(
    directory: Path,
    evaluation: TransientEvaluation,
    problem: TwoLayerTransient,
    flux: dict[str, object],
    conservation: dict[str, object],
) -> list[str]:
    """Подписать эталон как аналитическое решение и добавить ошибки по времени."""
    directory.mkdir(parents=True, exist_ok=True)
    names = [
        _temperature_comparison(evaluation, problem, directory / "temperature_comparison.png"),
        _temperature_3d(evaluation, directory / "temperature_3d.png"),
        _absolute_error(evaluation, problem, directory / "absolute_error.png"),
        _profiles(evaluation, problem, directory / "temperature_profiles.png"),
        _interface_temperature(evaluation, problem, directory / "interface_temperature.png"),
        _interface_flux(evaluation, problem, directory / "interface_flux.png"),
        _temperature_error_time(evaluation, directory / "temperature_error_time.png"),
        _flux_error_time(evaluation.t, flux, directory / "flux_error_time.png"),
        _pinn_energy(conservation, directory / "energy_balance.png"),
    ]
    return names


def save_variant_comparison(rows: list[dict[str, object]], path: Path) -> None:
    """Абсолютные метрики четырёх постановок на одной шкале."""
    if len(rows) < 2:
        return
    labels = [str(row["label"]) for row in rows]
    series = (
        ("dense_relative_l2_uncentered", "отн. L2"),
        ("flux_field_rmse", "поток"),
        ("mean_residual_rmse", "strong RMSE"),
        ("weak_rmse", "weak RMSE"),
        ("global_energy_error", "энергия"),
    )
    figure, axis = plt.subplots(figsize=(11.2, 4.8))
    positions = np.arange(len(labels))
    width = 0.15
    for index, (key, label) in enumerate(series):
        values = [max(float(row["score_inputs"][key]), 1e-16) for row in rows]
        axis.bar(positions + (index - 2) * width, values, width=width, label=label)
    axis.set_yscale("log")
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylabel("значение метрики")
    axis.set_title("Гладкое решение: ошибки относительно аналитического поля")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8, ncol=3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _temperature_comparison(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    _draw_profiles(axes[0], evaluation, problem, show="reference")
    _draw_profiles(axes[1], evaluation, problem, show="pinn")
    axes[0].set_title("Аналитическое решение")
    axes[1].set_title("PINN")
    for axis in axes:
        axis.set_xlabel("x")
        axis.grid(True, alpha=0.3)
        _mark_interface(axis, problem.interface)
    axes[0].set_ylabel("T")
    axes[1].legend(fontsize=7, loc="best")
    figure.suptitle(r"$T=\sin(\pi x)\exp(-\pi^2 t)$ и прогноз сети")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _temperature_3d(evaluation: TransientEvaluation, path: Path) -> str:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), subplot_kw={"projection": "3d"})
    stride_x = max(1, evaluation.x.size // 120)
    stride_t = max(1, evaluation.t.size // 80)
    x = evaluation.x[::stride_x]
    t = evaluation.t[::stride_t]
    mesh_x, mesh_t = np.meshgrid(x, t)
    reference = evaluation.reference[::stride_t, ::stride_x]
    pinn = evaluation.pinn[::stride_t, ::stride_x]
    z_min = float(min(evaluation.pinn.min(), evaluation.reference.min()))
    z_max = float(max(evaluation.pinn.max(), evaluation.reference.max()))
    if z_max - z_min < 1e-15:
        z_max = z_min + 1.0
    axes[0].plot_surface(mesh_x, mesh_t, reference, cmap="viridis", linewidth=0, antialiased=False)
    axes[1].plot_surface(mesh_x, mesh_t, pinn, cmap="viridis", linewidth=0, antialiased=False)
    axes[0].set_title("Аналитическое поле")
    axes[1].set_title("PINN")
    for axis in axes:
        axis.set_xlabel("x")
        axis.set_ylabel("t")
        axis.set_zlabel("T")
        axis.set_zlim(z_min, z_max)
    figure.suptitle("Температура. Поверхность прорежена только для рисунка")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path.name


def _absolute_error(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    error = np.abs(evaluation.pinn - evaluation.reference)
    figure, axis = plt.subplots(figsize=(8, 4.6))
    image = axis.pcolormesh(evaluation.x, evaluation.t, error, shading="auto")
    axis.axvline(problem.interface, color="white", linestyle=":", linewidth=1.0)
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    axis.set_title(f"Абсолютная ошибка |T − T_exact|, максимум {error.max():.3e}")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("|T − T_exact|")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _profiles(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    colors = cm.viridis(np.linspace(0.15, 0.85, evaluation.snapshot_times.size))
    for color, target in zip(colors, evaluation.snapshot_times, strict=True):
        index = int(np.argmin(np.abs(evaluation.t - target)))
        label_time = f"t={evaluation.t[index]:.3f}"
        x_line, values = _with_boundaries(
            evaluation.x,
            evaluation.reference[index],
            problem.x_left,
            problem.x_right,
            problem.temperature_left,
            problem.temperature_right,
        )
        axis.plot(x_line, values, color=color, linewidth=1.6, label=f"exact, {label_time}")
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
        axis.plot(x_left, values_left, color=color, linestyle="--", linewidth=1.2)
        axis.plot(x_right, values_right, color=color, linestyle="--", linewidth=1.2, label=f"PINN, {label_time}")
    _mark_interface(axis, problem.interface)
    axis.set_xlabel("x")
    axis.set_ylabel("T")
    axis.set_title("Профили: аналитическое решение сплошное, PINN штриховой")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _interface_temperature(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    jump = evaluation.interface_temperature_1 - evaluation.interface_temperature_2
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(evaluation.t, evaluation.interface_temperature_reference, color="black", label="аналитическое")
    axes[0].plot(evaluation.t, evaluation.interface_temperature_1, linestyle="--", label="слой 1")
    axes[0].plot(evaluation.t, evaluation.interface_temperature_2, linestyle="--", label="слой 2")
    axes[0].set_title(f"Температура на интерфейсе x = {problem.interface:g}")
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
    return path.name


def _interface_flux(evaluation: TransientEvaluation, problem: TwoLayerTransient, path: Path) -> str:
    gap = evaluation.interface_flux_1 - evaluation.interface_flux_2
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].plot(evaluation.t, evaluation.interface_flux_reference, color="black", label="аналитический q(ξ)=0")
    axes[0].plot(evaluation.t, evaluation.interface_flux_1, linestyle="--", label="слой 1")
    axes[0].plot(evaluation.t, evaluation.interface_flux_2, linestyle="--", label="слой 2")
    axes[0].set_title("Поток k ∂T/∂x на интерфейсе")
    axes[0].set_ylabel("q")
    axes[0].legend(fontsize=8)
    axes[1].plot(evaluation.t, gap, color="tab:red")
    axes[1].set_title("Рассогласование q1 − q2")
    axes[1].set_ylabel("q1 − q2")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _temperature_error_time(evaluation: TransientEvaluation, path: Path) -> str:
    error = evaluation.pinn - evaluation.reference
    rmse = np.sqrt(np.mean(error**2, axis=1))
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    axis.semilogy(evaluation.t, np.maximum(rmse, 1e-16), color="tab:blue")
    axis.set_xlabel("t")
    axis.set_ylabel("RMSE по x")
    axis.set_title("Ошибка температуры относительно аналитического решения")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _flux_error_time(times: np.ndarray, flux: dict[str, object], path: Path) -> str:
    rmse = np.asarray(flux["rmse_t"], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    axis.semilogy(times, np.maximum(rmse, 1e-16), color="tab:orange")
    axis.set_xlabel("t")
    axis.set_ylabel("RMSE по x")
    axis.set_title(r"Ошибка потока $q=k\partial_x T$ относительно $\pi\cos(\pi x)\exp(-\pi^2 t)$")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _pinn_energy(conservation: dict[str, object], path: Path) -> str:
    energy = conservation["energy"]
    assert isinstance(energy, list)
    labels = [f"[{row['t_a']:g}, {row['t_b']:g}]" for row in energy]
    raw = [abs(float(row["global_raw"])) for row in energy]
    figure, axis = plt.subplots(figsize=(9.2, 4.4))
    axis.bar(np.arange(len(labels)), np.maximum(raw, 1e-16), color="tab:red")
    axis.set_yscale("log")
    axis.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    axis.set_ylabel("|E(tb) − E(ta) − ∫(q(1) − q(0)) dt|")
    axis.set_title("Глобальный дисбаланс энергии PINN")
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name
