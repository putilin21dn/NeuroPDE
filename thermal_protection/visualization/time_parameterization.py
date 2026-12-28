"""Рисунки эксперимента 4.7: карты времени, оптимизация и сводка метрик."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_transform_figures(curves: dict[str, dict[str, np.ndarray]], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _tau_plot(curves, directory / "tau_of_t.png")
    _derivative_plot(curves, directory / "tau_derivative.png")


def save_collocation_figure(
    physical_time: np.ndarray,
    mapped: dict[str, np.ndarray],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(physical_time, bins=40, color="tab:gray")
    axes[0].set_title("Физическое время обучающих точек")
    axes[0].set_xlabel("t")
    for label, values in mapped.items():
        axes[1].hist(values, bins=40, histtype="step", linewidth=1.5, label=label)
    axes[1].set_title("Те же точки в координате τ")
    axes[1].set_xlabel("τ")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_optimizer_figure(history_path: Path, path: Path) -> None:
    if not history_path.is_file():
        return
    data = np.load(history_path, allow_pickle=True)
    if "learning_rate" not in data or "parameter_grad_norm" not in data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = np.asarray(data["stage"])
    figure, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    steps = np.arange(stage.size)
    axes[0].semilogy(steps, np.asarray(data["total"], dtype=np.float64))
    axes[0].set_ylabel("total loss")
    axes[1].semilogy(steps, np.asarray(data["learning_rate"], dtype=np.float64))
    axes[1].set_ylabel("learning rate")
    axes[2].semilogy(steps, np.maximum(np.asarray(data["parameter_grad_norm"], dtype=np.float64), 1e-16))
    axes[2].axhline(1.0, color="tab:red", linewidth=0.8)
    axes[2].set_ylabel("grad norm до clip")
    axes[2].set_xlabel("шаг")
    adam = np.nonzero(stage == "adam")[0]
    if adam.size and adam.size < stage.size:
        for axis in axes:
            axis.axvline(adam[-1], color="tab:orange", linewidth=0.8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_energy_figure(rows: list[dict[str, float]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"[{row['t_a']:g}, {row['t_b']:g}]" for row in rows]
    values = [abs(float(row["global_raw"])) for row in rows]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(labels, values, color="tab:purple")
    axis.set_yscale("log")
    axis.set_ylabel("|запас − поток через торцы|")
    axis.set_title("Глобальный баланс PINN")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_metric_comparison(rows: list[dict[str, object]], path: Path) -> None:
    if len(rows) < 2:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = (
        ("relative_l2", "относительная L2"),
        ("early_relative_l2", "L2 на [0, 0.001)"),
        ("late_relative_l2", "L2 на [0.02, 0.1]"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("mean_residual_rmse", "strong-form RMSE"),
    )
    labels = [str(row["label"]) for row in rows]
    figure, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 4))
    for axis, (key, title) in zip(axes, keys, strict=True):
        values = []
        for row in rows:
            score = row.get("score")
            value = math_nan(score, key) if isinstance(score, dict) else math_nan(None, key)
            values.append(value)
        axis.bar(labels, [value if np.isfinite(value) else 0.0 for value in values], color="tab:blue")
        axis.set_yscale("log")
        axis.set_title(title, fontsize=9)
        axis.tick_params(axis="x", rotation=30, labelsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_flux_zoom(x_face: np.ndarray, flux_error: np.ndarray, time: np.ndarray, interface: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.abs(x_face - interface) <= 0.05
    figure, axis = plt.subplots(figsize=(7, 4))
    for index, moment in enumerate(time):
        axis.plot(x_face[mask], flux_error[index, mask], label=f"t={moment:g}")
    axis.axvline(interface, color="black", linewidth=0.8)
    axis.set_xlabel("x")
    axis.set_ylabel("q_PINN − q_FD")
    axis.set_title("Ошибка потока около интерфейса")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _tau_plot(curves: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4))
    for label, curve in curves.items():
        axis.plot(curve["t"], curve["tau"], label=label)
    axis.set_xlabel("t")
    axis.set_ylabel("τ")
    axis.set_title("Параметризация времени")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _derivative_plot(curves: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4))
    for label, curve in curves.items():
        positive = curve["t"] > 0
        axis.loglog(curve["t"][positive], np.abs(curve["derivative"][positive]), label=label)
    axis.set_xlabel("t")
    axis.set_ylabel("|dτ/dt|")
    axis.set_title("Производная параметризации")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def math_nan(score: dict | None, key: str) -> float:
    if score is None or key not in score or score[key] is None:
        return float("nan")
    return float(score[key])
