"""Сводные графики эксперимента 4.1. Кривые берутся из сохранённых прогонов."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm


def save_sampling_histogram(path: Path, samples: dict[str, np.ndarray], t_final: float) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    bins = np.linspace(0.0, t_final, 40)
    for name, times in samples.items():
        axis.hist(np.asarray(times, dtype=np.float64).reshape(-1), bins=bins, histtype="step", linewidth=1.6, label=name, density=True)
    axis.set_xlabel("t")
    axis.set_ylabel("плотность")
    axis.set_title("Распределение внутренних точек по времени")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_initial_flux_bars(path: Path, rows: list[dict[str, object]]) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 4.6))
    names = [str(row["name"]) for row in rows]
    positions = np.arange(len(names))
    width = 0.36
    q1 = [abs(float(row["flux_1_at_0"])) for row in rows]
    q2 = [abs(float(row["flux_2_at_0"])) for row in rows]
    axis.bar(positions - width / 2, q1, width=width, label="|q1(ξ, 0)|")
    axis.bar(positions + width / 2, q2, width=width, label="|q2(ξ, 0)|")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(positions, names, rotation=30, ha="right")
    axis.set_ylabel("|k ∂x T|")
    axis.set_title("Начальный поток на стыке, цель равна 0")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_interface_overlay(
    path: Path,
    series: list[dict[str, np.ndarray | str]],
    *,
    kind: str,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    colors = cm.tab10(np.linspace(0.0, 0.9, max(len(series), 1)))
    finite_difference = series[0]["fd"] if series else None
    if finite_difference is not None and kind == "flux":
        axes[0].plot(series[0]["t"], finite_difference, color="black", linewidth=1.8, label="FD")
    if finite_difference is not None and kind == "temperature":
        axes[0].plot(series[0]["t"], finite_difference, color="black", linewidth=1.8, label="FD")
    for color, item in zip(colors, series, strict=True):
        name = str(item["name"])
        if kind == "flux":
            axes[0].plot(item["t"], item["primary"], color=color, linestyle="--", label=f"{name}, q1")
            axes[0].plot(item["t"], item["secondary"], color=color, linestyle=":", label=f"{name}, q2")
            gap = np.asarray(item["primary"], dtype=np.float64) - np.asarray(item["secondary"], dtype=np.float64)
            axes[1].plot(item["t"], gap, color=color, label=name)
        else:
            axes[0].plot(item["t"], item["primary"], color=color, linestyle="--", label=f"{name}, T1")
            axes[0].plot(item["t"], item["secondary"], color=color, linestyle=":", label=f"{name}, T2")
            jump = np.asarray(item["primary"], dtype=np.float64) - np.asarray(item["secondary"], dtype=np.float64)
            axes[1].plot(item["t"], jump, color=color, label=name)
    if kind == "flux":
        axes[0].set_ylabel("k ∂x T")
        axes[0].set_title("Потоки на стыке")
        axes[1].set_ylabel("q1 − q2")
        axes[1].set_title("Рассогласование потоков")
    else:
        axes[0].set_ylabel("T")
        axes[0].set_title("Температура на стыке")
        axes[1].set_ylabel("T1 − T2")
        axes[1].set_title("Скачок температуры")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_early_curves(path: Path, series: list[dict[str, np.ndarray | str]], value_key: str, ylabel: str, title: str) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    colors = cm.tab10(np.linspace(0.0, 0.9, max(len(series), 1)))
    for color, item in zip(colors, series, strict=True):
        t = np.asarray(item["t"], dtype=np.float64)
        values = np.asarray(item[value_key], dtype=np.float64)
        mask = t <= 0.02 + 1e-12
        axis.plot(t[mask], values[mask], color=color, label=str(item["name"]))
    axis.set_xlabel("t")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_metric_bars(path: Path, rows: list[dict[str, object]]) -> None:
    keys = (
        ("relative_l2", "отн. L2"),
        ("initial_flux_error", "нач. поток"),
        ("flux_mismatch_over_scale", "разлад потоков"),
        ("mean_residual_rmse", "RMSE невязки"),
    )
    figure, axes = plt.subplots(1, len(keys), figsize=(12.5, 4.4))
    names = [str(row["name"]) for row in rows]
    positions = np.arange(len(names))
    for axis, (key, label) in zip(axes, keys, strict=True):
        axis.bar(positions, [float(row[key]) for row in rows], color="tab:blue")
        axis.set_xticks(positions, names, rotation=30, ha="right")
        axis.set_title(label)
        axis.grid(True, axis="y", alpha=0.3)
    figure.suptitle("Основные метрики полных прогонов")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_loss_component_bars(path: Path, rows: list[dict[str, object]]) -> None:
    components = (
        "physics_1",
        "physics_2",
        "boundary",
        "initial",
        "interface_temperature",
        "interface_flux",
        "initial_flux",
    )
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    names = [str(row["name"]) for row in rows]
    positions = np.arange(len(names))
    width = 0.1
    for offset, name in enumerate(components):
        values = []
        for row in rows:
            weighted = row.get("final_weighted", {})
            if isinstance(weighted, dict) and name in weighted:
                values.append(float(weighted[name]))
            else:
                values.append(0.0)
        axis.bar(positions + (offset - 3) * width, values, width=width, label=name)
    axis.set_xticks(positions, names, rotation=30, ha="right")
    axis.set_ylabel("вес × компонента")
    axis.set_yscale("log")
    axis.set_title("Взвешенные вклады в конце обучения")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_temperature_profiles(path: Path, profiles: list[dict[str, object]], interface: float) -> None:
    """``profiles`` — список моментов. В каждом есть x, fd и именованные поля PINN."""
    figure, axes = plt.subplots(1, len(profiles), figsize=(3.1 * max(len(profiles), 1), 4.4), sharey=True)
    if len(profiles) == 1:
        axes = [axes]
    for axis, profile in zip(axes, profiles, strict=True):
        x = np.asarray(profile["x"], dtype=np.float64)
        axis.plot(x, np.asarray(profile["fd"], dtype=np.float64), color="black", label="FD")
        for name, values in profile["pinn"].items():  # type: ignore[union-attr]
            axis.plot(x, np.asarray(values, dtype=np.float64), linestyle="--", label=str(name))
        axis.axvline(interface, color="gray", linestyle=":", linewidth=1.0)
        axis.set_title(f"t = {float(profile['time']):.4g}")
        axis.set_xlabel("x")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("T")
    axes[-1].legend(fontsize=7)
    figure.suptitle("Профили температуры")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_residual_early(path: Path, series: list[dict[str, np.ndarray | str]]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    colors = cm.tab10(np.linspace(0.0, 0.9, max(len(series), 1)))
    for color, item in zip(colors, series, strict=True):
        t = np.asarray(item["t"], dtype=np.float64)
        mask = t <= 0.02 + 1e-12
        axes[0].plot(t[mask], np.asarray(item["residual_1_rmse_t"], dtype=np.float64)[mask], color=color, label=str(item["name"]))
        axes[1].plot(t[mask], np.asarray(item["residual_2_rmse_t"], dtype=np.float64)[mask], color=color, label=str(item["name"]))
    axes[0].set_title("Слой 1")
    axes[1].set_title("Слой 2")
    for axis in axes:
        axis.set_xlabel("t")
        axis.set_ylabel("RMSE невязки по x")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    figure.suptitle("Физическая невязка при t ≤ 0.02")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_early_error_map(path: Path, x: np.ndarray, t: np.ndarray, error: np.ndarray, interface: float) -> None:
    mask = np.asarray(t) <= 0.02 + 1e-12
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    mesh = axis.pcolormesh(x, t[mask], error[mask], shading="auto", cmap="magma")
    axis.axvline(interface, color="white", linestyle=":", linewidth=0.8)
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    axis.set_title("|T_PINN − T_FD| при t ≤ 0.02")
    figure.colorbar(mesh, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
