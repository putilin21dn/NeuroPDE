"""Графики эксперимента 4.10."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_region_bars(rows: dict[str, dict[str, float]], path: Path) -> None:
    """Strong-form RMSE целевой и контрольной областей на одной сетке."""
    names = list(rows)
    figure, axis = plt.subplots(figsize=(8.4, 4.4))
    positions = np.arange(len(names))
    width = 0.36
    target = [float(rows[name]["target"]) for name in names]
    control = [float(rows[name]["control"]) for name in names]
    axis.bar(positions - width / 2, target, width=width, label="цель [0.0001, 0.001)")
    axis.bar(positions + width / 2, control, width=width, label="контроль [0.01, 0.02)")
    axis.set_xticks(positions, names, rotation=15, ha="right")
    axis.set_ylabel("strong-form RMSE")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_labeled_bars(series: dict[str, list[tuple[str, float]]], path: Path, ylabel: str) -> None:
    """Столбцы по общим подписям. Число рядов любое."""
    names = list(series)
    labels = [label for label, _value in series[names[0]]]
    figure, axis = plt.subplots(figsize=(10.6, 4.6))
    positions = np.arange(len(labels))
    width = 0.8 / max(len(names), 1)
    for offset, name in enumerate(names):
        values = [value for _label, value in series[name]]
        axis.bar(positions + (offset - (len(names) - 1) / 2) * width, values, width=width * 0.9, label=name)
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel(ylabel)
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_energy_groups(rows_by_model: dict[str, list[dict[str, float]]], path: Path) -> None:
    """Сырой дисбаланс энергии. Ширина столбца зависит от числа моделей."""
    names = list(rows_by_model)
    labels = [f"[{row['t_a']:g}, {row['t_b']:g}]" for row in rows_by_model[names[0]]]
    keys = (("global_raw", "глобальный"), ("layer_1_raw", "слой 1"), ("layer_2_raw", "слой 2"))
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), sharey=False)
    positions = np.arange(len(labels))
    width = 0.8 / max(len(names), 1)
    for axis, (key, title) in zip(axes, keys, strict=True):
        for offset, name in enumerate(names):
            values = [float(row[key]) for row in rows_by_model[name]]
            axis.bar(positions + (offset - (len(names) - 1) / 2) * width, values, width=width * 0.9, label=name)
        axis.set_xticks(positions, labels, rotation=20, ha="right")
        axis.set_title(title)
        axis.grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("запас − поток")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_continuation_history(history: dict[str, np.ndarray], path: Path, title: str) -> None:
    """Базовая потеря, локальный член и норма градиента до обрезки."""
    steps = np.arange(len(history["total"]))
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(steps, history["base"], label="L_base")
    axes[0].plot(steps, history["local_weighted"], label="λ L_local")
    axes[0].plot(steps, history["total"], label="L", linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("шаг")
    axes[0].set_ylabel("потеря")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(steps, history["parameter_grad_norm"], color="tab:purple")
    axes[1].axhline(1.0, color="black", linewidth=0.7, linestyle="--")
    axes[1].set_xlabel("шаг")
    axes[1].set_ylabel("норма градиента")
    axes[1].grid(True, alpha=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
