"""Графики скачков на стыке и истории дообучения 4.11."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_interface_jumps(series_by_model: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    """Скачки температуры и потока. Раннее окно показано отдельно."""
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharex="col")
    panels = (
        (axes[0, 0], "temperature", None, None, "ΔT, вся сетка"),
        (axes[0, 1], "temperature", 0.0, 0.01, "ΔT, [0, 0.01]"),
        (axes[1, 0], "flux", None, None, "Δq, вся сетка"),
        (axes[1, 1], "flux", 0.0, 0.01, "Δq, [0, 0.01]"),
    )
    for axis, kind, start, stop, title in panels:
        for name, series in series_by_model.items():
            time = np.asarray(series["t"], dtype=np.float64)
            if kind == "temperature":
                values = np.asarray(series["temperature_1"], dtype=np.float64) - np.asarray(series["temperature_2"], dtype=np.float64)
            else:
                values = np.asarray(series["flux_1"], dtype=np.float64) - np.asarray(series["flux_2"], dtype=np.float64)
            mask = np.ones(time.shape, dtype=bool) if start is None else (time >= start) & (time <= stop)
            axis.plot(time[mask], values[mask], linewidth=1.0, label=name)
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    axes[1, 0].set_xlabel("t")
    axes[1, 1].set_xlabel("t")
    axes[0, 0].set_ylabel("T1 − T2")
    axes[1, 0].set_ylabel("q1 − q2")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_recovery_history(history: dict[str, np.ndarray], path: Path, title: str) -> None:
    """База, дополнительные члены и норма градиента до обрезки."""
    steps = np.arange(len(history["total"]))
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    axes[0].plot(steps, history["base"], label="L_base")
    axes[0].plot(steps, history["total"], label="L", linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("потеря")
    axes[0].legend(fontsize=8)
    axes[1].plot(steps, history["temperature_weighted"], label="λ_T L_T")
    axes[1].plot(steps, history["flux_weighted"], label="λ_q L_q")
    axes[1].set_yscale("symlog", linthresh=1e-16)
    axes[1].legend(fontsize=8)
    axes[2].plot(steps, history["parameter_grad_norm"], color="tab:purple")
    axes[2].axhline(1.0, color="black", linewidth=0.7, linestyle="--")
    axes[2].set_ylabel("норма градиента")
    for axis in axes:
        axis.set_xlabel("шаг")
        axis.grid(True, alpha=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
