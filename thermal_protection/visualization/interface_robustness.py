"""Разброс seed эксперимента 4.12. Каждая панель — одна метрика одной сетки."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_seed_spread(
    panels: list[dict[str, object]],
    path: Path,
    title: str,
) -> None:
    """Точки seed и усы в одно стандартное отклонение.

    ``panels`` — список словарей ``title``, ``series`` и необязательного
    ``control``. ``series`` отображает подпись варианта в сводку с полями
    ``values``, ``mean`` и ``std``. Контроль рисуется горизонтальной линией:
    у него нет повторных seed.
    """
    if not panels:
        raise ValueError("spread figure needs at least one panel")
    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 3.6 * rows), squeeze=False)
    flat = axes.ravel()
    for axis, panel in zip(flat, panels, strict=False):
        _draw_panel(axis, panel)
    for axis in flat[len(panels) :]:
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_history_overlay(histories: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    """Полная потеря по seed. Варианты не рисуются на одной оси."""
    if not histories:
        raise ValueError("history overlay is empty")
    figure, axes = plt.subplots(1, len(histories), figsize=(5.2 * len(histories), 3.8), squeeze=False)
    for axis, (name, series) in zip(axes[0], histories.items(), strict=True):
        for label, values in series.items():
            axis.plot(np.arange(values.size), values, linewidth=1.1, label=label)
        axis.set_yscale("log")
        axis.set_title(name)
        axis.set_xlabel("шаг")
        axis.set_ylabel("полная потеря")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _draw_panel(axis: plt.Axes, panel: dict[str, object]) -> None:
    series = panel["series"]
    if not isinstance(series, dict) or not series:
        raise ValueError("panel series is empty")
    labels = list(series)
    for index, label in enumerate(labels):
        row = series[label]
        values = np.asarray(row["values"], dtype=np.float64)
        mean = float(row["mean"])
        std = float(row["std"])
        axis.errorbar(index, mean, yerr=std, fmt="o", capsize=4, markersize=5)
        axis.scatter(np.full(values.shape, index), values, s=18, zorder=3)
    control = panel.get("control")
    if control is not None:
        axis.axhline(float(control), color="black", linewidth=0.8, linestyle="--", label="C")
        axis.legend(fontsize=7)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels)
    axis.set_title(str(panel["title"]))
    axis.grid(True, axis="y", alpha=0.3)
