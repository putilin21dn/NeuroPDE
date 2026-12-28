"""Сравнение парных разностей E4.13. Одна точка — среднее d = A − D, усы — интервал Стьюдента."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_paired_intervals(rows: list[dict[str, object]], path: Path, title: str) -> None:
    """Горизонтальные интервалы среднего парного сдвига. Ноль — отсутствие сдвига A относительно D."""
    if not rows:
        raise ValueError("paired interval figure needs at least one row")
    means = np.asarray([float(row["mean"]) for row in rows], dtype=np.float64)
    low = np.asarray([float(row["low"]) for row in rows], dtype=np.float64)
    high = np.asarray([float(row["high"]) for row in rows], dtype=np.float64)
    if np.any(low > means) or np.any(high < means):
        raise ValueError("interval bounds must surround the paired mean")
    y_axis = np.arange(means.size)
    figure, axis = plt.subplots(figsize=(9.0, 0.42 * means.size + 1.4))
    axis.errorbar(means, y_axis, xerr=np.vstack((means - low, high - means)), fmt="o", capsize=3, markersize=4)
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_yticks(y_axis)
    axis.set_yticklabels([str(row["label"]) for row in rows])
    axis.set_xlabel("d = A − D")
    axis.set_title(title)
    axis.grid(True, axis="x", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
