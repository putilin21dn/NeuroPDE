"""Рисунки эксперимента 4.8: каналы, окна потока и чувствительность."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_flux_windows(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("label")) for row in rows]
    values = [float(row["flux_rmse_vs_fd"]) if row.get("flux_rmse_vs_fd") is not None else np.nan for row in rows]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(labels, [value if np.isfinite(value) else 0.0 for value in values], color="tab:orange")
    axis.set_yscale("log")
    axis.set_ylabel("RMSE потока")
    axis.set_title("Ошибка потока по временным окнам")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_grouped_metric(
    runs: list[dict[str, object]],
    collection: str,
    key: str,
    path: Path,
    title: str,
    ylabel: str,
) -> None:
    present = [run for run in runs if isinstance(run.get(collection), list)]
    if len(present) < 2:
        return
    labels: list[str] = []
    for run in present:
        items = run.get(collection)
        assert isinstance(items, list)
        for item in items:
            if isinstance(item, dict) and str(item.get("label")) not in labels:
                labels.append(str(item.get("label")))
    if not labels:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 4.6))
    positions = np.arange(len(labels))
    width = 0.8 / len(present)
    for index, run in enumerate(present):
        lookup = {}
        items = run.get(collection)
        assert isinstance(items, list)
        for item in items:
            if isinstance(item, dict):
                lookup[str(item.get("label"))] = item.get(key)
        values = [float(lookup[label]) if lookup.get(label) is not None else np.nan for label in labels]
        axis.bar(positions + (index - 0.5 * len(present) + 0.5) * width, [value if np.isfinite(value) else 0.0 for value in values], width=width, label=str(run.get("label")))
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_yscale("log")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_sensitivity(curves: dict[str, np.ndarray], path: Path) -> None:
    if "t" not in curves:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    time = np.asarray(curves["t"], dtype=np.float64)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    _lines(
        axes[0],
        time,
        (
            ("τ_linear", curves.get("temperature_rmse_tau_linear")),
            ("τ_log", curves.get("temperature_rmse_tau_log")),
        ),
        "RMSE изменения T",
        "Сдвиг канала на 0.05, температура",
    )
    _lines(
        axes[1],
        time,
        (
            ("τ_linear", curves.get("network_rmse_tau_linear")),
            ("τ_log", curves.get("network_rmse_tau_log")),
        ),
        "RMSE изменения N",
        "Тот же сдвиг, отклик сети",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_column_norms(initial: dict[str, dict[str, float]], trained: dict[str, dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = ("x", "tau_linear", "tau_log")
    labels = ("x", "τ_linear", "τ_log")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for axis, side, title in zip(axes, ("layer_1", "layer_2"), ("Слой 1", "Слой 2"), strict=True):
        before = initial.get(side, {})
        after = trained.get(side, {})
        positions = np.arange(len(names))
        axis.bar(positions - 0.18, [float(before.get(name, np.nan)) for name in names], width=0.36, label="старт")
        axis.bar(positions + 0.18, [float(after.get(name, np.nan)) for name in names], width=0.36, label="после обучения")
        axis.set_xticks(positions, labels)
        axis.set_title(title)
        axis.set_ylabel("норма столбца")
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _lines(axis: plt.Axes, time: np.ndarray, series: tuple[tuple[str, np.ndarray | None], ...], ylabel: str, title: str) -> None:
    for label, values in series:
        if values is None:
            continue
        axis.plot(time, np.asarray(values, dtype=np.float64), label=label)
    axis.set_xscale("log")
    axis.set_xlabel("t")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(fontsize=8)
