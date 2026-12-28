"""Рисунки интегрального баланса и сравнения постановок."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.training.conservative import ConservativeHistory


def save_conservation_figures(
    directory: Path,
    conservation: dict[str, object],
    history: ConservativeHistory | None,
) -> list[str]:
    """Сохранить диагностики, которых нет на полевых рисунках эксперимента 4."""
    directory.mkdir(parents=True, exist_ok=True)
    volumes = conservation["volumes"]
    assert isinstance(volumes, dict)
    energy = conservation["energy"]
    assert isinstance(energy, list)
    names = [
        _bars(
            volumes,
            "dx",
            "specific",
            "Δx",
            "RMSE удельного интегрального остатка",
            directory / "weak_by_dx.png",
        ),
        _bars(
            volumes,
            "dt",
            "specific",
            "Δt",
            "RMSE удельного интегрального остатка",
            directory / "weak_by_dt.png",
        ),
        _strong_versus_weak(volumes, directory / "strong_versus_weak.png"),
        _energy_figure(energy, directory / "global_energy.png", "global_raw", "Глобальный дисбаланс энергии"),
        _layer_energy(energy, directory / "layer_energy.png"),
    ]
    if history is not None and history.total:
        _loss_history(history, directory / "loss_history.png")
        names.append("loss_history.png")
    return names


def save_method_comparison(rows: list[dict[str, object]], path: Path) -> None:
    """Отношения к checkpoint 4.3 B. Первый ряд — этот checkpoint."""
    if len(rows) < 2:
        return
    labels = [str(row["label"]) for row in rows]
    reference = rows[0]["score_inputs"]
    assert isinstance(reference, dict)
    keys = (
        ("relative_l2", "отн. L2"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("mean_residual_rmse", "strong RMSE"),
        ("late_relative_l2", "поздняя L2"),
        ("global_energy_error", "энергия"),
        ("weak_rmse", "weak RMSE"),
    )
    figure, axis = plt.subplots(figsize=(11.5, 4.8))
    positions = np.arange(len(labels))
    width = 0.12
    for index, (key, label) in enumerate(keys):
        base = float(reference.get(key, 0.0))
        if base <= 0.0:
            continue
        ratios = [float(row["score_inputs"][key]) / base for row in rows]
        axis.bar(positions + (index - 2.5) * width, ratios, width=width, label=label)
    axis.axhline(1.0, color="black", linewidth=0.8)
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylabel("отношение к E4.3 B")
    axis.set_title("Постановки относительно checkpoint с жёстким начальным условием")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(fontsize=8, ncol=3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _bars(volumes: dict[str, np.ndarray], key: str, value_key: str, xlabel: str, ylabel: str, path: Path) -> str:
    groups = _grouped_rmse(volumes[key], volumes[value_key])
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    labels = [f"{item[0]:.4g}" for item in groups]
    axis.bar(np.arange(len(groups)), [item[1] for item in groups], color="steelblue")
    axis.set_xticks(np.arange(len(groups)), labels, rotation=20, ha="right")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(ylabel)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _strong_versus_weak(volumes: dict[str, np.ndarray], path: Path) -> str:
    weak = np.abs(np.asarray(volumes["specific"], dtype=np.float64))
    strong = np.asarray(volumes["strong_rmse"], dtype=np.float64)
    distance = np.asarray(volumes["distance"], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(6.4, 5.4))
    axis.scatter(weak, strong, c=distance, s=18, cmap="viridis")
    limit = float(max(np.max(weak), np.max(strong), 1e-8))
    axis.plot([1e-8, limit], [1e-8, limit], color="black", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("|удельный интегральный остаток|")
    axis.set_ylabel("RMSE точечной невязки внутри объёма")
    axis.set_title("Интеграл против локальной невязки")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _energy_figure(energy: list[dict[str, float]], path: Path, key: str, title: str) -> str:
    labels = [f"[{row['t_a']:g}, {row['t_b']:g}]" for row in energy]
    values = [abs(float(row[key])) for row in energy]
    figure, axis = plt.subplots(figsize=(9.2, 4.6))
    axis.bar(np.arange(len(values)), values, color="darkred")
    axis.set_xticks(np.arange(len(values)), labels, rotation=25, ha="right")
    axis.set_ylabel("|дисбаланс|")
    axis.set_title(title)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _layer_energy(energy: list[dict[str, float]], path: Path) -> str:
    labels = [f"[{row['t_a']:g}, {row['t_b']:g}]" for row in energy]
    positions = np.arange(len(energy))
    figure, axis = plt.subplots(figsize=(9.2, 4.6))
    axis.bar(positions - 0.15, [abs(float(row["layer_1_raw"])) for row in energy], width=0.3, label="слой 1")
    axis.bar(positions + 0.15, [abs(float(row["layer_2_raw"])) for row in energy], width=0.3, label="слой 2")
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set_ylabel("|дисбаланс слоя|")
    axis.set_title("Баланс энергии каждого слоя")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def _loss_history(history: ConservativeHistory, path: Path) -> None:
    epochs = np.arange(len(history.total))
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    series = (
        ("взвешенная сумма", history.total),
        ("weak", history.weak),
        ("strong", history.strong),
        ("границы", history.boundary),
        ("стык температуры", history.interface_temperature),
        ("стык потока", history.interface_flux),
    )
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


def _grouped_rmse(keys: np.ndarray, values: np.ndarray) -> list[tuple[float, float]]:
    unique = sorted(set(np.round(np.asarray(keys, dtype=np.float64), decimals=8).tolist()))
    rows = []
    for item in unique:
        mask = np.isclose(np.asarray(keys, dtype=np.float64), item)
        chosen = np.asarray(values, dtype=np.float64)[mask]
        rows.append((float(item), float(np.sqrt(np.mean(chosen**2)))))
    return rows


def _positive(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.maximum(array, 1e-16)
