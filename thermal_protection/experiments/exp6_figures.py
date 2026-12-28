"""Графики серии 6 по сохранённым результатам.

    python -m thermal_protection.experiments.exp6_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "E6"
FIGURES = ROOT / "figures"
SEEDS = (0, 1, 2)


def pinn_errors(tag: str, scenario: str) -> list[float]:
    paths = [ROOT / tag / scenario / f"seed_{seed}" / "metrics.json" for seed in SEEDS]
    return [json.loads(path.read_text(encoding="utf-8"))["metrics"]["relative_error"] for path in paths]


def classic_errors(key: str, scenario: str) -> list[float]:
    payloads = [
        json.loads((ROOT / "classic" / scenario / f"seed_{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS
    ]
    return [payload[key]["resistance"] / payload["truth"]["resistance"] - 1.0 for payload in payloads]


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=160)
    plt.close(figure)
    print(FIGURES / name)


def noise_figure() -> None:
    """Свойства известны точно: ошибка R_c для трёх сопротивлений и трёх уровней шума."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for axis, resistance in zip(axes, ("3e-03", "1e-02", "3e-02"), strict=True):
        for offset, label, color, errors in (
            (-0.12, "конечные объёмы", "tab:blue", lambda name: classic_errors("known_properties", name)),
            (0.12, "PINN", "tab:orange", lambda name: pinn_errors("pinn", name)),
        ):
            for position, noise in enumerate(("0", "0.5", "2")):
                values = 100.0 * np.array(errors(f"R{resistance}_noise{noise}"))
                axis.plot(
                    np.full(len(SEEDS), position + offset), values, "o", color=color, alpha=0.75,
                    label=label if position == 0 else None,
                )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(range(3), ["0", "0.5", "2"])
        axis.set(title=f"R_c = {float(resistance):g} м²·К/Вт", xlabel="шум датчиков, К")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("ошибка R_c, %")
    axes[0].legend()
    save(figure, "e6_noise.png")


def property_figure() -> None:
    """Настоящие свойства отличаются от номинальных: фиксированные и уточняемые свойства."""
    scenarios = {
        "R1e-02_noise0.5": "свойства верны",
        "R1e-02_noise0.5_tile_k+18": "k плитки +18 %",
        "R1e-02_noise0.5_pad_k+10": "k SIP +10 %",
    }
    methods = (
        ("конечные объёмы, свойства фиксированы", "tab:blue", "o", lambda name: classic_errors("known_properties", name)),
        ("PINN, свойства фиксированы", "tab:orange", "o", lambda name: pinn_errors("pinn", name)),
        ("конечные объёмы, свойства уточняются", "tab:blue", "D", lambda name: classic_errors("fitted_properties", name)),
        ("PINN, свойства уточняются", "tab:orange", "D", lambda name: pinn_errors("pinn_joint", name)),
    )
    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for index, (label, color, marker, errors) in enumerate(methods):
        for position, name in enumerate(scenarios):
            axis.plot(
                np.full(len(SEEDS), position + 0.15 * (index - 1.5)), 100.0 * np.array(errors(name)), marker,
                color=color, markerfacecolor=color if marker == "o" else "white", label=label if position == 0 else None,
            )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_yscale("symlog", linthresh=10.0)
    axis.set_yticks([-50, -10, -5, 0, 5, 10, 100, 300], ["-50", "-10", "-5", "0", "5", "10", "100", "300"])
    axis.set_ylim(-80.0, 1500.0)
    axis.set_xticks(range(3), list(scenarios.values()))
    axis.set_ylabel("ошибка R_c, %")
    axis.set_title("R_c = 0.01 м²·К/Вт, шум 0.5 К")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    save(figure, "e6_properties.png")


def convergence_figure(seed: int = 0) -> None:
    """R_c по внешним шагам LBFGS; пунктир — бюджет серии 5."""
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for color, resistance in zip(("C0", "C1", "C2"), ("3e-03", "1e-02", "3e-02"), strict=True):
        with np.load(ROOT / "pinn" / f"R{resistance}_noise0.5" / f"seed_{seed}" / "fields.npz") as data:
            trajectory = data["trajectory"][6000:]
        axis.plot(
            np.arange(1, trajectory.size + 1), 100.0 * (trajectory / float(resistance) - 1.0), color=color,
            label=f"R_c = {float(resistance):g}",
        )
    axis.axvline(40, color="black", linestyle="--", linewidth=1, label="бюджет серии 5")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set(xlabel="внешний шаг LBFGS", ylabel="ошибка R_c, %")
    axis.grid(alpha=0.3)
    axis.legend()
    save(figure, "e6_convergence.png")


if __name__ == "__main__":
    noise_figure()
    property_figure()
    convergence_figure()
