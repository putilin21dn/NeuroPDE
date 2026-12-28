"""Графики серии 8: восстановленная ``k_i(T)`` и чувствительность.

    python -m thermal_protection.experiments.exp8_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    conductivity_kelvin_grid,
    pack_coefficients,
    physical_conductivity,
    table_problem,
    with_conductivity,
)
from thermal_protection.physics.layered_heating import tps_problem

ROOT = Path(__file__).resolve().parent / "E8"
FIGURES = ROOT / "figures"
SEEDS = (0, 1, 2)
TRUTH = table_problem(CHOSEN_DEGREES)
TABLE = tps_problem()


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=160)
    plt.close(figure)
    print(FIGURES / name)


def recovered_problem(coefficients: dict[str, list[float]], resistance: float):
    packed = np.concatenate((coefficients["tile"], coefficients["pad"]))
    return with_conductivity(TRUTH, packed, resistance)


def plot_layer(axis, layer: str, scenario: str, resistance: float) -> None:
    kelvin = conductivity_kelvin_grid(layer)
    truth_material = TRUTH.material_1 if layer == "tile" else TRUTH.material_2
    table_material = TABLE.material_1 if layer == "tile" else TABLE.material_2
    axis.plot(kelvin, physical_conductivity(TRUTH, truth_material, kelvin), color="black", linewidth=2, label="истина серии 8")
    axis.plot(
        kelvin,
        physical_conductivity(TABLE, table_material, kelvin),
        color="black",
        linestyle="--",
        linewidth=1,
        label="полином серии 5",
    )
    for seed in SEEDS:
        classic = json.loads((ROOT / "classic" / scenario / f"seed_{seed}.json").read_text(encoding="utf-8"))
        problem = recovered_problem(classic["fit"]["coefficients"], resistance)
        material = problem.material_1 if layer == "tile" else problem.material_2
        axis.plot(
            kelvin,
            physical_conductivity(TRUTH, material, kelvin),
            color="tab:blue",
            alpha=0.8,
            label="конечные объёмы" if seed == 0 else None,
        )
        pinn_path = ROOT / "pinn" / scenario / f"seed_{seed}" / "metrics.json"
        if pinn_path.is_file():
            payload = json.loads(pinn_path.read_text(encoding="utf-8"))
            problem = recovered_problem(payload["training"]["coefficients"], resistance)
            material = problem.material_1 if layer == "tile" else problem.material_2
            axis.plot(
                kelvin,
                physical_conductivity(TRUTH, material, kelvin),
                color="tab:orange",
                alpha=0.8,
                label="PINN" if seed == 0 else None,
            )
    axis.set_xlabel("T, К")
    axis.set_ylabel("k, Вт/(м·К)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)


def conductivity_figure() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    cases = (
        ("R0e+00_noise0.5", 0.0, "R_c = 0, шум 0.5 К"),
        ("R1e-02_noise0.5", 1e-2, "R_c = 10⁻², шум 0.5 К"),
    )
    for column, (scenario, resistance, title) in enumerate(cases):
        plot_layer(axes[0, column], "tile", scenario, resistance)
        plot_layer(axes[1, column], "pad", scenario, resistance)
        axes[0, column].set_title(f"Плитка, {title}")
        axes[1, column].set_title(f"SIP, {title}")
    save(figure, "e8_conductivity.png")


def identifiability_figure() -> None:
    payload = json.loads((ROOT / "identifiability.json").read_text(encoding="utf-8"))
    figure, axis = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    labels, tile_lead, pad_lead = [], [], []
    for row in payload["rows"]:
        if row["resistance"] != 0.0 or not row["layout"].startswith("2:"):
            continue
        labels.append(f"{row['tile_degree']}/{row['pad_degree']}")
        leading = row["noise_only"]["max_leading_relative_sigma"]
        tile_lead.append(100.0 * leading["tile"])
        pad_lead.append(100.0 * leading["pad"])
    x = np.arange(len(labels))
    axis.bar(x - 0.18, tile_lead, 0.36, label="старший коэффициент плитки", color="tab:blue")
    axis.bar(x + 0.18, pad_lead, 0.36, label="старший коэффициент SIP", color="tab:orange")
    axis.axhline(50.0, color="black", linestyle="--", linewidth=1, label="порог протокола 50 %")
    axis.set_xticks(x, labels)
    axis.set_xlabel("степень полинома: плитка / SIP")
    axis.set_ylabel("линейная погрешность, %")
    axis.set_yscale("log")
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8)
    save(figure, "e8_identifiability.png")


if __name__ == "__main__":
    identifiability_figure()
    conductivity_figure()
