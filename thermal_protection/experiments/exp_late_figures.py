"""Рисунки серий 9–14 по уже посчитанным результатам.

    python -m thermal_protection.experiments.exp_late_figures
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
    TABLE_DEGREES,
    conductivity_kelvin_grid,
    pack_coefficients,
    physical_conductivity,
    table_problem,
    with_conductivity,
)

EXPERIMENTS = Path(__file__).resolve().parent
TRUTH = table_problem(CHOSEN_DEGREES)
TABLE = table_problem(TABLE_DEGREES)
SEEDS = (0, 1, 2)


def save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path)


def plot_k(axis, layer: str, curves: list[tuple[str, object, str]]) -> None:
    kelvin = conductivity_kelvin_grid(layer)
    for label, problem, color in curves:
        material = problem.material_1 if layer == "tile" else problem.material_2
        axis.plot(kelvin, physical_conductivity(problem, material, kelvin), color=color, label=label)
    axis.set_xlabel("T, К")
    axis.set_ylabel("k, Вт/(м·К)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)


def e9_errors() -> None:
    classic = json.loads((EXPERIMENTS / "E9" / "classic_4sensors.json").read_text(encoding="utf-8"))
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    for axis, layer, title in ((axes[0], "tile", "Плитка"), (axes[1], "pad", "SIP")):
        for method, marker in (("classic", "o"), ("pinn", "s")):
            xs, ys = [], []
            for noise in (0.0, 0.5, 2.0):
                values = []
                if method == "classic":
                    values = [
                        100.0 * row[layer]
                        for row in classic
                        if row["resistance"] == 0.0 and row["noise"] == noise
                    ]
                else:
                    for seed in SEEDS:
                        path = (
                            EXPERIMENTS
                            / "E9"
                            / "pinn"
                            / f"no_curvature_s4_R0e+00_n{noise:g}"
                            / f"seed_{seed}"
                            / "metrics.json"
                        )
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        values.append(100.0 * payload["training"]["errors"][f"{layer}_rmse"])
                xs.extend([noise] * len(values))
                ys.extend(values)
            axis.scatter(xs, ys, marker=marker, label="конечные объёмы" if method == "classic" else "PINN")
        axis.set_title(title)
        axis.set_xlabel("шум, К")
        axis.set_ylabel("RMSE k, %")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    save(figure, EXPERIMENTS / "E9" / "figures" / "e9_errors.png")


def e10_curves() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    classic = json.loads(
        (EXPERIMENTS / "E10" / "classic" / "mismatch_s4_R0_n05" / "seed_0.json").read_text(encoding="utf-8")
    )
    recovered = with_conductivity(
        TRUTH,
        np.concatenate((classic["fit"]["coefficients"]["tile"], classic["fit"]["coefficients"]["pad"])),
        0.0,
    )
    plot_k(
        axes[0],
        "tile",
        [
            ("табличная степень 3", TABLE, "black"),
            ("полином степени 2", TRUTH, "tab:gray"),
            ("восстановление", recovered, "tab:blue"),
        ],
    )
    plot_k(
        axes[1],
        "pad",
        [
            ("табличная степень 2", TABLE, "black"),
            ("полином степени 1", TRUTH, "tab:gray"),
            ("восстановление", recovered, "tab:blue"),
        ],
    )
    axes[0].set_title("Плитка, данные степени 3")
    axes[1].set_title("SIP, данные степени 2")
    save(figure, EXPERIMENTS / "E10" / "figures" / "e10_mismatch.png")


def e11_curves() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    classic = json.loads((EXPERIMENTS / "E11" / "classic" / "common_n05" / "seed_0.json").read_text(encoding="utf-8"))
    recovered = with_conductivity(
        TRUTH,
        np.concatenate((classic["fit"]["coefficients"]["tile"], classic["fit"]["coefficients"]["pad"])),
        1e-2,
    )
    plot_k(axes[0], "tile", [("истина", TRUTH, "black"), ("восстановление", recovered, "tab:blue")])
    plot_k(axes[1], "pad", [("истина", TRUTH, "black"), ("восстановление", recovered, "tab:blue")])
    scale = classic["fit"]["capacity_scales"][0]
    axes[0].set_title(f"Плитка, множитель C {scale:.4f}")
    axes[1].set_title("SIP")
    save(figure, EXPERIMENTS / "E11" / "figures" / "e11_conductivity.png")


def e13_lcurve() -> None:
    payload = json.loads((EXPERIMENTS / "E13" / "lcurve.json").read_text(encoding="utf-8"))
    weights = [row["curvature_weight"] for row in payload["rows"]]
    misfit = [row["misfit_rms_kelvin"] for row in payload["rows"]]
    penalty = [row["curvature_penalty"] for row in payload["rows"]]
    figure, axis = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    axis.plot(penalty, misfit, marker="o")
    for weight, x, y in zip(weights, penalty, misfit, strict=True):
        axis.annotate(f"λ={weight:g}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    axis.set_xlabel("штраф кривизны")
    axis.set_ylabel("невязка, К")
    axis.set_ylim(0.49, 0.51)
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.grid(alpha=0.3)
    save(figure, EXPERIMENTS / "E13" / "figures" / "e13_lcurve.png")


def e14_ident() -> None:
    payload = json.loads((EXPERIMENTS / "E14" / "identifiability.json").read_text(encoding="utf-8"))
    labels = ["термопары", "приор C", "приор C1+C2", "поток", "поток C1+C2"]
    keys = ["k_r_c_temp", "k_r_c_prior", "k_r_layers_prior", "k_r_c_flux", "k_r_layers_flux"]
    values = [payload["reports"][key]["k_relative_rmse_sigma"]["tile"] * 100.0 for key in keys]
    colors = ["tab:orange" if not payload["allowed"][key] else "tab:blue" for key in keys]
    figure, axis = plt.subplots(figsize=(8.4, 4.2), layout="constrained")
    axis.bar(labels, values, color=colors)
    axis.axhline(5.0, color="black", linestyle="--", linewidth=1, label="порог 5 %")
    axis.set_yscale("log")
    axis.set_ylabel("линейная RMSE k плитки, %")
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8)
    save(figure, EXPERIMENTS / "E14" / "figures" / "e14_identifiability.png")


def e12_ident() -> None:
    payload = json.loads((EXPERIMENTS / "E12" / "identifiability.json").read_text(encoding="utf-8"))
    labels = ["k+R", "k+C", "k+R+C", "k+R+C1+C2"]
    keys = ["k_and_r", "k_and_c", "k_r_c", "k_r_layers"]
    values = [payload["reports"][key]["condition_number"] for key in keys]
    figure, axis = plt.subplots(figsize=(8.0, 4.2), layout="constrained")
    axis.bar(labels, values, color=["tab:blue", "tab:blue", "tab:orange", "tab:orange"])
    axis.axhline(1e4, color="black", linestyle="--", linewidth=1, label="порог 10⁴")
    axis.set_yscale("log")
    axis.set_ylabel("число обусловленности")
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8)
    save(figure, EXPERIMENTS / "E12" / "figures" / "e12_identifiability.png")


if __name__ == "__main__":
    e9_errors()
    e10_curves()
    e11_curves()
    e12_ident()
    e13_lcurve()
    e14_ident()
