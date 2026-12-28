"""График серии 7: восстановленные профили ``R_c(y)``.

    python -m thermal_protection.experiments.exp7_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.experiments.exp7_debond import ROOT, SCENARIOS
from thermal_protection.inverse.debond import NODES_MM, SENSOR_Y_MM, WIDTH_MM

PANELS = (
    ("wide50", "Дефект 50 мм", ("classic_fixed", "pinn_fixed", "columns_fixed")),
    ("hidden14", "Дефект 14 мм между датчиками", ("classic_fixed", "pinn_fixed", "pinn_heavy_fixed", "columns_fixed")),
    ("none", "Целый стык", ("classic_fixed", "pinn_fixed", "pinn_heavy_fixed", "columns_fixed")),
    ("hidden14_tile_k+18", "Дефект 14 мм, k плитки +18 %, свойства уточняются", ("classic_fitted", "pinn_fitted")),
)
STYLE = {
    "classic": ("конечные объёмы, 2D", "tab:blue"),
    "pinn": ("PINN", "tab:orange"),
    "pinn_heavy": ("PINN, вес уравнений ×100", "tab:red"),
    "columns": ("по столбцам, 1D", "tab:green"),
}


def main() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True, layout="constrained")
    y = np.linspace(0.0, WIDTH_MM, 800)
    for axis, (name, title, methods) in zip(axes.flat, PANELS, strict=True):
        axis.plot(y, 1e3 * SCENARIOS[name].resistance(y), color="black", linewidth=2, label="истина")
        for method in methods:
            text, color = STYLE[method.rsplit("_", 1)[0]]
            for index, path in enumerate(sorted((ROOT / method / name).glob("seed_*.json"))):
                logs = json.loads(path.read_text(encoding="utf-8"))["log_resistance"]
                axis.plot(
                    y, 1e3 * np.exp(np.interp(y, NODES_MM, logs)), color=color, alpha=0.7, linewidth=1.2,
                    label=text if index == 0 else None,
                )
        axis.plot(SENSOR_Y_MM, np.full(SENSOR_Y_MM.size, 1.0), "k^", markersize=5, label="датчики")
        axis.axhline(10.0, color="gray", linestyle=":", linewidth=1)
        axis.set(title=title, yscale="log")
        axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel("y вдоль стыка, мм")
    for axis in axes[:, 0]:
        axis.set_ylabel("R_c, 10⁻³ м²·К/Вт")
    axes[0, 1].legend(fontsize=8, loc="upper left")
    folder = ROOT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / "e7_profiles.png", dpi=160)
    print(folder / "e7_profiles.png")


if __name__ == "__main__":
    main()
