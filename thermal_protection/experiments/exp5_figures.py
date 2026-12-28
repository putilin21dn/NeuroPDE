"""Графики серии 5 по сохранённым прогонам.

    python -m thermal_protection.experiments.exp5_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent / "E5"
FIGURES = ROOT / "figures"
RUNS = "runs_lbfgs200"
SEEDS = (0, 1, 2)


def load(case: str, seed: int) -> tuple[dict, dict[str, np.ndarray]]:
    directory = ROOT / RUNS / case / f"seed_{seed}"
    payload = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    with np.load(directory / "fields.npz") as data:
        return payload, {name: data[name] for name in data.files}


def metric(case: str, name: str) -> list[float]:
    return [load(case, seed)[0]["metrics"][name] for seed in SEEDS]


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=160)
    plt.close(figure)
    print(FIGURES / name)


def corner_figure(seed: int = 0) -> None:
    """Невязка несовместного и согласованного старта в одной шкале."""
    cases = {
        "E5.1_sine": "sin(πx), несовместный",
        "E5.1_sine_5_modes": "sin(πx) по 5 модам, согласованный",
        "E5.1_eigenmode": "Первая мода, согласованный",
    }
    fields = {case: load(case, seed)[1] for case in cases}
    top = max(float(np.abs(data["residual"]).max()) for data in fields.values())
    norm = LogNorm(vmin=top * 1e-5, vmax=top)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True, layout="constrained")
    for axis, (case, title) in zip(axes, cases.items(), strict=True):
        data = fields[case]
        image = axis.pcolormesh(
            data["x"], data["t"], np.maximum(np.abs(data["residual"]), norm.vmin), norm=norm, cmap="magma", rasterized=True
        )
        axis.set(title=title, xlabel="x")
    axes[0].set_ylabel("t")
    figure.colorbar(image, ax=axes, label="|невязка уравнения|")
    save(figure, "e5_1_residual.png")


def sensitivity_figure() -> None:
    """Ошибка в зависимости от контраста и наклона k(T); точки — отдельные seed."""
    contrast = {2: "E5.5_c2_b0.5", 5: "E5.5_c5_b0.5", 20: "E5.5_c20_b0.5"}
    slope = {0.0: "E5.2_heating_const_k", 0.5: "E5.5_c5_b0.5", 1.0: "E5.5_c5_b1"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for axis, cases, label in (
        (axes[0], contrast, "контраст k₂/k₁ при β = 0.5"),
        (axes[1], slope, "наклон β при k₂/k₁ = 5"),
    ):
        for name, title, color in (
            ("relative_l2", "температура, отн. L2", "tab:blue"),
            ("interface_flux_rmse_over_scale", "поток на стыке, RMSE / макс.", "tab:orange"),
        ):
            values = np.array([metric(case, name) for case in cases.values()])
            axis.plot(range(len(cases)), np.median(values, axis=1), "-", color=color, label=f"{title} (медиана)")
            for column in range(values.shape[1]):
                axis.plot(range(len(cases)), values[:, column], "o", color=color, alpha=0.6)
        axis.set_xticks(range(len(cases)), [str(key) for key in cases])
        axis.set(xlabel=label, yscale="log")
        axis.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("ошибка")
    axes[1].legend(fontsize=8)
    save(figure, "e5_5_sensitivity.png")


def tps_figure(seed: int = 0) -> None:
    """Температура пакета в кельвинах и поток на стыке."""
    payload, data = load("E5.4_li900_sip", seed)
    info = payload["info"]
    minutes = data["t"] * info["duration_seconds"] / 60.0
    interface = info["tile_mm"] / (info["tile_mm"] + info["pad_mm"])

    def kelvin(values: np.ndarray) -> np.ndarray:
        return info["initial_kelvin"] + info["temperature_scale_kelvin"] * values

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for index, depth in enumerate((0.0, 0.1, 0.25, 0.5, interface)):
        column = int(np.argmin(np.abs(data["x"] - depth)))
        label = f"{data['x'][column] * info['length_m'] * 1e3:.1f} мм"
        axes[0].plot(minutes, kelvin(data["target"][:, column]), color=f"C{index}", label=label)
        axes[0].plot(minutes, kelvin(data["predicted"][:, column]), "--", color="black", linewidth=1)
    axes[0].set(xlabel="время, мин", ylabel="T, К", title="Сплошные — конечные объёмы, пунктир — PINN")
    axes[0].legend(title="глубина", fontsize=8)
    axes[1].plot(minutes, data["flux_fd"], label="конечные объёмы")
    axes[1].plot(minutes, data["flux_1"], "--", label="PINN, плитка")
    axes[1].plot(minutes, data["flux_2"], ":", label="PINN, SIP")
    axes[1].set(xlabel="время, мин", ylabel="k ∂T/∂x, безразмерный", title="Поток на стыке")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.3)
    save(figure, "e5_4_li900_sip.png")


if __name__ == "__main__":
    corner_figure()
    sensitivity_figure()
    tps_figure()
