"""Серия 6, шаги 2–4: восстановление ``R_c`` по двум термопарам.

    python -m thermal_protection.experiments.exp6_contact_resistance classic
    python -m thermal_protection.experiments.exp6_contact_resistance pinn --seed 0
    python -m thermal_protection.experiments.exp6_contact_resistance summary

Готовые прогоны не пересчитываются, если не передан ``--force``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from thermal_protection.experiments.exp6_identifiability import MID_PAD, NEAR_TILE, TIMES
from thermal_protection.inverse.contact_resistance import contact_problem
from thermal_protection.inverse.estimators import fit_finite_volume, fit_pinn, synthetic_measurements
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate

ROOT = Path(__file__).resolve().parent / "E6"
SEEDS = (0, 1, 2)
SENSORS = (NEAR_TILE, MID_PAD)
# При 40 шагах, как в серии 5, R_c ещё не устанавливается: на пробных прогонах
# он перестаёт меняться после 100-120 шагов.
LBFGS_STEPS = 200


@dataclass(frozen=True)
class Scenario:
    """``log_scales`` — настоящие свойства относительно номинальных; методы о них не знают."""

    resistance: float
    noise_kelvin: float
    log_scales: dict[str, float] = field(default_factory=dict)


SCENARIOS = {
    f"R{resistance:.0e}_noise{noise:g}": Scenario(resistance, noise)
    for resistance in (3e-3, 1e-2, 3e-2)
    for noise in (0.0, 0.5, 2.0)
}
SCENARIOS["R1e-02_noise0.5_tile_k+18"] = Scenario(1e-2, 0.5, {"tile_k": math.log(1.18)})
SCENARIOS["R1e-02_noise0.5_pad_k+10"] = Scenario(1e-2, 0.5, {"pad_k": math.log(1.10)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 6")
    parser.add_argument("phase", choices=("classic", "pinn", "summary"))
    parser.add_argument("--scenario", action="append", choices=tuple(SCENARIOS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="pinn", help="каталог прогонов PINN; для пробных запусков указать другой")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fit-properties", action="store_true", help="PINN уточняет и свойства; каталог pinn_joint")
    parser.add_argument("--lbfgs", type=int, default=LBFGS_STEPS, help="внешних шагов LBFGS по 20 итераций")
    arguments = parser.parse_args()
    names = arguments.scenario or list(SCENARIOS)
    if arguments.fit_properties and arguments.tag == "pinn":
        arguments.tag = "pinn_joint"
    if arguments.phase == "classic":
        jobs = [(name, seed, arguments.force) for name in names for seed in SEEDS]
        with ProcessPoolExecutor(arguments.workers) as pool:
            for line in pool.map(run_classic, *zip(*jobs, strict=True)):
                print(line, flush=True)
    elif arguments.phase == "pinn":
        for name in names:
            run_pinn(name, arguments.seed, arguments.tag, arguments.force, arguments.lbfgs, arguments.fit_properties)
    else:
        summarize(arguments.tag)


def measurements(name: str, seed: int):
    scenario = SCENARIOS[name]
    return synthetic_measurements(
        scenario.resistance, SENSORS, TIMES, scenario.noise_kelvin, seed, scenario.log_scales
    )


def run_classic(name: str, seed: int, force: bool) -> str:
    path = ROOT / "classic" / name / f"seed_{seed}.json"
    if path.is_file() and not force:
        return f"{name} seed {seed} уже посчитан"
    data = measurements(name, seed)
    result = {
        "scenario": name, "seed": seed, "truth": asdict(SCENARIOS[name]),
        "known_properties": fit_finite_volume(data, fit_properties=False),
        "fitted_properties": fit_finite_volume(data, fit_properties=True),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    truth = SCENARIOS[name].resistance
    return f"{name} seed {seed}: " + ", ".join(
        f"{key} {result[key]['resistance'] / truth - 1.0:+.2%} (σ {result[key]['relative_sigma']:.2%})"
        for key in ("known_properties", "fitted_properties")
    )


def run_pinn(name: str, seed: int, tag: str, force: bool, lbfgs_steps: int, fit_properties: bool) -> None:
    directory = ROOT / tag / name / f"seed_{seed}"
    if (directory / "metrics.json").is_file() and not force:
        print(f"{name} seed {seed} уже посчитан", flush=True)
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    scenario, config = SCENARIOS[name], TrainConfig(lbfgs_steps=lbfgs_steps)
    print(f"старт {name} seed {seed}", flush=True)
    data = measurements(name, seed)
    layer_1, layer_2, history, trajectory, report = fit_pinn(data, config, seed, device, fit_properties)
    problem = contact_problem(scenario.resistance, scenario.log_scales)
    reference = solve_nonlinear_two_layer(problem, 540, 2001)
    metrics, arrays = evaluate(layer_1, layer_2, problem, reference, device, stride=5)
    # Остальные метрики evaluate считают контакт идеальным и здесь не имеют смысла.
    kept = {key: metrics[key] for key in ("relative_l2", "rmse", "max_abs", "relative_l2_layer_1", "relative_l2_layer_2")}
    kept["resistance_drift_last_20_steps"] = float(np.ptp(trajectory[-20:]) / report["resistance"])
    kept["relative_error"] = report["resistance"] / scenario.resistance - 1.0
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "fields.npz", history=history, trajectory=trajectory, measured=data.kelvin, times=data.times,
        **{key: arrays[key] for key in ("x", "t", "predicted", "target", "flux_1", "flux_2", "flux_fd")},
    )
    torch.save({"layer_1": layer_1.state_dict(), "layer_2": layer_2.state_dict()}, directory / "checkpoint.pt")
    payload = {
        "scenario": name, "seed": seed, "truth": asdict(scenario), "torch": torch.__version__,
        "config": asdict(config), "training": report, "metrics": kept,
    }
    (directory / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"готово {name} seed {seed}: R {report['resistance']:.3e} ({kept['relative_error']:+.2%}), "
        f"L2 {kept['relative_l2']:.2e}, {report['seconds']:.0f} с",
        flush=True,
    )


def summarize(tag: str) -> None:
    summary = {}
    for name, scenario in SCENARIOS.items():
        row: dict[str, list[float]] = {}
        for seed in SEEDS:
            classic = ROOT / "classic" / name / f"seed_{seed}.json"
            if classic.is_file():
                payload = json.loads(classic.read_text(encoding="utf-8"))
                for key in ("known_properties", "fitted_properties"):
                    row.setdefault(key, []).append(payload[key]["resistance"] / scenario.resistance - 1.0)
            pinn = ROOT / tag / name / f"seed_{seed}" / "metrics.json"
            if pinn.is_file():
                payload = json.loads(pinn.read_text(encoding="utf-8"))
                row.setdefault("pinn", []).append(payload["metrics"]["relative_error"])
                row.setdefault("pinn_relative_l2", []).append(payload["metrics"]["relative_l2"])
                row.setdefault("pinn_seconds", []).append(payload["training"]["seconds"])
        if row:
            summary[name] = row
            print(name, "|", " | ".join(
                f"{key}: " + ", ".join(f"{value:+.2%}" for value in row[key])
                + f" (медиана модуля {statistics.median(map(abs, row[key])):.2%})"
                for key in ("known_properties", "fitted_properties", "pinn") if key in row
            ))
    (ROOT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
