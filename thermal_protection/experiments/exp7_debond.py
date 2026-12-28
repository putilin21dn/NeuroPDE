"""Серия 7: место и размер отслоения по решётке термопар (двумерная задача).

    python -m thermal_protection.experiments.exp7_debond data
    python -m thermal_protection.experiments.exp7_debond classic
    python -m thermal_protection.experiments.exp7_debond columns
    python -m thermal_protection.experiments.exp7_debond pinn --seed 0
    python -m thermal_protection.experiments.exp7_debond summary

Готовые результаты не пересчитываются, если не передан ``--force``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from thermal_protection.inverse.debond import (
    DATA_GRID,
    FIT_GRID,
    NODES_MM,
    SENSOR_DEPTHS_MM,
    SENSOR_Y_MM,
    TIMES,
    Debond,
    fit_classic,
    profile_metrics,
    readings,
)

ROOT = Path(__file__).resolve().parent / "E7"
SEEDS = (0, 1, 2)
NOISE_KELVIN = 0.5

# wide — над дефектом несколько датчиков; hidden — дефект целиком между датчиками.
SCENARIOS = {
    "wide50": Debond(85.0, 50.0),
    "hidden14": Debond(95.25, 14.0),
    "none": Debond(),
    "wide50_tile_k+18": Debond(85.0, 50.0, log_scales={"tile_k": math.log(1.18)}),
    "hidden14_tile_k+18": Debond(95.25, 14.0, log_scales={"tile_k": math.log(1.18)}),
}


# Обучение дорогое: у PINN только эти сочетания (случай, уточнять ли свойства).
PINN_RUNS = (("hidden14", False), ("wide50", False), ("none", False), ("hidden14_tile_k+18", True))


def label(fit_properties: bool) -> str:
    return "fitted" if fit_properties else "fixed"


def clean_readings(name: str, force: bool = False) -> np.ndarray:
    path = ROOT / "data" / f"{name}.npy"
    if not path.is_file() or force:
        truth = SCENARIOS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, readings(truth.resistance, truth.log_scales, DATA_GRID))
    return np.load(path)


def measurements(name: str, seed: int) -> np.ndarray:
    clean = clean_readings(name)
    return clean + NOISE_KELVIN * np.random.default_rng(seed).normal(size=clean.shape)


def store(method: str, name: str, seed: int, result: dict[str, object]) -> None:
    truth = SCENARIOS[name]
    result = {
        "scenario": name, "seed": seed, "noise_kelvin": NOISE_KELVIN, "truth": asdict(truth),
        "metrics": profile_metrics(np.asarray(result["log_resistance"]), truth), **result,
    }
    path = ROOT / method / name / f"seed_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    shown = {key: None if value is None else round(value, 4) for key, value in result["metrics"].items()}
    print(f"{method} {name} seed {seed}: {shown}, невязка {result['misfit_rms_kelvin']:.3f} К", flush=True)


def run_data(force: bool) -> None:
    healthy = readings(SCENARIOS["none"].resistance, None, FIT_GRID)
    for name, truth in SCENARIOS.items():
        started = time.perf_counter()
        clean = clean_readings(name, force)
        seconds = time.perf_counter() - started
        coarse = readings(truth.resistance, truth.log_scales, FIT_GRID)
        gap = float(np.sqrt(np.mean((clean - coarse) ** 2)))
        signal = np.abs(coarse - healthy).max(axis=0)
        print(f"{name}: {seconds:.0f} с, сетки расходятся на {gap:.3f} К")
        for (depth, _), row in zip(SENSOR_DEPTHS_MM, signal, strict=True):
            print(f"  отличие от целого стыка, глубина {depth} мм:", " ".join(f"{value:5.1f}" for value in row), "К")


def run_classic(workers: int, names: list[str], force: bool) -> None:
    with ProcessPoolExecutor(workers) as pool:
        for name in names:
            for seed in SEEDS:
                for fit_properties in (False, True):
                    method = f"classic_{label(fit_properties)}"
                    if (ROOT / method / name / f"seed_{seed}.json").is_file() and not force:
                        continue
                    started = time.perf_counter()
                    result = fit_classic(measurements(name, seed), NOISE_KELVIN, fit_properties, pool)
                    result["seconds"] = time.perf_counter() - started
                    store(method, name, seed, result)


def run_columns(names: list[str], force: bool) -> None:
    """Каждый столбец датчиков — отдельная одномерная задача серии 6, боковое тепло не учитывается."""
    from thermal_protection.inverse.contact_resistance import Sensor
    from thermal_protection.inverse.estimators import Measurements, fit_finite_volume

    sensors = tuple(Sensor(f"{depth}", depth, layer) for depth, layer in SENSOR_DEPTHS_MM)
    for name in names:
        for seed in SEEDS:
            if (ROOT / "columns_fixed" / name / f"seed_{seed}.json").is_file() and not force:
                continue
            data = measurements(name, seed)
            fits = [
                fit_finite_volume(Measurements(sensors, TIMES, data[:, :, column], NOISE_KELVIN), False)
                for column in range(SENSOR_Y_MM.size)
            ]
            logs = np.log([fit["resistance"] for fit in fits])
            store("columns_fixed", name, seed, {
                "nodes_mm": NODES_MM.tolist(), "log_resistance": np.interp(NODES_MM, SENSOR_Y_MM, logs).tolist(),
                "column_resistance": np.exp(logs).tolist(),
                "misfit_rms_kelvin": float(np.sqrt(np.mean([fit["misfit_rms_kelvin"] ** 2 for fit in fits]))),
            })


def run_pinn(names: list[str], seed: int, tag: str, force: bool, second_stage_steps: int, boost: float) -> None:
    import torch

    from thermal_protection.inverse.debond_pinn import DebondConfig, fit_pinn_debond

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    config = DebondConfig(second_stage_steps=second_stage_steps, physics_boost=boost)
    for name, fit_properties in PINN_RUNS:
        method = f"{tag}_{label(fit_properties)}"
        if name not in names or ((ROOT / method / name / f"seed_{seed}.json").is_file() and not force):
            continue
        print(f"старт {method} {name} seed {seed}", flush=True)
        networks, history, path, result = fit_pinn_debond(
            measurements(name, seed), NOISE_KELVIN, config, seed, device, fit_properties
        )
        result["config"] = asdict(config)
        store(method, name, seed, result)
        folder = ROOT / method / name
        np.savez_compressed(folder / f"seed_{seed}.npz", history=history, log_resistance_path=path)
        torch.save([network.state_dict() for network in networks], folder / f"seed_{seed}.pt")


def summarize() -> None:
    methods = [path.name for path in sorted(ROOT.iterdir()) if path.name.endswith(("_fixed", "_fitted"))]
    summary: dict[str, dict[str, dict[str, list]]] = {}
    for name in SCENARIOS:
        for method in methods:
            files = sorted((ROOT / method / name).glob("seed_*.json"))
            if not files:
                continue
            items = [json.loads(path.read_text(encoding="utf-8")) for path in files]
            row = {key: [item["metrics"][key] for item in items] for key in items[0]["metrics"]}
            row["misfit_rms_kelvin"] = [item["misfit_rms_kelvin"] for item in items]
            row["seconds"] = [item.get("seconds") for item in items]
            summary.setdefault(name, {})[method] = row
            print(name, "|", method, "|", " | ".join(
                f"{key} " + "/".join("—" if value is None else f"{value:.3g}" for value in values)
                for key, values in row.items() if key != "true_size_mm"
            ))
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 7")
    parser.add_argument("phase", choices=("data", "classic", "columns", "pinn", "summary"))
    parser.add_argument("--scenario", action="append", choices=tuple(SCENARIOS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="pinn", help="начало имени каталогов PINN; для пробных запусков указать другое")
    parser.add_argument("--second-stage", type=int, default=0, help="шагов LBFGS после перезапуска")
    parser.add_argument("--boost", type=float, default=100.0, help="множитель веса уравнений после перезапуска; 1 — контроль")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    names = arguments.scenario or list(SCENARIOS)
    if arguments.phase == "data":
        run_data(arguments.force)
    elif arguments.phase == "classic":
        run_classic(arguments.workers, names, arguments.force)
    elif arguments.phase == "pinn":
        run_pinn(names, arguments.seed, arguments.tag, arguments.force, arguments.second_stage, arguments.boost)
    elif arguments.phase == "summary":
        summarize()
    else:
        run_columns(names, arguments.force)


if __name__ == "__main__":
    main()
