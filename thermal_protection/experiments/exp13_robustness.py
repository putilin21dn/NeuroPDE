"""Серия 13: L-кривая, сетка, float32 прямой задачи и отбор PINN на шуме 2 К.

    python -m thermal_protection.experiments.exp13_robustness lcurve
    python -m thermal_protection.experiments.exp13_robustness grid
    python -m thermal_protection.experiments.exp13_robustness float32
    python -m thermal_protection.experiments.exp13_robustness select
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from thermal_protection.experiments.exp6_identifiability import FACE_PAD, MID_PAD, MID_TILE, NEAR_TILE, TIMES
from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    FIT_GRID,
    curvature_penalty,
    fit_finite_volume,
    pack_coefficients,
    synthetic_measurements,
    table_problem,
    with_conductivity,
)
from thermal_protection.inverse.contact_resistance import Grid, sensor_readings
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer

ROOT = Path(__file__).resolve().parent / "E13"
E9 = Path(__file__).resolve().parent / "E9"
SENSORS_4 = (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD)
TRUTH = table_problem(CHOSEN_DEGREES)
LAMBDAS = (0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0)
FINE_GRID = Grid(540, 1001)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def lcurve_job(weight: float) -> dict[str, object]:
    data = synthetic_measurements(TRUTH, 0.0, SENSORS_4, TIMES, 0.5, 0)
    fit = fit_finite_volume(data, TRUTH, 0.0, weight)
    coefficients = np.concatenate((fit["coefficients"]["tile"], fit["coefficients"]["pad"]))
    return {
        "curvature_weight": weight,
        "misfit_rms_kelvin": fit["misfit_rms_kelvin"],
        "curvature_penalty": curvature_penalty(coefficients, len(TRUTH.material_1.conductivity)),
        "tile_rmse": fit["errors"]["tile_rmse"],
        "pad_rmse": fit["errors"]["pad_rmse"],
        "seconds": fit["seconds"],
    }


def lcurve(workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(lcurve_job, LAMBDAS))
    save(ROOT / "lcurve.json", {"noise_kelvin": 0.5, "seed": 0, "rows": rows})
    for row in rows:
        print(
            f"λ {row['curvature_weight']:g}: невязка {row['misfit_rms_kelvin']:.3f} К, "
            f"штраф {row['curvature_penalty']:.3e}, k {row['tile_rmse']:.2%}/{row['pad_rmse']:.2%}",
            flush=True,
        )


def grid_check() -> None:
    data = synthetic_measurements(TRUTH, 0.0, SENSORS_4, TIMES, 0.5, 0)
    coarse = fit_finite_volume(data, TRUTH, 0.0, 0.1, grid=FIT_GRID)
    fine = fit_finite_volume(data, TRUTH, 0.0, 0.1, grid=FINE_GRID)
    payload = {
        "coarse": {
            "grid": coarse["grid"],
            "tile_rmse": coarse["errors"]["tile_rmse"],
            "pad_rmse": coarse["errors"]["pad_rmse"],
            "misfit_rms_kelvin": coarse["misfit_rms_kelvin"],
        },
        "fine": {
            "grid": fine["grid"],
            "tile_rmse": fine["errors"]["tile_rmse"],
            "pad_rmse": fine["errors"]["pad_rmse"],
            "misfit_rms_kelvin": fine["misfit_rms_kelvin"],
        },
        "tile_gap": abs(fine["errors"]["tile_rmse"] - coarse["errors"]["tile_rmse"]),
        "pad_gap": abs(fine["errors"]["pad_rmse"] - coarse["errors"]["pad_rmse"]),
    }
    save(ROOT / "grid.json", payload)
    print(
        f"сетка 270×501: k {coarse['errors']['tile_rmse']:.2%}/{coarse['errors']['pad_rmse']:.2%}; "
        f"540×1001: k {fine['errors']['tile_rmse']:.2%}/{fine['errors']['pad_rmse']:.2%}; "
        f"разница {payload['tile_gap']:.2%}/{payload['pad_gap']:.2%}",
        flush=True,
    )


def float32_check() -> None:
    problem = with_conductivity(TRUTH, pack_coefficients(TRUTH), 0.0)
    reference = solve_nonlinear_two_layer(problem, 540, 2001)
    field64 = reference.temperature
    field32 = field64.astype(np.float32).astype(np.float64)
    scale = float(problem.info["temperature_scale_kelvin"])
    payload = {
        "max_abs_kelvin": float(np.max(np.abs(field32 - field64)) * scale),
        "rmse_kelvin": float(np.sqrt(np.mean((field32 - field64) ** 2)) * scale),
        "sensor_max_abs_kelvin": float(
            np.max(
                np.abs(
                    sensor_readings(problem, SENSORS_4, TIMES)
                    - sensor_readings(problem, SENSORS_4, TIMES).astype(np.float32).astype(np.float64)
                )
            )
        ),
    }
    save(ROOT / "float32.json", payload)
    print(
        f"поле float32: max {payload['max_abs_kelvin']:.3e} К, RMSE {payload['rmse_kelvin']:.3e} К, "
        f"датчики {payload['sensor_max_abs_kelvin']:.3e} К",
        flush=True,
    )


def select() -> None:
    rows = []
    for data_seed in (0, 1, 2):
        candidates = []
        for train_seed in (0, 1, 2):
            if train_seed == data_seed:
                path = E9 / "pinn" / "no_curvature_s4_R0e+00_n2" / f"seed_{data_seed}" / "metrics.json"
            else:
                path = (
                    E9
                    / "pinn"
                    / f"no_curvature_s4_R0e+00_n2_train{train_seed}"
                    / f"seed_{data_seed}"
                    / "metrics.json"
                )
            if not path.is_file():
                print(f"нет прогона data {data_seed} train {train_seed}", flush=True)
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            training = payload["training"]
            candidates.append(
                {
                    "train_seed": train_seed,
                    "misfit_rms_kelvin": training["misfit_rms_kelvin"],
                    "tile_rmse": training["errors"]["tile_rmse"],
                    "pad_rmse": training["errors"]["pad_rmse"],
                }
            )
        chosen = min(candidates, key=lambda item: item["misfit_rms_kelvin"])
        rows.append({"data_seed": data_seed, "chosen": chosen, "candidates": candidates})
        print(
            f"данные {data_seed}: выбран seed сети {chosen['train_seed']}, "
            f"k {chosen['tile_rmse']:.2%}/{chosen['pad_rmse']:.2%}, "
            f"невязка {chosen['misfit_rms_kelvin']:.3f} К",
            flush=True,
        )
    save(ROOT / "selection_n2.json", {"noise_kelvin": 2.0, "rows": rows})


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 13")
    parser.add_argument("phase", choices=("lcurve", "grid", "float32", "select"))
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.phase == "lcurve":
        lcurve(arguments.workers)
    elif arguments.phase == "grid":
        grid_check()
    elif arguments.phase == "float32":
        float32_check()
    else:
        select()


if __name__ == "__main__":
    main()
