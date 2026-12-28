"""Серия 5: согласованная постановка, ``k_i(T)`` и пакет LI-900 / SIP.

    python -m thermal_protection.experiments.exp5_layered_heating references
    python -m thermal_protection.experiments.exp5_layered_heating train --seed 0
    python -m thermal_protection.experiments.exp5_layered_heating summary

Готовые прогоны не пересчитываются, если не передан ``--force``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.physics.layered_heating import CASES, LayeredProblem
from thermal_protection.solvers.nonlinear_two_layer import NonlinearReference, solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, evaluate, train

ROOT = Path(__file__).resolve().parent / "E5"
SEEDS = (0, 1, 2)
N_TIMES = 4001


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия 5")
    parser.add_argument("phase", choices=("references", "train", "summary"))
    parser.add_argument("--case", action="append", choices=tuple(CASES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--adam", type=int)
    parser.add_argument("--lbfgs", type=int)
    parser.add_argument("--tag", default="runs", help="каталог прогонов; для пробных запусков указать другой")
    arguments = parser.parse_args()
    cases = arguments.case or list(CASES)
    if arguments.phase == "references":
        for case in cases:
            build_reference(case, arguments.force)
    elif arguments.phase == "train":
        overrides = {"adam_epochs": arguments.adam, "lbfgs_steps": arguments.lbfgs}
        config = TrainConfig(**{key: value for key, value in overrides.items() if value is not None})
        for case in cases:
            run_case(case, arguments.seed, config, arguments.tag, arguments.force)
    else:
        summarize(arguments.tag)


def build_reference(case: str, force: bool) -> None:
    path = ROOT / "references" / f"{case}.npz"
    if path.is_file() and not force:
        return
    problem = CASES[case]()
    started = time.perf_counter()
    fine = solve_nonlinear_two_layer(problem, problem.n_cells, N_TIMES)
    seconds = time.perf_counter() - started
    levels = []
    for divisor in (4, 2):
        if problem.n_cells % divisor or (problem.n_cells // divisor) % 27 and problem.n_cells == 810:
            continue
        coarse = solve_nonlinear_two_layer(problem, problem.n_cells // divisor, (N_TIMES - 1) // divisor + 1)
        levels.append({"n_cells": coarse.x.size, "n_times": coarse.t.size, "relative_l2_vs_fine": _gap(coarse, fine)})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, x=fine.x, t=fine.t, temperature=fine.temperature,
        interface_temperature=fine.interface_temperature, interface_flux=fine.interface_flux,
    )
    report = {
        "case": case, "info": problem.info, "n_cells": fine.x.size, "n_times": fine.t.size, "seconds": seconds,
        "max_picard_iterations": fine.max_picard_iterations, "convergence": levels,
        "interface_temperature_max": float(fine.interface_temperature.max()),
        "temperature_range": [float(fine.temperature.min()), float(fine.temperature.max())],
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def load_reference(case: str) -> NonlinearReference:
    data = np.load(ROOT / "references" / f"{case}.npz")
    return NonlinearReference(
        data["x"], data["t"], data["temperature"], data["interface_temperature"], data["interface_flux"], 0
    )


def run_case(case: str, seed: int, config: TrainConfig, tag: str, force: bool) -> None:
    directory = ROOT / tag / case / f"seed_{seed}"
    if (directory / "metrics.json").is_file() and not force:
        print(f"{case} seed {seed} уже посчитан", flush=True)
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    problem: LayeredProblem = CASES[case]()
    reference = load_reference(case)
    print(f"старт {case} seed {seed}", flush=True)
    layer_1, layer_2, history, report = train(problem, config, seed, device)
    metrics, arrays = evaluate(layer_1, layer_2, problem, reference, device)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "fields.npz", history=history, **arrays)
    torch.save(
        {"layer_1": layer_1.state_dict(), "layer_2": layer_2.state_dict(), "case": case, "seed": seed},
        directory / "checkpoint.pt",
    )
    payload = {
        "case": case, "seed": seed, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "config": config.__dict__, "training": report, "metrics": metrics, "info": problem.info,
    }
    (directory / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"готово {case} seed {seed}: L2 {metrics['relative_l2']:.3e}, невязка/накопление "
        f"{metrics['residual_over_storage']:.3e}, угол {metrics['corner_residual_rmse']:.3e}, {report['seconds']:.0f} с",
        flush=True,
    )


def summarize(tag: str) -> None:
    summary = {}
    for case in CASES:
        payloads = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((ROOT / tag / case).glob("seed_*/metrics.json"))
        ]
        if not payloads:
            continue
        table = {}
        for name in payloads[0]["metrics"]:
            values = [payload["metrics"][name] for payload in payloads]
            table[name] = {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}
        summary[case] = {
            "seeds": [payload["seed"] for payload in payloads],
            "seconds": [payload["training"]["seconds"] for payload in payloads],
            "metrics": table,
        }
    (ROOT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    columns = ("relative_l2", "max_abs", "temperature_jump_max", "flux_jump_max_over_scale",
               "interface_flux_rmse_over_scale", "residual_over_storage", "corner_residual_rmse", "residual_rmse_mean")
    print("case | seeds | " + " | ".join(columns))
    for case, row in summary.items():
        cells = [
            f"{row['metrics'][name]['median']:.2e} [{row['metrics'][name]['min']:.2e}, {row['metrics'][name]['max']:.2e}]"
            for name in columns
        ]
        print(f"{case} | {len(row['seeds'])} | " + " | ".join(cells))


def _gap(coarse: NonlinearReference, fine: NonlinearReference) -> float:
    ratio_t = (fine.t.size - 1) // (coarse.t.size - 1)
    ratio_x = fine.x.size // coarse.x.size
    rows = fine.temperature[::ratio_t]
    averaged = rows.reshape(rows.shape[0], coarse.x.size, ratio_x).mean(axis=2)
    return float(np.linalg.norm(coarse.temperature - averaged) / np.linalg.norm(averaged - averaged.mean()))


if __name__ == "__main__":
    main()
