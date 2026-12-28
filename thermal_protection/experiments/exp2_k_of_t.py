"""Эксперимент 2: известный линейный закон k(T) и manufactured solution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from thermal_protection.experiments.runner import run_forward_experiment
from thermal_protection.physics.problems import LinearConductivityHeat
from thermal_protection.solvers.finite_difference import backward_euler_nonlinear_dirichlet


def main() -> None:
    problem = LinearConductivityHeat()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / problem.name

    def reference(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return backward_euler_nonlinear_dirichlet(
            x,
            t,
            problem.initial_numpy(x),
            problem.left_numpy(t),
            problem.right_numpy(t),
            conductivity=problem.conductivity_numpy,
            source=problem.source_numpy,
            volumetric_heat_capacity=problem.volumetric_heat_capacity,
        )

    report = run_forward_experiment(
        problem,
        output_dir,
        reference,
        hidden_dim=128,
        num_hidden_layers=5,
        adam_epochs=12000,
        lbfgs_steps=100,
        fd_intervals=240,
        fd_steps=800,
    )
    print(json.dumps(report["metrics_vs_exact"], indent=2, ensure_ascii=False))
    print(json.dumps(report["acceptance"], indent=2, ensure_ascii=False))
    print(f"metrics: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
