"""Эксперимент 1: постоянная температуропроводность, сравнение с аналитикой."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from thermal_protection.experiments.runner import run_forward_experiment
from thermal_protection.physics.problems import ConstantDiffusivityHeat
from thermal_protection.solvers.finite_difference import crank_nicolson_dirichlet


def main() -> None:
    problem = ConstantDiffusivityHeat()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / problem.name

    def reference(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return crank_nicolson_dirichlet(
            problem.diffusivity,
            x,
            t,
            problem.initial_numpy(x),
            problem.left_numpy(t),
            problem.right_numpy(t),
        )

    report = run_forward_experiment(
        problem,
        output_dir,
        reference,
        hidden_dim=64,
        num_hidden_layers=4,
        adam_epochs=10000,
        lbfgs_steps=80,
    )
    print(json.dumps(report["metrics_vs_exact"], indent=2, ensure_ascii=False))
    print(json.dumps(report["acceptance"], indent=2, ensure_ascii=False))
    print(f"metrics: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
