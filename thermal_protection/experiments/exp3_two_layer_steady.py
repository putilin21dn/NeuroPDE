"""Эксперимент 3: стационарные два слоя с постоянными, но разными k."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.two_layer import sample_two_layer
from thermal_protection.evaluation.two_layer import evaluate_two_layer
from thermal_protection.models.mlp import SpatialMLP
from thermal_protection.physics.multilayer import TwoLayerSteady
from thermal_protection.training import set_seed
from thermal_protection.training.two_layer import history_arrays, train_two_layer_steady
from thermal_protection.visualization.two_layer import (
    save_two_layer_derivative,
    save_two_layer_error,
    save_two_layer_flux,
    save_two_layer_history,
    save_two_layer_temperature,
)


def main() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = TwoLayerSteady()
    seed = 0
    hidden_dim = 64
    num_hidden_layers = 4
    n_interior = 1024
    n_interface = 64
    adam_epochs = 4000
    adam_lr = 1e-3
    lbfgs_steps = 80
    log_every = 500

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp3_two_layer_steady"
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model_layer_1 = SpatialMLP(
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers,
        x_min=problem.x_left,
        x_max=problem.interface,
    ).to(device)
    model_layer_2 = SpatialMLP(
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers,
        x_min=problem.interface,
        x_max=problem.x_right,
    ).to(device)
    batch = sample_two_layer(problem, n_interior, n_interface, seed, device)
    started = time.perf_counter()
    history, weights = train_two_layer_steady(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        adam_epochs=adam_epochs,
        adam_lr=adam_lr,
        lbfgs_steps=lbfgs_steps,
        log_every=log_every,
    )
    train_seconds = time.perf_counter() - started
    result = evaluate_two_layer(model_layer_1, model_layer_2, problem, device)
    flux_scale = max(abs(problem.flux), 1e-12)
    acceptance = {
        "relative_l2_below_1e-3": result.field.relative_l2 < 1e-3,
        "relative_temperature_jump_below_1e-3": result.relative_temperature_jump < 1e-3,
        "relative_flux_mismatch_below_1e-3": result.relative_flux_mismatch < 1e-3,
        "flux_matches_analytical_below_1e-3": max(result.flux_1_max_abs_error, result.flux_2_max_abs_error) / flux_scale
        < 1e-3,
    }
    report = {
        "experiment": "exp3_two_layer_steady",
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": seed,
        "train_seconds": train_seconds,
        "problem": {
            "x_left": problem.x_left,
            "x_right": problem.x_right,
            "interface": problem.interface,
            "length_1": problem.length_1,
            "length_2": problem.length_2,
            "conductivity_1": problem.conductivity_1,
            "conductivity_2": problem.conductivity_2,
            "temperature_left": problem.temperature_left,
            "temperature_right": problem.temperature_right,
            "analytical_flux": problem.flux,
            "analytical_interface_temperature": problem.interface_temperature,
            "slope_1": problem.slope_1,
            "slope_2": problem.slope_2,
        },
        "architecture": {
            "type": "SpatialMLP",
            "networks": 2,
            "hidden_dim": hidden_dim,
            "num_hidden_layers": num_hidden_layers,
            "input": "x",
        },
        "collocation": {"interior_per_layer": n_interior, "interface": n_interface},
        "optimizer": {"adam_epochs": adam_epochs, "adam_lr": adam_lr, "lbfgs_steps": lbfgs_steps},
        "weights": weights,
        "metrics": result.as_dict(),
        "acceptance": acceptance,
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(output_dir / "history.npz", **history_arrays(history))
    torch.save(
        {
            "model_layer_1": model_layer_1.state_dict(),
            "model_layer_2": model_layer_2.state_dict(),
            "weights": weights,
            "seed": seed,
        },
        output_dir / "checkpoint.pt",
    )
    save_two_layer_temperature(result, problem, output_dir / "temperature.png")
    save_two_layer_error(result, problem, output_dir / "absolute_error.png")
    save_two_layer_derivative(result, problem, output_dir / "derivative.png")
    save_two_layer_flux(result, problem, output_dir / "flux.png")
    save_two_layer_history(history, output_dir / "loss_history.png")
    print(json.dumps(result.field.as_dict(), indent=2))
    print(json.dumps(acceptance, indent=2))
    print(f"metrics: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
