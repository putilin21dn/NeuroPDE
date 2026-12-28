"""Общий прогон прямой задачи: обучение, эталон и метрики."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.sampling import sample_collocation
from thermal_protection.evaluation import field_metrics, predict_field
from thermal_protection.losses.heat import HeatProblem, compute_components
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.training import set_seed, train_heat_model
from thermal_protection.visualization.plots import save_error_heatmap, save_loss_history, save_time_slices


def run_forward_experiment(
    problem: HeatProblem,
    output_dir: Path,
    reference_solver: Callable[[np.ndarray, np.ndarray], np.ndarray],
    seed: int = 0,
    hidden_dim: int = 64,
    num_hidden_layers: int = 4,
    n_interior: int = 4096,
    n_boundary: int = 1024,
    n_initial: int = 512,
    adam_epochs: int = 10000,
    adam_lr: float = 1e-3,
    lbfgs_steps: int = 80,
    log_every: int = 1000,
    fd_intervals: int = 200,
    fd_steps: int = 400,
    eval_x: int = 201,
    eval_t: int = 101,
) -> dict[str, object]:
    """Обучить PINN на CUDA, если она доступна, и сравнить с точным полем и разностями."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    domain = problem.domain
    model = CoordinateMLP(
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers,
        x_min=domain.x_min,
        x_max=domain.x_max,
        t_min=domain.t_min,
        t_max=domain.t_max,
    ).to(device)
    batch = sample_collocation(domain, n_interior, n_boundary, n_initial, seed, device)
    started = time.perf_counter()
    history, weights = train_heat_model(
        model,
        batch,
        problem,
        adam_epochs=adam_epochs,
        adam_lr=adam_lr,
        lbfgs_steps=lbfgs_steps,
        log_every=log_every,
    )
    train_seconds = time.perf_counter() - started

    x_eval = np.linspace(domain.x_min, domain.x_max, eval_x)
    t_eval = np.linspace(domain.t_min, domain.t_max, eval_t)
    predicted = predict_field(model, x_eval, t_eval, device)
    exact = problem.exact_numpy(x_eval[None, :], t_eval[:, None])
    against_exact = field_metrics(predicted, exact)

    x_fd = np.linspace(domain.x_min, domain.x_max, fd_intervals + 1)
    t_fd = np.linspace(domain.t_min, domain.t_max, fd_steps + 1)
    finite_difference = reference_solver(x_fd, t_fd)
    exact_on_fd = problem.exact_numpy(x_fd[None, :], t_fd[:, None])
    fd_against_exact = field_metrics(finite_difference, exact_on_fd)
    pinn_on_fd = predict_field(model, x_fd, t_fd, device)
    pinn_against_fd = field_metrics(pinn_on_fd, finite_difference)

    boundary_initial = _boundary_initial_errors(model, problem, device)
    residual_rmse = _holdout_residual_rmse(model, problem, device, seed + 1)
    final_terms = compute_components(model, batch, problem).values()

    report = {
        "experiment": problem.name,
        "summary": problem.summary,
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": seed,
        "train_seconds": train_seconds,
        "weights": weights,
        "final_unweighted_losses": final_terms,
        "metrics_vs_exact": against_exact.as_dict(),
        "finite_difference_vs_exact": fd_against_exact.as_dict(),
        "metrics_vs_finite_difference": pinn_against_fd.as_dict(),
        "boundary_and_initial": boundary_initial,
        "holdout_residual_rmse": residual_rmse,
        "acceptance": _acceptance(against_exact.relative_l2, against_exact.max_abs, boundary_initial),
        "architecture": {"hidden_dim": hidden_dim, "num_hidden_layers": num_hidden_layers},
        "collocation": {"interior": n_interior, "boundary_per_side": n_boundary, "initial": n_initial},
        "optimizer": {"adam_epochs": adam_epochs, "adam_lr": adam_lr, "lbfgs_steps": lbfgs_steps},
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(
        output_dir / "history.npz",
        total=np.asarray(history.total),
        physics=np.asarray(history.physics),
        boundary=np.asarray(history.boundary),
        initial=np.asarray(history.initial),
    )
    torch.save(
        {"model_state": model.state_dict(), "weights": weights, "seed": seed},
        output_dir / "checkpoint.pt",
    )
    save_loss_history(history, output_dir / "loss_history.png")
    save_time_slices(x_eval, t_eval, predicted, exact, output_dir / "slices_vs_exact.png", problem.name)
    save_error_heatmap(x_eval, t_eval, predicted - exact, output_dir / "error_vs_exact.png", problem.name)
    save_time_slices(
        x_fd,
        t_fd,
        pinn_on_fd,
        finite_difference,
        output_dir / "slices_vs_fd.png",
        f"{problem.name}: PINN и конечные разности",
    )
    return report


def _boundary_initial_errors(model: torch.nn.Module, problem: HeatProblem, device: torch.device) -> dict[str, float]:
    count = 400
    domain = problem.domain
    times = torch.linspace(domain.t_min, domain.t_max, count, device=device, dtype=torch.float32).view(-1, 1)
    x_left = torch.full_like(times, domain.x_min)
    x_right = torch.full_like(times, domain.x_max)
    x_initial = torch.linspace(domain.x_min, domain.x_max, count, device=device, dtype=torch.float32).view(-1, 1)
    t_initial = torch.full_like(x_initial, domain.t_min)
    model.eval()
    with torch.no_grad():
        left_error = (model(x_left, times) - problem.left(times)).detach().cpu().numpy()
        right_error = (model(x_right, times) - problem.right(times)).detach().cpu().numpy()
        initial_prediction = model(x_initial, t_initial).detach().cpu().numpy()
        initial_target = problem.initial(x_initial).detach().cpu().numpy()
    initial_metrics = field_metrics(initial_prediction, initial_target)
    return {
        "left_rmse": float(np.sqrt(np.mean(left_error**2))),
        "right_rmse": float(np.sqrt(np.mean(right_error**2))),
        "left_max_abs": float(np.max(np.abs(left_error))),
        "right_max_abs": float(np.max(np.abs(right_error))),
        "initial_rmse": initial_metrics.rmse,
        "initial_relative_l2": initial_metrics.relative_l2,
        "initial_max_abs": initial_metrics.max_abs,
    }


def _holdout_residual_rmse(model: torch.nn.Module, problem: HeatProblem, device: torch.device, seed: int) -> float:
    holdout = sample_collocation(problem.domain, n_interior=2048, n_boundary=8, n_initial=8, seed=seed, device=device)
    model.train()
    residual = problem.residual(model, holdout.x_interior, holdout.t_interior)
    return float(torch.sqrt(torch.mean(residual.square())).detach().cpu())


def _acceptance(relative_l2: float, max_abs: float, boundary_initial: dict[str, float]) -> dict[str, bool]:
    boundary_ok = max(boundary_initial["left_rmse"], boundary_initial["right_rmse"]) < 1e-4
    initial_ok = boundary_initial["initial_relative_l2"] < 1e-4
    return {
        "relative_l2_below_1e-3": relative_l2 < 1e-3,
        "max_abs_below_1e-2": max_abs < 1e-2,
        "boundary_rmse_below_1e-4": boundary_ok,
        "initial_relative_l2_below_1e-4": initial_ok,
    }
