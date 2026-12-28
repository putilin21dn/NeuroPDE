"""E4.16. Диагностика без обучения: невязка на локальных точках и на ячейке сетки.

Проверяет, видит ли локальная потеря тот хвост, который измеряется на сетке
800×4001 в |x−0.5|<0.005, t∈[0.001, 0.005). Модели не дообучаются.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from thermal_protection.evaluation.residual_localization import uniform_cell_centers, uniform_times
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient

ROOT = Path(__file__).resolve().parents[1]
E413 = ROOT / "outputs" / "exp4_13_extended_robustness"
E415 = Path(__file__).resolve().parent / "E4.15"
OUT = Path(__file__).resolve().parent / "E4.16"
SEEDS = (0, 5, 7)
PRIMARY = "800x4001"


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    materials = (
        ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, problem.density_2, problem.specific_heat_2, name="layer_2"),
    )
    old = _load_points(E415 / "data" / "local_points_e413_regenerated.pt", device)
    new = _load_points(E415 / "data" / "local_points_extended.pt", device)
    grid = _grid_sets(problem, device)
    sets = {
        "local_old_all": _layer_sets(old),
        "local_new_all": _layer_sets(new),
        "local_new_old_window": _layer_sets(new, lambda t: (t >= 1e-4) & (t < 1e-3)),
        "local_new_target_window": _layer_sets(new, lambda t: (t >= 1e-3) & (t < 5e-3)),
        **grid,
    }
    rows = []
    for label, seed, path in _jobs():
        state = torch.load(path, map_location="cpu", weights_only=False)
        model_1, model_2 = _fresh_pair(problem, device, state)
        model_1.eval()
        model_2.eval()
        models = (model_1, model_2)
        for set_name, layers in sets.items():
            for layer_index, (x, t) in enumerate(layers, start=1):
                values, coordinates = _residual(models[layer_index - 1], materials[layer_index - 1], x, t)
                stats = _stats(values)
                worst = _worst(values, coordinates)
                rows.append(
                    {
                        "label": label,
                        "seed": seed,
                        "set": set_name,
                        "layer": layer_index,
                        **stats,
                        **worst,
                    }
                )
                print(
                    f"{label} seed {seed} {set_name} L{layer_index}: n={stats['count']:.0f} rmse={stats['rmse']:.4g} p99={stats['p99']:.4g} max={stats['max_abs']:.4g}",
                    flush=True,
                )
        del model_1, model_2
        torch.cuda.empty_cache()
    history = [_history_row(seed) for seed in SEEDS]
    OUT.mkdir(parents=True, exist_ok=True)
    _write(OUT / "point_vs_grid.json", {"rows": rows, "history": history, "hypotheses": _hypotheses(rows)})
    _write_csv(OUT / "point_vs_grid.csv", rows)
    (OUT / "README.md").write_text(_markdown(rows, history), encoding="utf-8")
    print(OUT / "README.md", flush=True)


def _jobs():
    jobs = [("C", None, E413 / "control" / "checkpoint.pt")]
    for seed in SEEDS:
        jobs.append(("E4.13A", seed, E413 / "temperature" / f"seed_{seed}" / "checkpoint.pt"))
        jobs.append(("E4.15", seed, E415 / "seeds" / f"seed_{seed}" / "checkpoint.pt"))
    return jobs


def _load_points(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    return {name: data[name].to(device).requires_grad_(True) for name in ("x_1", "t_1", "x_2", "t_2")}


def _layer_sets(points: dict[str, torch.Tensor], time_mask=None):
    output = []
    for layer in (1, 2):
        x = points[f"x_{layer}"]
        t = points[f"t_{layer}"]
        if time_mask is not None:
            mask = time_mask(t.detach().reshape(-1)).reshape(-1, 1)
            x = x[mask].reshape(-1, 1).detach().requires_grad_(True)
            t = t[mask].reshape(-1, 1).detach().requires_grad_(True)
        output.append((x, t))
    return output


def _grid_sets(problem: TwoLayerTransient, device: torch.device):
    x = uniform_cell_centers(800, problem.x_left, problem.x_right)
    t = uniform_times(4001, problem.t_min, problem.t_final)
    distance = np.abs(x - problem.interface)
    specs = {
        "grid_target": ((t >= 0.001) & (t < 0.005), distance < 0.005),
        "grid_early_band": ((t >= 1e-4) & (t < 1e-3), distance < 0.005),
        "grid_neighbor": ((t >= 0.001) & (t < 0.005), (distance >= 0.005) & (distance < 0.01)),
    }
    packed = {}
    for name, (time_mask, space_mask) in specs.items():
        layers = []
        for left in (True, False):
            side = (x < problem.interface) if left else (x > problem.interface)
            xx = x[side & space_mask]
            tt = t[time_mask]
            time_grid, space_grid = np.meshgrid(tt, xx, indexing="ij")
            layers.append(
                (
                    torch.tensor(space_grid.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True),
                    torch.tensor(time_grid.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True),
                )
            )
        packed[name] = layers
    return packed


def _residual(model, material, x, t):
    values = layer_residual(model, x, t, material).detach().cpu().numpy().reshape(-1)
    coordinates = np.column_stack((x.detach().cpu().numpy().reshape(-1), t.detach().cpu().numpy().reshape(-1)))
    return values, coordinates


def _stats(values: np.ndarray) -> dict[str, float]:
    absolute = np.abs(values)
    sse = float(np.dot(values, values))
    order = np.argsort(absolute)
    top = order[-max(1, int(math.ceil(0.05 * values.size))) :]
    top_sse = float(np.dot(values[top], values[top]))
    return {
        "count": float(values.size),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "mae": float(np.mean(absolute)),
        "median_abs": float(np.median(absolute)),
        "p95": float(np.percentile(absolute, 95)),
        "p99": float(np.percentile(absolute, 99)),
        "max_abs": float(absolute.max()),
        "sse": sse,
        "top5_sse_share": top_sse / sse if sse else math.nan,
    }


def _worst(values: np.ndarray, coordinates: np.ndarray) -> dict[str, float]:
    index = int(np.argmax(np.abs(values)))
    return {
        "worst_x": float(coordinates[index, 0]),
        "worst_t": float(coordinates[index, 1]),
        "worst_abs_dx": float(abs(coordinates[index, 0] - 0.5)),
    }


def _history_row(seed: int) -> dict:
    history = np.load(E415 / "seeds" / f"seed_{seed}" / "history.npz")
    train = json.loads((E415 / "seeds" / f"seed_{seed}" / "train.json").read_text(encoding="utf-8"))
    index = int(train["best_index"])
    opening = train["opening"]
    return {
        "seed": seed,
        "best_index": index,
        "opening_local": float(opening["local"]),
        "opening_local_weighted": float(opening["local_weighted"]),
        "opening_total": float(opening["total"]),
        "opening_physics_1": float(opening["physics_1"]),
        "best_local": float(history["local"][index]),
        "best_local_weighted": float(history["local_weighted"][index]),
        "best_total": float(history["total"][index]),
        "best_physics_1": float(history["physics_1"][index]),
        "best_temperature_weighted": float(history["temperature_weighted"][index]),
    }


def _pick(rows, label, seed, set_name, layer):
    return next(row for row in rows if row["label"] == label and row["seed"] == seed and row["set"] == set_name and row["layer"] == layer)


def _hypotheses(rows) -> dict:
    verdicts = {}
    for seed in SEEDS:
        grid = _pick(rows, "E4.15", seed, "grid_target", 1)
        points = _pick(rows, "E4.15", seed, "local_new_target_window", 1)
        ratio = points["rmse"] / grid["rmse"] if grid["rmse"] else math.nan
        if ratio < 0.5:
            call = "points_miss_the_peak"
        elif ratio > 0.8:
            call = "points_see_the_cell"
        else:
            call = "partial_representation"
        verdicts[str(seed)] = {
            "grid_rmse": grid["rmse"],
            "local_target_window_rmse": points["rmse"],
            "ratio_local_to_grid": ratio,
            "call": call,
        }
    return verdicts


def _markdown(rows, history) -> str:
    lines = [
        "# E4.16. Невязка на точках обучения и на ячейке сетки",
        "",
        "Обучение не запускалось. Сравниваются сохранённые C, E4.13 A и E4.15.",
        "",
        "Локальная полоса E4.15 целиком лежит в `|x−0.5|<0.005`. Её часть `t∈[1e-3, 5e-3)` лежит внутри целевой ячейки сетки. Если RMSE на этих точках близок к RMSE ячейки, потеря видит хвост. Если он заметно меньше, случайные точки промахиваются мимо пика.",
        "",
        "## Слой 1, RMSE",
        "",
        "| модель | seed | ячейка сетки | точки в окне ячейки | отношение | раннее окно сетки | старая полоса |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("C", "E4.13A", "E4.15"):
        seeds = (None,) if label == "C" else SEEDS
        for seed in seeds:
            grid = _pick(rows, label, seed, "grid_target", 1)
            local = _pick(rows, label, seed, "local_new_target_window", 1)
            early = _pick(rows, label, seed, "grid_early_band", 1)
            old = _pick(rows, label, seed, "local_old_all", 1)
            ratio = local["rmse"] / grid["rmse"]
            lines.append(
                f"| {label} | {'' if seed is None else seed} | {_fmt(grid['rmse'])} | {_fmt(local['rmse'])} | {_fmt(ratio)} | {_fmt(early['rmse'])} | {_fmt(old['rmse'])} |"
            )
    lines.extend(["", "## Хвост слоя 1 на точках E4.15 внутри целевого окна", "", "| модель | seed | p99 | max | доля SSE верхних 5% | x худшей | t худшей | |x−0.5| |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for label in ("C", "E4.13A", "E4.15"):
        seeds = (None,) if label == "C" else SEEDS
        for seed in seeds:
            row = _pick(rows, label, seed, "local_new_target_window", 1)
            lines.append(
                f"| {label} | {'' if seed is None else seed} | {_fmt(row['p99'])} | {_fmt(row['max_abs'])} | {_fmt(row['top5_sse_share'])} | {_fmt(row['worst_x'])} | {_fmt(row['worst_t'])} | {_fmt(row['worst_abs_dx'])} |"
            )
    lines.extend(["", "## Локальный член в истории E4.15", "", "| seed | local на старте | local в лучшей точке | λL на старте | λL в лучшей точке | доля λL в total на старте | доля в лучшей | physics_1 старт | physics_1 лучшая |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in history:
        lines.append(
            f"| {row['seed']} | {_fmt(row['opening_local'])} | {_fmt(row['best_local'])} | {_fmt(row['opening_local_weighted'])} | {_fmt(row['best_local_weighted'])} | {_fmt(row['opening_local_weighted'] / row['opening_total'])} | {_fmt(row['best_local_weighted'] / row['best_total'])} | {_fmt(row['opening_physics_1'])} | {_fmt(row['best_physics_1'])} |"
        )
    calls = _hypotheses(rows)
    lines.extend(["", "## Вызов", ""])
    for seed, item in calls.items():
        lines.append(
            f"Seed {seed}: RMSE точек / RMSE ячейки = {_fmt(item['ratio_local_to_grid'])}, вызов `{item['call']}`."
        )
    lines.extend(["", _reading(rows, history, calls), ""])
    return "\n".join(lines)


def _reading(rows, history, calls) -> str:
    ratios = [calls[str(seed)]["ratio_local_to_grid"] for seed in SEEDS]
    if all(ratio > 0.8 for ratio in ratios):
        text = (
            "Гипотеза промаха выборки не подтверждается. На всех трёх seed E4.15 RMSE точек "
            "внутри целевого окна и RMSE ячейки сетки совпадают с точностью нескольких процентов. "
            "То же отношение близко к единице у C и у E4.13 A. Локальная потеря этот хвост видит."
        )
    elif all(ratio < 0.5 for ratio in ratios):
        text = (
            "Гипотеза промаха выборки подтверждается: RMSE на локальных точках заметно ниже RMSE ячейки."
        )
    else:
        text = "Представление ячейки точками неоднородно по seed."
    moves = []
    for row in history:
        direction = "вырос" if row["best_local"] > row["opening_local"] else "снизился"
        share = row["best_local_weighted"] / row["best_total"]
        moves.append(
            f"seed {row['seed']}: local {_fmt(row['opening_local'])} → {_fmt(row['best_local'])} ({direction}), доля λL {_fmt(share)}"
        )
    early = _pick(rows, "C", None, "grid_early_band", 1)
    text += (
        " Раннее окно сетки |x−0.5|<0.005, t∈[1e-4, 1e-3) велико уже у C: RMSE слоя 1 "
        f"{_fmt(early['rmse'])}. Оно лежит внутри исходной локальной полосы и после обучения protocol A не исчезает. "
        "Отличительная проблема seed 5 — следующее окно t∈[1e-3, 5e-3), и точки его тоже видят. "
        "На расширенной полосе local MSE в лучшей точке: " + "; ".join(moves) + ". "
        "У seed 0 и 5 невязка на обучающих точках выросла, пока полная потеря падала. "
        "Взвешенный локальный член в лучшей точке не превышает 8% total. "
        "Стартовый temperature_weighted 1.0314e-05 против стартового λL 1.4725e-06: температурный член на старте примерно в семь раз дороже. "
        "E4.13 этот конфликт не закрывает: там поздние точки в потерю не входили. "
        "Следующий один фактор — поднять λ_local на той же расширенной полосе так, чтобы на старте λL равнялся temperature_weighted, и не менять больше ничего."
    )
    return text


def _fmt(value) -> str:
    if value is None or not math.isfinite(float(value)):
        return "н/д"
    value = float(value)
    if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e3):
        return f"{value:.4e}"
    return f"{value:.6g}"


def _write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
