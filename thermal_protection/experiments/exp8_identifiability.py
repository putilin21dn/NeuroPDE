"""Серия 8, шаг 1: определяются ли коэффициенты ``k_i(T)`` по термопарам.

    python -m thermal_protection.experiments.exp8_identifiability

Только конечные объёмы, обучения нет.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from thermal_protection.experiments.exp6_identifiability import (
    FACE_PAD,
    MID_PAD,
    MID_TILE,
    NEAR_TILE,
    TIMES,
)
from thermal_protection.inverse.conductivity import (
    DATA_GRID,
    TABLE_DEGREES,
    DegreePair,
    coefficient_sensitivities,
    pack_coefficients,
    physical_conductivity,
    resistance_sensitivity,
    scaled_readings,
    table_problem,
    with_conductivity,
)
from thermal_protection.inverse.contact_resistance import Grid, sensor_readings

OUTPUT = Path(__file__).resolve().parent / "E8" / "identifiability.json"
NOISE_KELVIN = 0.5
RESISTANCES = (0.0, 1e-2)
LAYOUTS = {
    "2: плитка 3 мм + середина SIP": (NEAR_TILE, MID_PAD),
    "3: плитка 25.4 и 47.8 мм + середина SIP": (MID_TILE, NEAR_TILE, MID_PAD),
    "4: плитка 25.4 и 47.8 мм + сторона SIP + середина SIP": (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD),
}
DEGREE_CANDIDATES = (
    DegreePair(3, 2),
    DegreePair(3, 1),
    DegreePair(2, 2),
    DegreePair(2, 1),
    DegreePair(1, 1),
    DegreePair(1, 0),
    DegreePair(0, 0),
)


def linear_report(problem, jacobian: np.ndarray, noise: float) -> dict[str, object]:
    scaled = jacobian / noise
    gram = scaled.T @ scaled
    covariance = np.linalg.pinv(gram)
    sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    coefficients = pack_coefficients(problem)
    relative = sigma / np.maximum(np.abs(coefficients), 1e-12)
    singular = np.linalg.svd(scaled, compute_uv=False)
    _, _, vt = np.linalg.svd(scaled, full_matrices=False)
    weakest = vt[-1]
    k_sigma = {}
    for layer, material, index in (
        ("tile", problem.material_1, slice(0, len(problem.material_1.conductivity))),
        ("pad", problem.material_2, slice(len(problem.material_1.conductivity), None)),
    ):
        kelvin = np.linspace(300.0, 540.0 if layer == "tile" else 386.0, 25)
        theta = (kelvin - 300.0) / 1000.0
        design = np.vander(theta, N=len(material.conductivity), increasing=True)
        variance = np.einsum("ij,jk,ik->i", design, covariance[index, index], design)
        values = physical_conductivity(problem, material, kelvin)
        k_sigma[layer] = float(np.sqrt(np.mean(variance)) / np.mean(values) / _diffusion(problem))
    return {
        "coefficient_relative_sigma": relative.tolist(),
        "condition_number": float(singular[0] / max(singular[-1], 1e-30)),
        "singular_values": singular.tolist(),
        "weakest_direction": weakest.tolist(),
        "k_relative_rmse_sigma": k_sigma,
        "max_leading_relative_sigma": {
            "tile": float(relative[len(problem.material_1.conductivity) - 1]),
            "pad": float(relative[-1]),
        },
    }


def _diffusion(problem) -> float:
    return float(problem.info["duration_seconds"]) / (144.0 * 1150.0 * float(problem.info["length_m"]) ** 2)


def degree_ok(report: dict[str, object]) -> bool:
    leading = report["max_leading_relative_sigma"]
    singular = report["singular_values"]
    return (
        leading["tile"] <= 0.50
        and leading["pad"] <= 0.50
        and report["condition_number"] <= 1e4
        and singular[-1] >= NOISE_KELVIN
    )


def sensors_ok(report: dict[str, object]) -> bool:
    errors = report["k_relative_rmse_sigma"]
    return errors["tile"] <= 0.05 and errors["pad"] <= 0.05


def choose_setup(rows: list[dict[str, object]]) -> dict[str, object]:
    """Правило протокола: сначала два датчика и табличные степени, без ошибки восстановления."""
    by_key = {(row["layout"], row["tile_degree"], row["pad_degree"], row["resistance"]): row for row in rows}

    def row(layout: str, degrees: DegreePair, resistance: float = 0.0) -> dict[str, object]:
        return by_key[(layout, degrees.tile, degrees.pad, resistance)]

    layout_names = list(LAYOUTS)
    chosen_layout = layout_names[0]
    chosen_degrees = TABLE_DEGREES
    for layout in layout_names:
        degrees = TABLE_DEGREES
        while True:
            report = row(layout, degrees)["noise_only"]
            if degree_ok(report):
                break
            if degrees.tile == 0 and degrees.pad == 0:
                break
            tile_bad = report["max_leading_relative_sigma"]["tile"]
            pad_bad = report["max_leading_relative_sigma"]["pad"]
            if degrees.tile > 0 and (tile_bad >= pad_bad or degrees.pad == 0):
                degrees = DegreePair(degrees.tile - 1, degrees.pad)
            elif degrees.pad > 0:
                degrees = DegreePair(degrees.tile, degrees.pad - 1)
            else:
                break
        chosen_layout, chosen_degrees = layout, degrees
        if sensors_ok(row(layout, degrees)["noise_only"]) and degree_ok(row(layout, degrees)["noise_only"]):
            break
    return {"layout": chosen_layout, "tile_degree": chosen_degrees.tile, "pad_degree": chosen_degrees.pad}


def main() -> None:
    rows = []
    for degrees in DEGREE_CANDIDATES:
        problem = table_problem(degrees)
        for resistance in RESISTANCES:
            for name, sensors in LAYOUTS.items():
                jacobian = coefficient_sensitivities(problem, resistance, sensors, TIMES)
                report = linear_report(problem, jacobian, NOISE_KELVIN)
                item = {
                    "tile_degree": degrees.tile,
                    "pad_degree": degrees.pad,
                    "resistance": resistance,
                    "layout": name,
                    "n_coefficients": int(jacobian.shape[1]),
                    "noise_only": report,
                }
                if resistance > 0.0:
                    joint = np.column_stack((jacobian, resistance_sensitivity(problem, resistance, sensors, TIMES)))
                    item["joint_with_resistance"] = linear_report_joint(problem, joint, NOISE_KELVIN)
                rows.append(item)
                leading = report["max_leading_relative_sigma"]
                print(
                    f"deg {degrees.tile}/{degrees.pad} R={resistance:.0e} | {name} | "
                    f"κ {report['condition_number']:.2e} | "
                    f"lead {leading['tile']:.1%}/{leading['pad']:.1%} | "
                    f"k {report['k_relative_rmse_sigma']['tile']:.1%}/{report['k_relative_rmse_sigma']['pad']:.1%}",
                    flush=True,
                )

    problem = table_problem(TABLE_DEGREES)
    sensors = LAYOUTS["2: плитка 3 мм + середина SIP"]
    scale = 1.1
    base = sensor_readings(with_conductivity(problem, pack_coefficients(problem), 0.0), sensors, TIMES, DATA_GRID)
    only_k = scaled_readings(problem, 0.0, sensors, TIMES, conductivity_scale=scale, capacity_scale=1.0)
    both = scaled_readings(problem, 0.0, sensors, TIMES, conductivity_scale=scale, capacity_scale=scale)
    both_r = scaled_readings(problem, 1e-2, sensors, TIMES, conductivity_scale=scale, capacity_scale=scale)
    invariance = {
        "scale": scale,
        "k_only_max_abs_kelvin": float(np.max(np.abs(only_k - base))),
        "k_and_c_rc0_max_abs_kelvin": float(np.max(np.abs(both - base))),
        "k_and_c_rc_scaled_max_abs_kelvin": float(np.max(np.abs(both_r - sensor_readings(with_conductivity(problem, pack_coefficients(problem), 1e-2), sensors, TIMES, DATA_GRID)))),
    }
    print(
        "масштаб: только k "
        f"{invariance['k_only_max_abs_kelvin']:.3f} К, k и C при R_c=0 "
        f"{invariance['k_and_c_rc0_max_abs_kelvin']:.3e} К, k C и R_c "
        f"{invariance['k_and_c_rc_scaled_max_abs_kelvin']:.3e} К",
        flush=True,
    )

    fine = coefficient_sensitivities(problem, 0.0, sensors, TIMES, DATA_GRID)
    coarse = coefficient_sensitivities(problem, 0.0, sensors, TIMES, Grid(270, 1001))
    grid_gap = float(np.max(np.abs(fine - coarse) / np.maximum(np.max(np.abs(fine), axis=0), 1e-12)))
    print(f"чувствительности: сетка вдвое мельче меняет их не больше чем на {grid_gap:.2%}")

    chosen = choose_setup(rows)
    joint_row = next(
        row
        for row in rows
        if row["layout"] == chosen["layout"]
        and row["tile_degree"] == chosen["tile_degree"]
        and row["pad_degree"] == chosen["pad_degree"]
        and row["resistance"] == 1e-2
    )
    joint = joint_row["joint_with_resistance"]
    joint_allowed = joint["condition_number"] <= 1e4 and joint["resistance_relative_sigma"] <= 0.20
    payload = {
        "readings_every_seconds": 10.0,
        "noise_kelvin": NOISE_KELVIN,
        "sensitivity_grid_gap": grid_gap,
        "common_scale": invariance,
        "choice": {**chosen, "joint_allowed": joint_allowed, "joint": joint},
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("выбор:", json.dumps(payload["choice"], ensure_ascii=False, indent=2))


def linear_report_joint(problem, jacobian: np.ndarray, noise: float) -> dict[str, object]:
    report = linear_report(problem, jacobian[:, :-1], noise)
    scaled = jacobian / noise
    covariance = np.linalg.pinv(scaled.T @ scaled)
    report["resistance_relative_sigma"] = float(np.sqrt(max(covariance[-1, -1], 0.0)))
    singular = np.linalg.svd(scaled, compute_uv=False)
    report["condition_number"] = float(singular[0] / max(singular[-1], 1e-30))
    report["singular_values"] = singular.tolist()
    return report


if __name__ == "__main__":
    main()
