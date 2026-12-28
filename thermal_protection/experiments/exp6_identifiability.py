"""Серия 6, шаг 1: определяется ли ``R_c`` по термопарам пакета LI-900 / SIP.

    python -m thermal_protection.experiments.exp6_identifiability

Только конечные объёмы, обучения нет.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from thermal_protection.inverse.contact_resistance import (
    PROPERTY_PRIOR,
    Grid,
    Sensor,
    contact_problem,
    relative_uncertainty,
    sensitivities,
    sensor_readings,
)

OUTPUT = Path(__file__).resolve().parent / "E6" / "identifiability.json"
TIMES = np.arange(10.0, 2000.1, 10.0)
RESISTANCES = (1e-3, 3e-3, 1e-2, 3e-2)
NOISE_KELVIN = (0.5, 2.0)

MID_TILE = Sensor("середина плитки", 25.4, 1)
NEAR_TILE = Sensor("плитка, 3 мм до стыка", 47.8, 1)
FACE_TILE = Sensor("стык, сторона плитки", 50.8, 1)
FACE_PAD = Sensor("стык, сторона SIP", 50.8, 2)
MID_PAD = Sensor("середина SIP", 52.832, 2)

LAYOUTS = {
    "1: плитка 3 мм до стыка": (NEAR_TILE,),
    "2: плитка 3 мм + середина SIP": (NEAR_TILE, MID_PAD),
    "2: обе стороны стыка": (FACE_TILE, FACE_PAD),
    "3: плитка 25.4 и 47.8 мм + середина SIP": (MID_TILE, NEAR_TILE, MID_PAD),
    "4: плитка 25.4 и 47.8 мм + сторона SIP + середина SIP": (MID_TILE, NEAR_TILE, FACE_PAD, MID_PAD),
}


def main() -> None:
    rows = []
    for resistance in RESISTANCES:
        faces = sensor_readings(contact_problem(resistance), (FACE_TILE, FACE_PAD), TIMES)
        jump = float(np.max(np.abs(faces[:, 0] - faces[:, 1])))
        for name, sensors in LAYOUTS.items():
            table = sensitivities(resistance, sensors, TIMES)
            row = {
                "resistance": resistance, "layout": name, "interface_jump_kelvin": jump,
                "tile_face_max_kelvin": float(faces[:, 0].max()), "pad_face_max_kelvin": float(faces[:, 1].max()),
                "max_response_kelvin_per_10_percent": float(0.1 * np.abs(table["R_c"]).max()),
                "uncertainty": {str(noise): relative_uncertainty(table, noise) for noise in NOISE_KELVIN},
            }
            rows.append(row)
            cells = " | ".join(
                f"σ={noise} К: {row['uncertainty'][str(noise)]['noise_only']:.1%} / "
                f"{row['uncertainty'][str(noise)]['with_properties']:.1%}"
                for noise in NOISE_KELVIN
            )
            print(f"R={resistance:.0e} скачок {jump:5.1f} К | {name} | {cells}", flush=True)
    fine = sensitivities(1e-2, LAYOUTS["2: плитка 3 мм + середина SIP"], TIMES, Grid(540, 2001))
    coarse = sensitivities(1e-2, LAYOUTS["2: плитка 3 мм + середина SIP"], TIMES)
    grid_gap = max(float(np.abs(fine[key] - coarse[key]).max() / np.abs(fine[key]).max()) for key in fine)
    print(f"чувствительности: сетка вдвое мельче меняет их не больше чем на {grid_gap:.2%}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "readings_every_seconds": 10.0, "property_prior": PROPERTY_PRIOR,
        "sensitivity_grid_gap": grid_gap, "rows": rows,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
