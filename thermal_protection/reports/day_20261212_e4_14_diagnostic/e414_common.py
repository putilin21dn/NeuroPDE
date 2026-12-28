"""Общие пути и запись таблиц E4.14. Обучение не запускается."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
NEURO = ROOT.parent
OUT = Path(__file__).resolve().parent
DIAG = OUT / "diagnostics"
PLOTS = OUT / "plots"
PARTS = DIAG / "parts"

E413 = ROOT / "outputs" / "exp4_13_extended_robustness"
E412 = ROOT / "outputs" / "exp4_12_interface_robustness"
E411 = ROOT / "outputs" / "exp4_11_interface_recovery"
E410 = ROOT / "outputs" / "exp4_10_local_physics_loss"
E48 = ROOT / "outputs" / "exp4_8_multichannel_time"
FD_PATH = ROOT / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"
E410_CHECKPOINT = E410 / "target" / "checkpoint.pt"

SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
IMPORTED_SEEDS = (0, 1, 2)
FOCUS = ("C", "A0", "D0", "A5", "D5", "A7", "D7")
RATIO_FLOOR = 1e-8
INTERFACE = 0.5
T_FINAL = 0.1

BATCH_FIELDS = (
    "x_interior_1",
    "t_interior_1",
    "x_interior_2",
    "t_interior_2",
    "x_left",
    "t_left",
    "x_right",
    "t_right",
    "x_initial_1",
    "t_initial_1",
    "x_initial_2",
    "t_initial_2",
    "x_interface",
    "t_interface",
)


def ensure_dirs() -> None:
    DIAG.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_hash(tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def variant_of(tag: str) -> str:
    if tag == "C":
        return "control"
    if tag.startswith("A"):
        return "temperature"
    if tag.startswith("D"):
        return "both"
    raise KeyError(tag)


def seed_of(tag: str) -> int | None:
    if tag == "C":
        return None
    return int(tag[1:])


def letter_of(tag: str) -> str:
    return "C" if tag == "C" else tag[0]


def tag_label(tag: str) -> str:
    if tag == "C":
        return "C, E4.10 B"
    return f"{tag[0]}, seed {tag[1:]}"


def checkpoint_path(tag: str) -> Path:
    if tag == "C":
        return E413 / "control" / "checkpoint.pt"
    return E413 / variant_of(tag) / f"seed_{seed_of(tag)}" / "checkpoint.pt"


def metrics_path(tag: str) -> Path:
    return checkpoint_path(tag).with_name("metrics.json")


def all_tags() -> list[str]:
    tags = ["C"]
    for seed in SEEDS:
        tags.append(f"A{seed}")
        tags.append(f"D{seed}")
    return tags


def collocation_path(seed: int) -> Path:
    if seed in IMPORTED_SEEDS:
        return E412 / "points" / f"seed_{seed}" / "collocation.pt"
    return E413 / "points" / f"seed_{seed}" / "collocation.pt"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "font.size": 10,
        }
    )


def save_figure(fig: plt.Figure, name: str) -> Path:
    path = PLOTS / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def seed_color(seed: int) -> str:
    if seed == 5:
        return "#E45756"
    if seed == 0:
        return "#4C78A8"
    if seed == 7:
        return "#54A24B"
    return "#B0B0B0"
