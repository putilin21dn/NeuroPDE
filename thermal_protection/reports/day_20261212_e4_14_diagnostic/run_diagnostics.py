"""E4.14: диагностика seed 5. Обучение, Adam, LBFGS и запись E4.13 не запускаются."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Диагностика E4.14")
    parser.add_argument("--stage", choices=("cpu", "gpu", "all"), default="all")
    parser.add_argument("--tags", default="all")
    parser.add_argument("--grids", default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.stage in ("cpu", "all"):
        from e414_cpu import run_cpu

        run_cpu()
    if args.stage in ("gpu", "all"):
        from e414_gpu import run_gpu

        run_gpu(args.tags, args.grids, args.force)


if __name__ == "__main__":
    main()
