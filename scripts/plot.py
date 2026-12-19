#!/usr/bin/env python3
"""Plots the residual histories that `bench --out <dir>` writes, one line per method."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def describe(stem):
    """Turns a file name like sgmres-1000-k2 into a sort key and the label sgmres(1000), k = 2."""
    method, basis, *rest = stem.split("-")
    label = f"{method}({basis})" + (f", k = {rest[0][1:]}" if rest else "")
    return (method, int(basis), rest), label


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: plot.py <results dir> <image>")
    results, image = Path(sys.argv[1]), Path(sys.argv[2])

    runs = sorted((describe(path.stem), path) for path in results.glob("*.csv"))
    if not runs:
        sys.exit(f"no histories in {results}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (_, label), path in runs:
        with path.open() as f:
            rows = list(csv.DictReader(f))
        ax.loglog(
            [int(row["iteration"]) for row in rows],
            [float(row["estimate"]) for row in rows],
            label=label,
            linestyle="-" if label.startswith("sgmres") else "--",
            linewidth=1.2,
        )
    ax.set_xlabel("products with A")
    ax.set_ylabel("relative residual estimate")
    ax.set_title(results.name)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image, dpi=150)


if __name__ == "__main__":
    main()
