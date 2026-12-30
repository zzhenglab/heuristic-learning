from pathlib import Path
from itertools import product
import csv
import argparse
from policy import choose
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def screen():
    with (DATA / "screen.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = sorted(set(rows[0]) - {"yield"})
    levels = {k: sorted({r[k] for r in rows}) for k in keys}
    values = {tuple(r[k] for k in keys): float(r["yield"]) for r in rows}
    missing = [dict(zip(keys, row)) for row in product(*levels.values()) if row not in values]
    return keys, levels, values, missing


def campaign(seed, domain):
    keys, options, values, missing = domain
    history = []
    for step in range(20):
        point = choose(options, history, seed, missing)
        key = tuple(point[k] for k in keys)
        if any(p == point for p, _ in history):
            raise ValueError("Duplicate selection")
        history.append((point, values[key]))
    return history


def paired():
    with (DATA / "search.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    curves = {}
    for method in ["HL", "EDBO"]:
        group = sorted((r for r in rows if r["method"] == method), key=lambda r: int(r["seed"]))
        curves[method] = np.array([[float(r[f"q{i}"]) for i in range(1, 21)] for r in group])
    clusters = np.array([int(r["start"]) for r in group])
    return curves["HL"], curves["EDBO"], clusters


def interval(values, clusters):
    groups, idx, weights = np.unique(clusters, return_inverse=True, return_counts=True)
    totals = np.bincount(idx, weights=values)
    samples = np.random.default_rng(802).integers(len(groups), size=(10000, len(groups)))
    means = totals[samples].sum(1) / weights[samples].sum(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument("--example", type=int, choices=range(200), metavar="SEED")
    args = p.parse_args()
    a, b, starts = paired()
    if args.example is not None:
        for i, (q, y) in enumerate(campaign(args.example, screen()), 1):
            print(i, *q.values(), f"{y:.4f}")
        return
    if args.replay:
        grid = screen()
        replay = [np.maximum.accumulate([v for _, v in campaign(j, grid)]) for j in range(len(a))]
        np.testing.assert_allclose(replay, a, rtol=0, atol=1e-7)
        a = np.asarray(replay)
    diff = a[:, -1] - b[:, -1]
    lo, hi = interval(diff, starts)
    print(f"HL {a[:, -1].mean():.2f}%   EDBO {b[:, -1].mean():.2f}%")
    print(f"Difference {diff.mean():.2f} percentage points (95% CI {lo:.2f} to {hi:.2f})")


if __name__ == "__main__":
    main()
