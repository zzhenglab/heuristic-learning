import argparse
import csv
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import DATA, ROOT, dataset, predict, loss
import numpy as np


def version(task, i):
    if task == "selectivity" and i == 11:
        return ROOT / "analysis" / "selectivity.py"
    folder = ROOT / "programs" / task / "development"
    if task == "suzuki":
        folder = folder / "run_1"
    return folder / f"iteration_{i:02d}.py"


def precursors():
    x, y, q, actual = dataset("precursors", development=True)
    for i in (1, 2, 4, 11):
        pred = predict("precursors", version("precursors", i), (x, y, q))
        error = loss("precursors", pred, actual)
        yield i, error


def selectivity():
    with (DATA / "selectivity.csv").open(encoding="utf-8") as f:
        train = [(i, t, c, float(y)) for group, i, t, c, y in list(csv.reader(f))[1:] if group == "fit"]
    for i in range(1, 13):
        rule = runpy.run_path(str(version("selectivity", i)), init_globals={"np": np})
        errors = []
        for slot in (0, 1):
            for held in sorted({r[slot] for r in train}):
                fit = [r for r in train if r[slot] != held]
                state = rule["fit"](fit)[0]
                for row in train:
                    if row[slot] == held:
                        errors.append(abs(row[3] - rule["predict"](state, *row[:3])))
        yield i, float(np.mean(errors))


def suzuki():
    from evaluate import read
    x, y, q, uv = dataset("suzuki")
    codes = read("suzuki_levels")
    levels = ("OTf", "Boronic Ester", "P(Cy)3", "THF")
    fixed = [0, 1, 2, 4]
    key = [codes[j].index(v) for j, v in zip(fixed, levels)]
    rows = np.flatnonzero((q[:, fixed] == key).all(1))
    labels = [codes[3][q[k, 3]] for k in rows]
    if len(rows) != 4 or len(set(labels)) != 4:
        raise ValueError("Expected four distinct bases")
    for i in (2, 4):
        est = predict("suzuki", version("suzuki", i), (x, y, q))[rows]
        choice = min(range(len(rows)), key=lambda k: (-est[k], labels[k]))
        yield i, labels[choice], {b: (v, p) for b, v, p in zip(labels, uv[rows], est)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["precursors", "selectivity", "suzuki", "all"], nargs="?", default="all")
    args = p.parse_args()
    if args.task in ("selectivity", "all"):
        scores = list(selectivity())
        for i, e in scores:
            print(f"Thiol addition   iteration {i}   MAE {e:.4f} kcal/mol", flush=True)
        chosen = min(scores, key=lambda pair: pair[1])
        print(f"Selected iteration {chosen[0]}")
    if args.task in ("precursors", "all"):
        for i, e in precursors():
            print(f"Precursor set    iteration {i}   list error {e:.4f}%", flush=True)
    if args.task in ("suzuki", "all"):
        for i, label, estimates in suzuki():
            for base, (uv, estimate) in estimates.items():
                print(f"Iteration {i}   {base}   predicted UV area {estimate:.2f}%   measured UV area {uv:.2f}%")
            print(f"Base choice      iteration {i}   {label}   measured UV area {estimates[label][0]:.2f}%", flush=True)


if __name__ == "__main__":
    main()
