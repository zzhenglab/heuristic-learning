import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import DATA, ROOT, dataset, predict, selected
import numpy as np
import selectivity


def selectivities():
    with (DATA / "selectivity.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    training = [(i, t, c, float(y)) for split, i, t, c, y in rows if split == "fit"]
    test = [(i, t, c, float(y)) for split, i, t, c, y in rows if split == "test"]
    state = selectivity.fit(training)[0]
    simple = list(state)
    simple[6] = np.zeros_like(state[6])
    values = np.array([[y, selectivity.predict(state, i, t, c), selectivity.predict(simple, i, t, c)]
                       for i, t, c, y in test])
    pairs = {}
    for slot, name in enumerate(("imine", "thiol")):
        groups = defaultdict(list)
        known = {row[slot] for row in training}
        for idx, row in enumerate(test):
            if row[slot] in known:
                groups[row[1 - slot], row[2]].append(idx)
        delta = np.array([values[j] - values[i] for group in groups.values()
                          for i, j in itertools.combinations(group, 2)])
        pairs[name] = delta[delta[:, 0] != 0]
    return values, pairs


def report():
    values, pairs = selectivities()
    print("Complete and reduced expressions")
    print("MAE", *np.abs(values[:, 1:] - values[:, :1]).mean(0).round(6), "kcal/mol")
    for reagent, changes in pairs.items():
        correct = (changes[:, 1:] * changes[:, :1] > 0).sum(0)
        print(reagent, *(f"{i}/{len(changes)}" for i in correct))


def choices(menus, measured, predicted):
    result = {}
    for axis in ("base", "ligand"):
        groups = defaultdict(list)
        for menu in menus:
            if menu["axis"] != axis:
                continue
            rows = list(map(int, menu["rows"].split()))
            labels = menu["levels"].split("|")
            best = max(measured[rows])
            chosen = min(range(len(rows)), key=lambda j: (-predicted[rows[j]], labels[j]))
            reference = labels.index(menu["reference"])
            groups[menu["pair"]].append([best - measured[rows[chosen]], best - measured[rows[reference]]])
        means = [np.mean(v, axis=0) for v in groups.values()]
        result[axis] = (sum(map(len, groups.values())), *np.mean(means, axis=0))
    return result


def suzuki(revisions=False):
    x, y, q, measured = dataset("suzuki")
    with (DATA / "menus.csv").open(encoding="utf-8") as f:
        menus = list(csv.DictReader(f))

    def score(path):
        return choices(menus, measured, predict("suzuki", path, (x, y, q)))

    if not revisions:
        scores = [score(selected("suzuki", "augmented", i)) for i in range(1, 5)]
        for axis in ("base", "ligand"):
            count, _, ref = scores[0][axis]
            hl = np.mean([s[axis][1] for s in scores])
            print(axis, count, f"HL {hl:.4f} Yield-BERT {ref:.4f}", f"reduction {100 * (1 - hl / ref):.2f}%")
        return

    folder = ROOT / "programs" / "suzuki"
    initial = score(folder / "initial.py")
    runs = []
    for i, (last, count) in enumerate(((12, 5), (12, 5), (10, 5), (11, 7)), 1):
        directory = folder / "development" / f"run_{i}"
        if len(list(directory.glob("iteration_*.py"))) != count:
            raise ValueError(f"Incomplete set of programs for run {i}")
        current = initial
        run = []
        for step in range(1, 13):
            path = directory / f"iteration_{step:02d}.py"
            if step == last:
                current = score(selected("suzuki", "augmented", i))
            elif path.is_file():
                current = score(path)
            run.append(current)
        runs.append(run)

    print("Choice  Iteration  Mean  Minimum  Maximum  Yield-BERT")
    for axis in ("base", "ligand"):
        for step, scores in enumerate(zip(*runs), 1):
            values = [s[axis][1] for s in scores]
            print(axis, step, f"{np.mean(values):.8f} {min(values):.8f} {max(values):.8f} {scores[0][axis][2]:.8f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--suzuki", action="store_true")
    mode.add_argument("--revisions", action="store_true")
    args = p.parse_args()
    if args.revisions:
        suzuki(True)
    else:
        report()
        if args.suzuki:
            suzuki()
