import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import DATA, ROOT, dataset, predict, selected
import numpy as np
from benzene_energy import ring
from geometry import geometry, sign, project
import selectivity


def exchanges(x, column, old, new):
    fixed = np.delete(x, column, axis=1)
    lookup = {tuple(row): j for j, row in enumerate(fixed) if x[j, column] == new}
    for i, row in enumerate(fixed):
        if x[i, column] == old and tuple(row) in lookup:
            yield i, lookup[tuple(row)]


def barriers():
    x, y, q, truth = dataset("barrier")
    estimates = [predict("barrier", selected("barrier", "augmented", k), (x, y, q)) for k in range(1, 5)]
    values = np.column_stack([truth] + estimates)
    for col, labels in [(4, ["F", "Cl", "Br"]), (5, ["H", "F", "Cl", "Br"])]:
        for i, j in combinations(range(len(labels)), 2):
            changes = np.array([values[b] - values[a] for a, b in exchanges(q, col, i, j)])
            yield col, labels[i], labels[j], changes


def preference():
    with (DATA / "selectivity.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    training = [(i, t, c, float(v)) for group, i, t, c, v in rows if group == "fit"]
    state = selectivity.fit(training)[0]
    reduced = list(state)
    reduced[6] = np.zeros_like(state[6])
    actual = {(i, t, c): float(v) for _, i, t, c, v in rows}
    catalysts = list(dict.fromkeys(c for group, i, t, c, v in rows if group == "test"))
    imines = ("O=C(N=Cc1ccc(C(F)(F)F)cc1)c1ccccc1", "O=C(N=Cc1ccccc1)c1ccccc1")
    thiols = ("CCS", "COc1ccc(S)cc1", "SC1CCCCC1", "Sc1ccccc1", "Cc1ccccc1S")
    for k, t in enumerate(thiols, 1):
        left, right = [(i, t, catalysts[4]) for i in imines]
        delta = actual[right] - actual[left]
        full, simple = [selectivity.predict(s, *right) - selectivity.predict(s, *left) for s in (state, reduced)]
        yield k, delta, full, simple


def force_signs(path, first=False):
    with np.load(path, allow_pickle=False) as f:
        z, r, force = f["z"].ravel(), f["R"], f["F"]
    if r.shape != (627983, 12, 3) or force.shape != r.shape:
        raise ValueError("Expected the MD17 benzene 2017 trajectory")
    ids = np.sort(np.random.default_rng(42).permutation(len(r))[2000:])
    total = opposite = corrected = local = 0
    for start in range(0, len(ids), 2048):
        sel = ids[start:start + 2048]
        coords = r[sel]
        c, h = ring(z, coords)
        attached = np.argmin(np.sum((h[:, :, None] - coords[:, None]) ** 2, axis=-1), axis=-1)
        vectors = force[sel[:, None], attached]
        g = geometry(c, h)
        truth = sign(project(vectors, g["n"]))
        disagree = g["disagree"] & (truth != 0)
        if first and disagree.any():
            i, j = np.argwhere(disagree)[0]
            return (sel[i] + 1, attached[i, j] + 1, g["f"][i, j], g["dt"][i, j],
                    g["pred"]["tilt"][i, j], g["pred"]["third"][i, j], truth[i, j])
        total += int((truth != 0).sum())
        opposite += int(disagree.sum())
        corrected += int(((g["pred"]["third"] == truth) & disagree).sum())
        local += int(((g["pred"]["tilt"] == truth) & disagree).sum())
    return total, opposite, local, corrected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("barrier", "selectivity", "benzene", "site"))
    parser.add_argument("--md17", type=Path, default=DATA / "md17_benzene2017.npz")
    args = parser.parse_args()
    if args.task == "barrier":
        print("Group   exchange   pairs   median change   mean of four predicted medians (kcal/mol)")
        for col, old, new, change in barriers():
            med = np.median(change, axis=0)
            group = "Leaving" if col == 4 else "Incoming"
            print(f"{group}   {old} to {new}   {len(change)}   {med[0]:.3f}   {med[1:].mean():.3f}")
    elif args.task == "selectivity":
        print("I4 minus I2, catalyst 5   measured   complete   reduced (kcal/mol)")
        for k, delta, full, simple in preference():
            print(f"T{k}   {delta:.4f}   {full:.4f}   {simple:.4f}")
    elif args.task == "site":
        frame, atom, h, d, local, third, target = force_signs(args.md17, first=True)
        print(f"Frame {frame}   atom {atom}   h {h:.6f} rad   D {d:.6f}")
        print(f"Local {local:+.0f}   one-third {third:+.0f}   reference {target:+.0f}")
    else:
        total, opposite, local, third = force_signs(args.md17)
        print(f"{opposite} opposite predictions among {total} C-H sites")
        print(f"Local inclination {local} ({100 * local / opposite:.2f}%)")
        print(f"One-third rule {third} ({100 * third / opposite:.2f}%)")


if __name__ == "__main__":
    main()
