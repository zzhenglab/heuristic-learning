import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import dataset, program, read
from predict import BASES, MODEL, STEPS, predict
from revisions import version
import numpy as np


def base_model(rule, state, step, conditions):
    learned, _, (train,) = state
    variance, modes, alpha, center, scale, correction = learned
    ligand_axis, base_axis = (2, 3) if step == 2 else (0, 1)
    query, _ = rule["_codes"](conditions)
    bases = (query[:, 0] // 4) % 8
    pair = query[0, 0] // 32

    def kernel(value):
        factors = list(modes)
        factors[base_axis] = np.full_like(modes[base_axis], value)
        tables = rule["_tables"](variance, factors)
        return rule["_kernel"](query[:1], train, tables, modes[ligand_axis])[0]

    constant = kernel(0.0)
    slope = kernel(1.0) - constant
    weights = np.zeros((8, 2))
    np.add.at(weights, (train[:, 0] // 4) % 8, slope[:, None] * alpha)
    return dict(similarity=modes[base_axis][bases], weights=weights * scale,
                intercept=(constant @ alpha) * scale + center,
                correction=float(correction if step == 2 else correction[pair]),
                mix=0.72 if step == 2 else 0.65)


def refit():
    x, y, query, measured = dataset("suzuki")
    levels = read("suzuki_levels")
    fixed = ("OTf", "Boronic Ester", "P(Cy)3", "THF")
    columns = [0, 1, 2, 4]
    key = [levels[j].index(v) for j, v in zip(columns, fixed)]
    ids = np.flatnonzero((query[:, columns] == key).all(axis=1))
    by_base = {levels[3][query[i, 3]]: i for i in ids}
    if len(ids) != 4 or set(by_base) != set(BASES):
        raise ValueError("Expected four held-out bases for 1c–2b")
    rows = [by_base[base] for base in BASES]
    conditions = query[rows]
    models, estimates = [], []
    for step in STEPS:
        rule = program("suzuki", version("suzuki", step))
        state = rule["fit"](x, y)
        models.append(base_model(rule, state, step, conditions))
        estimates.append(rule["predict"](state, conditions))
    arrays = {key: np.stack([m[key] for m in models]) for key in models[0]}
    return arrays, np.column_stack(estimates), measured[rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    arrays, reference, measured = refit()
    if args.save:
        np.savez_compressed(MODEL, **arrays)
    scores = np.array([predict(base) for base in BASES])
    np.testing.assert_allclose(scores, reference, rtol=0, atol=1e-8)
    print("Base       Iteration 2   Iteration 4   Measured")
    for base, (early, late), value in zip(BASES, scores, measured):
        print(f"{base:<9}{early:13.2f}{late:14.2f}{value:11.2f}")


if __name__ == "__main__":
    main()
