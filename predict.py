import argparse
from pathlib import Path

import numpy as np


MODEL = Path(__file__).resolve().parent / "examples" / "suzuki_1c_2b.npz"
BASES = ("CsF", "Et3N", "K3PO4", "NaOH")
STEPS = (2, 4)


def predict(base):
    if base not in BASES:
        raise ValueError("Choose CsF, Et3N, K3PO4 or NaOH")
    with np.load(MODEL, allow_pickle=False) as fit:
        similarity = fit["similarity"][:, BASES.index(base)]
        mu = fit["intercept"] + np.einsum("ij,ijk->ik", similarity, fit["weights"])
        angle = np.clip(mu[:, 0] / 53.0, -np.pi / 2, np.pi / 2)
        curved = 52.0 + 53.0 * fit["correction"] * np.sin(angle)
        area = fit["mix"] * curved + (1 - fit["mix"]) * mu[:, 1]
    return tuple(map(float, np.clip(area, 0, 100)))


def main():
    parser = argparse.ArgumentParser(description="Predict product UV peak area for 1c–2b with PCy3 in THF.")
    parser.add_argument("base", nargs="?", choices=BASES)
    args = parser.parse_args()
    scores = {base: predict(base) for base in BASES}
    print("Product UV peak area (%)")
    print("Base       Iteration 2   Iteration 4")
    for base, (early, late) in scores.items():
        if args.base is None or base == args.base:
            print(f"{base:<9}{early:13.2f}{late:14.2f}")
    if args.base is None:
        for i, step in enumerate(STEPS):
            best = max(scores, key=lambda b: scores[b][i])
            print(f"Iteration {step} selects {best}")


if __name__ == "__main__":
    main()
