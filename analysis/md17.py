import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

BASE = Path(__file__).resolve().parent / "energies"
NAMES = ("malonaldehyde", "uracil", "salicylic_acid", "aspirin")


def fit_and_predict(run, z, x, y, q):
    program = BASE / f"run{run}"
    with TemporaryDirectory() as tmp:
        tr, state, query, out = [Path(tmp) / f"{name}.npz" for name in ("train", "state", "query", "output")]
        np.savez(tr, z=z, R=x, E=y)
        subprocess.run([sys.executable, "-B", program / "fit.py", tr, state], check=True)
        result = []
        for start in range(0, len(q), 4096):
            np.savez(query, z=z, R=q[start:start+4096])
            subprocess.run([sys.executable, "-B", program / "predict.py", state, query, out], check=True)
            with np.load(out, allow_pickle=False) as f:
                result.append(f["E"].reshape(-1))
    return np.concatenate(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("molecule", choices=NAMES)
    p.add_argument("file", type=Path)
    p.add_argument("--train", type=int, choices=(250, 1000), default=250)
    p.add_argument("--run", type=int, choices=range(1, 7))
    args = p.parse_args()
    with np.load(args.file, allow_pickle=False) as d:
        z, coords, energy = d["z"].reshape(-1), d["R"], d["E"].reshape(-1)
    i = NAMES.index(args.molecule)
    if len(energy) != (993237, 133770, 320231, 211762)[i]:
        raise ValueError("Expected the original MD17 trajectory for the selected molecule")
    rng = np.random.default_rng(9202 + i)
    tr = rng.permutation(int(.7 * len(energy)))[:args.train]
    test = slice(int(.8 * len(energy)), None)
    for run in ([args.run] if args.run else range(1, 7)):
        pred = fit_and_predict(run, z, coords[tr], energy[tr], coords[test])
        print(args.molecule, run, args.train, f"{np.mean(np.abs(pred - energy[test])):.6f} kcal/mol", flush=True)


if __name__ == "__main__":
    main()
