import argparse
import csv
from pathlib import Path
import numpy as np
from geometry import geometry, sign

DATA = Path(__file__).resolve().parents[1] / "data"
BOHR = 0.529177210544
GRADIENT = 4.3597447222060e-18 * 6.02214076e23 / 4184 / BOHR
MODELS = ("tilt", "third", "smooth", "rotated", "ls5", "ls6", "exact")


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def recompute(h5, atom_map, excluded):
    group = h5[atom_map["group"]]
    coords = np.asarray(group["conformations"], dtype=float) * BOHR
    forces = -np.asarray(group["dft_total_gradient"], dtype=float)
    keep = np.ones(len(coords), dtype=bool)
    if excluded:
        keep[list(map(int, excluded.split()))] = False
    coords, forces = coords[keep], forces[keep]
    ring, sites, attached = [[int(x)-1 for x in atom_map[k].split()] for k in
                             ("ring_maps", "carbon_maps", "hydrogen_maps")]
    slots = [ring.index(c) for c in sites]
    c = coords[:, ring]
    h = np.full_like(c, np.nan)
    h[:, slots] = coords[:, attached]
    g = geometry(c, h)
    truth = sign(GRADIENT * np.sum(forces[:, attached] * g["n"][:, slots], axis=-1))
    valid = truth != 0
    agree = {key: valid & (g["pred"][key][:, slots] == truth) for key in MODELS}
    opposite = g["disagree"][:, slots] & valid
    counts = {key: int(mask.sum()) for key, mask in agree.items()}
    counts.update(sites=int(valid.sum()), disagreements=int(opposite.sum()),
                  third_correct_disagreements=int((agree["third"] & opposite).sum()))
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", type=Path)
    args = p.parse_args()
    data = rows("geometry")
    if args.hdf5:
        import h5py
        maps = {r["group"]: r for r in rows("spice")}
        with h5py.File(args.hdf5, "r") as h5:
            for line in data:
                atom_map = maps[line["group"]]
                counts = recompute(h5, atom_map, line["excluded_frames"])
                if any(v != int(line[k]) for k, v in counts.items()):
                    raise ValueError("Counts differ for molecule " + atom_map["group"])
                line.update(counts)
    total = sum(int(r["sites"]) for r in data)
    rates = np.array([[100 * int(r[m]) / int(r["sites"]) for m in MODELS] for r in data])
    gain = rates[:, 1] - rates[:, 0]
    samples = np.random.default_rng(2101).integers(len(gain), size=(5000, len(gain)))
    lo, hi = np.percentile(gain[samples].mean(axis=1), [2.5, 97.5])
    n = sum(int(r["disagreements"]) for r in data)
    hits = sum(int(r["third_correct_disagreements"]) for r in data)
    print(len(data), "molecules", total, "sites")
    for name, value in zip(MODELS, rates.mean(axis=0)):
        print(name, f"{value:.2f}%")
    print(f"Gain {gain.mean():.2f} percentage points (95% CI {lo:.2f} to {hi:.2f})")
    print(f"Opposite signs {hits}/{n} ({100 * hits / n:.2f}%)")


if __name__ == "__main__":
    main()
