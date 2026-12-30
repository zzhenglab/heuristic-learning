import argparse
from pathlib import Path
import numpy as np
from analysis.benzene_energy import energy, forces


def read_xyz(path):
    frames = []
    elements = None
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if int(line) != 12:
                raise ValueError("Expected 12 atoms per benzene geometry")
            next(f)
            labels, coords = [], []
            for _ in range(12):
                atom, x, y, z, *_ = next(f).split()
                labels.append({"C": 6, "H": 1}[atom.capitalize()])
                coords.append([float(x), float(y), float(z)])
            if labels.count(6) != 6 or labels.count(1) != 6:
                raise ValueError("Expected C6H6")
            if elements is None:
                elements = labels
            elif elements != labels:
                raise ValueError("Atom order differs between frames")
            frames.append(coords)
    if not frames or not np.isfinite(frames).all():
        raise ValueError("Expected finite XYZ coordinates in angstrom")
    return np.array(elements), np.array(frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--forces", action="store_true")
    args = p.parse_args()
    atoms, coords = read_xyz(args.file)
    energies = energy(atoms, coords)
    vectors = forces(atoms, coords) if args.forces else None
    for i, value in enumerate(energies):
        print(f"Frame {i + 1}   {value:.6f} kcal/mol")
        if vectors is not None:
            print("Atom        Fx             Fy             Fz   (kcal/mol/angstrom)")
            for j, force in enumerate(vectors[i], 1):
                print(f"{j:4d} " + " ".join(f"{v:14.7f}" for v in force))


if __name__ == "__main__":
    main()
