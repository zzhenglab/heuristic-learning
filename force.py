import argparse
from pathlib import Path
import numpy as np
from xyz import read_xyz
from analysis.benzene_energy import ring
from analysis.geometry import geometry, sign


EXAMPLE = Path(__file__).resolve().parent / "examples" / "benzene_62.xyz"


def directions(h, D):
    local = sign(-h)
    corrected = sign(-(h + D/3))
    return local, corrected


def site(file, atom):
    elements, frames = read_xyz(file)
    if not 1 <= atom <= len(elements) or elements[atom-1] != 1:
        raise ValueError("Select a hydrogen atom by its one-based XYZ index")
    carbon, hydrogen = ring(elements, frames)
    which = (hydrogen == frames[:, atom-1, None, :]).all(axis=-1)
    if not np.all(which.sum(axis=1) == 1):
        raise ValueError("Could not identify the C–H bond")
    g = geometry(carbon, hydrogen)
    return g["f"][which], g["dt"][which]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="?", default=EXAMPLE)
    p.add_argument("--atom", type=int, default=8)
    args = p.parse_args()
    h, D = site(args.file, args.atom)
    local, corrected = directions(h, D)
    print("Atom    h (rad)           D    Local    Corrected")
    for hi, di, a, b in zip(h, D, local, corrected):
        print(f"{args.atom:4d} {hi:10.6f} {di:11.6f} {a:+8d} {b:+12d}")


if __name__ == "__main__":
    main()
