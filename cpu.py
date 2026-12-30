import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from statistics import median
import numpy as np
from xyz import read_xyz, energy, forces


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--forces", action="store_true")
    args = p.parse_args()
    if args.batch < 1 or args.repeat < 1:
        p.error("Batch size and repetition count must be positive")
    z, frames = read_xyz(args.file)
    x = frames[np.arange(args.batch) % len(frames)]
    function = forces if args.forces else energy
    for _ in range(2):
        function(z, x)
    wall, cpu = [], []
    for _ in range(args.repeat):
        t, c = perf_counter_ns(), process_time_ns()
        calls = 0
        while True:
            values = function(z, x)
            calls += 1
            if perf_counter_ns() - t >= 150_000_000:
                break
        scale = 1000 * calls * len(x)
        cpu.append((process_time_ns() - c) / scale)
        wall.append((perf_counter_ns() - t) / scale)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite prediction")
    print(f"{function.__name__}   {len(x)} geometries   {args.repeat} repeats")
    print(f"Median wall time {median(wall):.3f} us/geometry")
    print(f"Median CPU time {median(cpu):.3f} us/geometry")


if __name__ == "__main__":
    main()
