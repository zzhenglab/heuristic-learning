import csv
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def benchmark():
    rows = read("benchmarks")
    for arm in ["hl", "augmented"]:
        ratios = []
        for r in rows:
            loss = mean(float(r[f"{arm}_{j}"]) for j in range(1, 5))
            ratios.append(loss / float(r["reference"]))
        print(f"{arm}   relative loss {mean(ratios):.4f}   reduction {100 * (1 - mean(ratios)):.1f}%")
    gain = [100 * (1 - float(r["feedback"]) / float(r["constant"])) for r in read("feedback")]
    print(f"Feedback   {sum(g > 0 for g in gain)}/{len(gain)} improved   median {median(gain):.2f}%")


def energies():
    rows = read("energies")
    def avg(method, size):
        return mean(float(r["mae"]) for r in rows if r["training"] == str(size) and r["method"] == method)
    ref = avg("SchNet", 1000)
    for size in [250, 1000]:
        err = avg("HL", size)
        print(f"HL ({size})   mean MAE {err:.4f} kcal/mol   SchNet (1000) / HL {ref / err:.2f}")


if __name__ == "__main__":
    benchmark()
    energies()
