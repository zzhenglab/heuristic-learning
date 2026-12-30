from precursors import read
from inorganic import FINAL, elements, fit, predict
from balance import allocate, atoms, compete


def results():
    data = read("precursors")
    routes = dict(data["train"] + data["test"])
    for fold in read("folds"):
        held = set(fold)
        model = fit({q: v for q, v in routes.items() if q not in held})
        reduced = dict(model, flags=FINAL.replace("NL", ""))
        for q in fold:
            if not {"Si", "O", "N"} <= elements(q):
                continue
            options, kind, residual = compete(model, q)
            sets = [set(v) for v in routes[q]]
            short = [v for v, _ in options]
            a, b = (short[0], short[-1]) if short else ([], [])
            candidates = (predict(reduced, q), predict(model, q), a, b)
            matched = tuple(int(set(v) in sets) for v in candidates)
            yield q, kind, residual, matched


def multiple(q, kind):
    if kind not in ("tie", "unique"):
        return False
    t = atoms(q)
    return max(0, t["N"] - 4*t["Si"]/3) < min(t["Al"], t["N"])


def summarize(label, group):
    hits = [sum(col) for col in zip(*(r[3] for r in group))]
    print(label, len(group), *hits, sep="   ")


def main():
    for amounts in allocate(5, 1, 7):
        left = " + ".join(f"{6*x} {p}" for p, x in amounts.items())
        print(f"{left}  ->  6 Si5AlON7")
    rows = list(results())
    print("Targets   n   without N allocation   with N allocation   prefer AlN   prefer Si3N4")
    summarize("All", rows)
    varied = [r for r in rows if multiple(r[0], r[1])]
    for label, group in (("Closed", [r for r in varied if r[2] == 0]), ("Oxygen exchange", varied)):
        summarize(label, group)
        summarize("  Tied minimum", [r for r in group if r[1] == "tie"])
        summarize("  Unique minimum", [r for r in group if r[1] == "unique"])


if __name__ == "__main__":
    main()
