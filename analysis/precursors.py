import json
from pathlib import Path
from inorganic import FINAL, elements, fit, predict, amounts

DATA = Path(__file__).resolve().parents[1] / "data"


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def main():
    data = read("precursors")
    folds = read("folds")
    routes = dict(data["train"] + data["test"])
    if set().union(*folds) != set(routes) or sum(map(len, folds)) != len(routes):
        raise ValueError("Every target must occur in exactly one test fold")
    count = total = reduced = 0
    for fold in folds:
        held = set(fold)
        training = {q: v for q, v in routes.items() if q not in held}
        full = fit(training)
        simple = dict(full, flags=FINAL.replace("NL", ""))
        for q in fold:
            if {"Si", "O", "N"} <= elements(q):
                count += 1
                answers = [set(v) for v in routes[q]]
                total += set(predict(full, q)) in answers
                reduced += set(predict(simple, q)) in answers
    print(f"Without nitrogen allocation {reduced}/{count}")
    print(f"With nitrogen allocation {total}/{count}")
    for q in ("HoSi30Al6O3N45", "Na1.5Si9.75Al2.25O0.75N15.25"):
        a = amounts(q)
        n = a["N"] - 4 * a["Si"] / 3
        print(f"{q}   remaining N {n:g}   Al outside AlN {a['Al'] - n:g}")


if __name__ == "__main__":
    main()
