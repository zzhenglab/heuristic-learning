from itertools import product
import numpy as np
from policy import similarity, tendency
from search import screen, campaign


def means(options, history, queries):
    keys = sorted(options)
    n = len(history)
    late = n >= 8
    points = [q for q, _ in history] + queries
    y = np.array([v for _, v in history])
    z = np.log(35 / np.maximum(1.5, 101.5 - y))
    z = (z - z.mean()) / max(z.std(), 0.15)
    weight = np.array([1 / len(options[k]) for k in keys])
    weight /= weight.mean()
    prior = np.zeros(len(points))
    kernel = np.zeros((n, len(points)))
    for k, w in zip(keys, weight):
        levels = sorted(options[k])
        x = np.array([levels.index(q[k]) for q in points])
        observed = x[:n, None]
        role = np.array([tendency(k, v) for v in levels])
        prior += 0.6 * (role[x] - role.mean())
        score = x == observed
        if k != "aryl_halide":
            sim = similarity(levels, not late)
            c = np.sqrt((sim**2).mean(0)) if late else sim.mean(0)
            prior += (
                (0.04 if late else 0.15 * (n - 10) / 9) * (c[x] - c.mean()) / max(1e-5, c.std())
            )
            score = 0.7 * score + 0.3 * sim[observed, x]
        kernel += w * score
    kernel = 0.25 + np.exp(0.4 * (kernel - weight.sum()))
    weights = np.linalg.solve(kernel[:, :n] + 0.06 * np.eye(n), z - prior[:n])
    return prior[n:] + weights @ kernel[:, n:]


def choices():
    domain = screen()
    keys, options, values, _ = domain
    history = campaign(0, domain)
    bases = ("MTBD", "P2Et", "BTMG")
    halides = ("2-bromopyridine", "3-bromopyridine")
    assays = list(product(halides, sorted(options["additive"])))
    grid = [
        dict(aryl_halide=h, additive=a, base=b, ligand="t-BuXPhos")
        for h, a in assays
        for b in bases
    ]
    observed = np.array([values[tuple(q[k] for k in keys)] for q in grid]).reshape(-1, 3)
    traces, ranks = [], []
    for j in range(1, len(history) + 1):
        scores = means(options, history[:j], grid).reshape(-1, 3)
        ranks.append(np.bincount(scores.argmax(1), minlength=len(bases)))
        change = scores[:, 0] - scores[:, 1:].max(1)
        traces.append([change.min(), np.median(change), change.max()])
    return np.array(traces), assays, observed, ranks


def main():
    trace, assays, observed, ranks = choices()
    print("Observations   minimum   median   maximum   MTBD first   P2Et first   BTMG first")
    for j, row in enumerate(trace, 1):
        print(j, *(f"{v:.4f}" for v in row), *ranks[j - 1])
    for h in ("2-bromopyridine", "3-bromopyridine"):
        ix = [i for i, (halide, _) in enumerate(assays) if halide == h]
        favoured = (observed[ix, 0] > observed[ix, 1]).sum()
        print(f"{h}   higher yield with MTBD than P2Et in {favoured}/{len(ix)} pairs")


if __name__ == "__main__":
    main()
