import argparse
import itertools
import json
import math
import os
from pathlib import Path
import runpy

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TASKS = ("suzuki", "amination", "hydration", "logd", "barrier", "benzene", "modulus", "perovskite", "precursors")
METRICS = ("RMSE", "RMSE", "RMSE", "RMSE", "MAE", "MAE", "MAE", "MAE", "list error (%)")


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def order(x, elements):
    carbon, hydrogen = x[:, elements == 6], x[:, elements == 1]
    rows = np.arange(len(x))
    ch = ((carbon[:, :, None] - hydrogen[:, None]) ** 2).sum(3)
    link = ch.argmin(2)
    first = ch.min(2).argmin(1)
    cc = ((carbon[:, :, None] - carbon[:, None]) ** 2).sum(3)
    cc[:, np.arange(6), np.arange(6)] = np.inf
    neighbours = cc.argsort(axis=2)[:, :, :2]
    seq = [first, neighbours[rows, first, 0]]
    for _ in range(4):
        left, right = neighbours[rows, seq[-1]].T
        seq.append(np.where(left == seq[-2], right, left))
    k = np.stack(seq, axis=1)
    if not np.all(np.sort(k, axis=1) == np.arange(6)) or not np.all(np.sort(link, axis=1) == np.arange(6)):
        raise ValueError("Expected one benzene ring and six distinct C–H bonds")
    i = rows[:, None]
    return np.concatenate((carbon[i, k], hydrogen[i, link[i, k]]), axis=1)


def benzene(path, development):
    with np.load(path, allow_pickle=False) as raw:
        xyz, y, z = raw["R"], raw["E"].reshape(-1), raw["z"]
    if xyz.shape != (627983, 12, 3):
        raise ValueError("Expected MD17 benzene 2017")
    ids = np.random.Generator(np.random.PCG64(42)).permutation(len(y))
    train = ids[:1000]
    test = ids[1000:2000] if development else np.sort(ids[2000:])
    query = np.empty((len(test), 12, 3))
    for i in range(0, len(test), 4096):
        query[i:i+4096] = order(xyz[test[i:i+4096]], z)
    return order(xyz[train], z), y[train], query, y[test]


def dataset(task, development=False, md17=None):
    if task == "benzene":
        return benzene(md17 or DATA / "md17_benzene2017.npz", development)
    if task == "precursors":
        d = read(task)
        fit = set(d["fit"])
        tr = [(q, tuple(map(tuple, routes))) for q, routes in d["train"]]
        if development:
            te = [r for j, r in enumerate(tr) if j not in fit]
            tr = [tr[j] for j in d["fit"]]
        else:
            te = d["test"]
        return tuple(tr), None, [q for q, _ in te], [r for _, r in te]
    if task in ("logd", "hydration"):
        d = read(task)
        if task == "logd":
            tr = [d["train"][i] for i in d["fit" if development else "outer"]]
            te = [d["train"][i] for i in d["dev"]] if development else d["test"]
        else:
            tr, te = d["fit"], d["dev" if development else "test"]
        return [r[0] for r in tr], np.array([r[1] for r in tr]), [r[0] for r in te], np.array([r[1] for r in te])
    with np.load(DATA / (task + ".npz"), allow_pickle=False) as f:
        d = dict(f)
    if task == "barrier":
        return d["X"], d["y"], d["D" if development else "Q"], d["dy" if development else "v"]
    take = d["fit"] if development else d.get("outer", slice(None))
    if task == "modulus":
        keys = ("c", "d", "v", "s", "lo", "hi")
        x = {k: d[k][take] for k in keys}
        q = {k: d[k][d["dev"]] if development else d["q_" + k] for k in keys}
        v = d["y"][d["dev"]] if development else d["target"]
    else:
        x = d["X"][take]
        q = d["X"][d["dev"]] if development else d["Q"]
        v = d["y"][d["dev"]] if development else d["v"]
    return x, d["y"][take], q, v


def program(task, path):
    env = dict(np=np, math=math, itertools=itertools, la=linalg)
    if task == "amination":
        env["LEVELS"] = tuple(map(tuple, read("amination_levels")))
    return runpy.run_path(str(path), init_globals=env)


def predict(task, path, inputs):
    x, y, q = inputs
    f = program(task, path)
    state = f["fit"](x) if task == "precursors" else f["fit"](x, y)
    if task in ("hydration", "barrier", "benzene", "precursors"):
        state = state[0]
    predict_fn = program(task, path)["predict"]
    if task == "precursors":
        return [predict_fn(state, formula) for formula in q]
    if task == "modulus":
        pred = predict_fn(q, state)
    elif task == "benzene":
        pred = np.concatenate([predict_fn(state, q[i:i+1024]) for i in range(0, len(q), 1024)])
    else:
        pred = predict_fn(state, q)
    pred = np.asarray(pred, dtype=float)
    size = len(q["v"]) if task == "modulus" else len(q)
    if pred.shape != (size,) or not np.isfinite(pred).all():
        raise ValueError("Expected one finite prediction per observation")
    return np.clip(pred, 0, 100) if task in ("suzuki", "amination") else pred


def loss(task, pred, actual):
    if len(pred) != len(actual):
        raise ValueError("The prediction and observation counts differ")
    if task == "precursors":
        hits = 0
        for result, routes in zip(pred, actual):
            if isinstance(result, list) and result and all(isinstance(s, str) and s for s in result):
                guess = set(result) - {"O2", "H2O"}
                hits += any(guess == set(route) for route in routes)
        return 100 * (1 - hits / len(actual))
    error = np.asarray(pred) - actual
    if task in TASKS[:4]:
        return np.sqrt(np.mean(error ** 2))
    return np.mean(np.abs(error))


def selected(task, arm, run):
    return ROOT / "programs" / task / f"{arm}_{run}.py"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("--arm", choices=("hl", "augmented", "both"), default="augmented")
    p.add_argument("--run", type=int, choices=range(1, 5))
    p.add_argument("--candidate", type=Path)
    p.add_argument("--md17", type=Path)
    args = p.parse_args()
    task = args.task
    x, y, q, actual = dataset(task, args.candidate is not None, args.md17)
    metric = METRICS[TASKS.index(task)]
    if args.candidate:
        pred = predict(task, args.candidate, (x, y, q))
        print(f"Development {metric} {loss(task, pred, actual):.8f}")
        return
    for arm in (("hl", "augmented") if args.arm == "both" else (args.arm,)):
        scores = []
        for i in ([args.run] if args.run else range(1, 5)):
            pred = predict(task, selected(task, arm, i), (x, y, q))
            scores.append(loss(task, pred, actual))
            print(f"{task} {arm} {i} {metric} {scores[-1]:.8f}", flush=True)
        if len(scores) > 1:
            print(f"{arm} mean {metric} {np.mean(scores):.8f}")


if __name__ == "__main__":
    main()
