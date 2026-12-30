import argparse
from pathlib import Path
from evaluate import TASKS, METRICS, dataset, predict, loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("candidates", nargs="+", type=Path)
    p.add_argument("--md17", type=Path)
    p.add_argument("--constant", action="store_true")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if len(args.candidates) > 12:
        p.error("Supply at most twelve proposals in chronological order")
    if args.test and len(args.candidates) != 12:
        p.error("Testing requires twelve proposals")
    task = args.task
    metric = METRICS[TASKS.index(task)]
    x, y, q, truth = dataset(task, True, args.md17)
    scores = []
    for i, path in enumerate(args.candidates, 1):
        response = "Invalid proposal"
        try:
            pred = predict(task, path, (x, y, q))
            value = loss(task, pred, truth)
            scores.append((value, i, path))
            response = f"Development {metric} {value:.8f}"
        except (ValueError, ArithmeticError, SyntaxError, TypeError, KeyError, NameError, IndexError, ImportError, AttributeError):
            pass
        print(i, "Received" if args.constant else response, flush=True)
    if not args.test:
        return
    if not scores:
        p.error("No executable proposals")
    value, iteration, path = min(scores)
    x, y, q, truth = dataset(task, False, args.md17)
    score = loss(task, predict(task, path, (x, y, q)), truth)
    print(f"Selected iteration {iteration}   test {metric} {score:.8f}")


if __name__ == "__main__":
    main()
