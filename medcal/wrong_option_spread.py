"""How evenly does a model spread probability across the wrong options?

For each question, take the probabilities on the 3 options that are not the gold
answer and renormalize them to sum to 1 (keeps only the shape). Report:
  evenness   normalized entropy of that shape (1 = perfectly even, 0 = all on one option)
  top share  fraction of the wrong-option mass on the single most-favored wrong option
  wrong mass total probability on the wrong options (to check the shape change is not
             just a confidence change)

Compares model B against model A on the same questions (paired, 95% bootstrap CI),
on all questions, questions both get wrong, and questions both get right.

Usage (CPU only, reads saved predictions):
  python -m medcal.wrong_option_spread A/predictions.jsonl B/predictions.jsonl
"""
import argparse
import json

import numpy as np


def load(path):
    rows = [json.loads(line) for line in open(path)]
    ids = [r["id"] for r in rows]
    probs = np.array([r["probs_abcd"] for r in rows])
    gold = np.array(["ABCD".index(r["true_label"]) for r in rows])
    wrong = probs[np.arange(4) != gold[:, None]].reshape(-1, 3)
    shape = wrong / wrong.sum(1, keepdims=True)
    return ids, {
        "evenness": -(shape * np.log(shape + 1e-12)).sum(1) / np.log(3),
        "top share": shape.max(1),
        "wrong mass": wrong.sum(1),
    }, probs.argmax(1) == gold


def mean_diff_ci(d, rng, n_boot=4000):
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return f"{d.mean():+.4f} [{np.quantile(boots, 0.025):+.4f}, {np.quantile(boots, 0.975):+.4f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference predictions.jsonl (e.g. CE)")
    ap.add_argument("b", help="comparison predictions.jsonl (e.g. CE + Brier)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ids_a, a, right_a = load(args.a)
    ids_b, b, right_b = load(args.b)
    if ids_a != ids_b:
        raise SystemExit("The two files do not contain the same questions in the same order.")
    rng = np.random.default_rng(args.seed)

    print(f"A = {args.a}\nB = {args.b}")
    subsets = {
        "all": np.ones(len(ids_a), bool),
        "both wrong": ~right_a & ~right_b,
        "both right": right_a & right_b,
    }
    for name, m in subsets.items():
        print(f"\n[{name}, n={m.sum()}]   A -> B   diff (B - A) [95% CI]")
        for metric in a:
            print(f"  {metric:<11} {a[metric][m].mean():.3f} -> {b[metric][m].mean():.3f}   "
                  f"{mean_diff_ci(b[metric][m] - a[metric][m], rng)}")


if __name__ == "__main__":
    main()
