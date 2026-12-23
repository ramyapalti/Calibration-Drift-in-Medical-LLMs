"""How each model splits its probability across the 3 wrong options, as a PNG table.

For each question: take the probabilities on the 3 options that are not the correct
answer, rescale them to shares of 100%, and sort them largest -> smallest. Then average
each position (largest, middle, smallest) over the questions. An even split is 33/33/33.

Columns: all questions, and only the questions that model gets wrong (its top answer
is not the correct one).

Usage (CPU only, reads saved predictions):
  python -m medcal.wrong_option_table              # writes outputs/figures/val/wrong_option_spread.png
  python -m medcal.wrong_option_table --epochs 3   # QLoRA rows after 3 epochs -> wrong_option_spread_3ep.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = [  # (label, run under outputs/eval/)
    ("Frozen MedGemma", "baseline_val"),
    ("QLoRA, CE", "ce_s42_val"),
    ("QLoRA, CE + Brier (λ = 1)", "brier_l1_s42_val"),
    ("QLoRA, CE + Brier (λ = 5)", "brier_l5_s42_val"),
    ("Stress test, CE", "stress_ce_s42_val"),
    ("Stress test, CE + Brier (λ = 5)", "stress_brier_l5_s42_val"),
]


def sorted_wrong_shares(path):
    """Per question: the 3 wrong-option shares sorted largest -> smallest, and whether the model was right."""
    rows = [json.loads(line) for line in open(path)]
    probs = np.array([r["probs_abcd"] for r in rows])
    gold = np.array(["ABCD".index(r["true_label"]) for r in rows])
    wrong = probs[np.arange(4) != gold[:, None]].reshape(-1, 3)
    shares = -np.sort(-wrong / wrong.sum(1, keepdims=True), axis=1)
    return shares, probs.argmax(1) == gold


def fmt(shares):
    return " / ".join(f"{v:.0%}" for v in shares.mean(0)) + f"\n(n = {len(shares)})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="outputs/eval")
    ap.add_argument("--out", default=None,
                    help="default: outputs/figures/val/wrong_option_spread.png (wrong_option_spread_3ep.png with --epochs 3)")
    ap.add_argument("--epochs", type=int, default=1, choices=(1, 2, 3),
                    help="use the 2- or 3-epoch evals (<run>_2ep_val / <run>_3ep_val) for the full-data QLoRA rows")
    args = ap.parse_args()
    if args.out is None:
        args.out = ("outputs/figures/val/wrong_option_spread.png" if args.epochs == 1
                    else f"outputs/figures/val/wrong_option_spread_{args.epochs}ep.png")

    runs = RUNS
    if args.epochs > 1:
        full = {"ce_s42_val", "brier_l1_s42_val", "brier_l5_s42_val"}
        runs = [(label, run.replace("_val", f"_{args.epochs}ep_val") if run in full else run) for label, run in RUNS]

    cells, labels = [], []
    for label, run in runs:
        shares, right = sorted_wrong_shares(f"{args.eval_dir}/{run}/predictions.jsonl")
        cells.append([fmt(shares), fmt(shares[~right])])
        labels.append(label)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axis("off")
    table = ax.table(cellText=cells, rowLabels=labels,
                     colLabels=["All questions", "Questions the model gets wrong"],
                     cellLoc="center", rowLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1, 2.8)
    for (r, c), t in table.get_celld().items():
        t.set_edgecolor("#cccccc")
        if r == 0 or c == -1:
            t.set_text_props(weight="bold")
            t.set_facecolor("#f2f2f2")
    when = "" if args.epochs == 1 else f"; QLoRA rows after {args.epochs} epochs"
    ax.set_title(f"How the probability on the 3 wrong options is split (MedQA validation, 1,272 questions{when})\n"
                 "Average share of the wrong-option probability: largest / middle / smallest.  "
                 "Even split = 33% / 33% / 33%.", fontsize=10.5, pad=10)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
