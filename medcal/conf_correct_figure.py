"""Mean confidence on correctly vs. incorrectly answered MedQA validation questions, over training.

Solid = questions the model answers correctly, dashed = questions it answers incorrectly
(each model's own right/wrong split at that snapshot). Two panels, like medcal.gap_figure_3ep:
full-data runs over 3 epochs, and the stress runs over 5 epochs. Uses every evaluation found
in outputs/eval; missing ones are skipped.

CPU only:
    python -m medcal.conf_correct_figure   # writes outputs/figures/val/conf_correct_incorrect.png
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from .gap_figure import COLORS, E, FULL_TOTAL, STRESS_EPOCHS, STRESS_TOTAL
from .plots import INK2, _style, load_predictions

RUNS = {"CE": ("ce_s42", "stress_ce_s42"),
        "CE + Brier (λ = 1)": ("brier_l1_s42", "stress_brier_l1_s42"),
        "CE + Brier (λ = 5)": ("brier_l5_s42", "stress_brier_l5_s42")}


def _conf_split(path):
    _, P, y = load_predictions(path)
    conf, right = P.max(1), P.argmax(1) == y
    return conf[right].mean(), conf[~right].mean()


def _points(run, total_steps, finals):
    """{epoch: predictions path} from step snapshots plus named final evaluations."""
    pts = {0.0: f"{E}/baseline_val/predictions.jsonl"}
    for d in Path(E).glob(f"{run}_step*_val"):
        m = re.fullmatch(rf"{re.escape(run)}_step(\d+)_val", d.name)
        if m:
            pts[int(m.group(1)) / total_steps] = str(d / "predictions.jsonl")
    for epoch, name in finals:
        pts[float(epoch)] = f"{E}/{name}/predictions.jsonl"
    return {k: v for k, v in sorted(pts.items()) if Path(v).exists()}


def main(out="outputs/figures/val/conf_correct_incorrect.png"):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = [
        ("Full data (10,176 questions), 3 epochs", 0, FULL_TOTAL,
         lambda r: [(1, f"{r}_val"), (2, f"{r}_2ep_val"), (3, f"{r}_3ep_val")]),
        (f"Stress test (1,000 questions), {STRESS_EPOCHS} epochs", 1, STRESS_TOTAL / STRESS_EPOCHS,
         lambda r: [(STRESS_EPOCHS, f"{r}_val")]),
    ]
    for title, idx, steps_per_epoch, finals in panels:
        ax = axes[idx]
        for label, runs in RUNS.items():
            pts = _points(runs[idx], steps_per_epoch, finals(runs[idx]))
            x = np.array(list(pts)); cr, ci = np.array([_conf_split(p) for p in pts.values()]).T
            ax.plot(x, cr, "-o", color=COLORS[label], lw=1.6, ms=3.5)
            ax.plot(x, ci, "--s", color=COLORS[label], lw=1.6, ms=3.5)
        ax.set_title(title)
        ax.set_xlabel("Epochs over the training set")
    axes[0].set_ylabel("Mean confidence")
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for l, c in COLORS.items()]
    handles += [plt.Line2D([], [], color=INK2, ls="-", marker="o", label="On correct answers"),
                plt.Line2D([], [], color=INK2, ls="--", marker="s", label="On incorrect answers")]
    axes[0].legend(handles=handles, frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("Saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
