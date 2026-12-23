"""Brier score on the training batches vs. on MedQA validation, full-data runs over 3 epochs.

Left:  Brier score of each training batch, from <run>_3ep/train_log.json (logged for every
       run, including plain CE), smoothed with a centred moving average.
Right: Brier score on the full validation set (1,272 questions) at every evaluated snapshot
       found in outputs/eval (<run>_step<S>_val, <run>_val, <run>_2ep_val, <run>_3ep_val),
       with the frozen model as a horizontal reference line.

CPU only, reads saved logs and predictions; missing evaluations are skipped:
    python -m medcal.brier_train_val_figure   # writes outputs/figures/val/brier_train_val_3ep.png
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from .gap_figure import COLORS, E, FULL_TOTAL
from .plots import INK2, _style

RUNS = {"CE": "ce_s42", "CE + Brier (λ = 1)": "brier_l1_s42", "CE + Brier (λ = 5)": "brier_l5_s42"}
SMOOTH = 64  # training steps (~0.1 epoch)


def _brier(path):
    return json.load(open(Path(path).parent / "metrics.json"))["brier"]


def _val_series(run):
    pts = {}
    for d in Path(E).glob(f"{run}_step*_val"):
        m = re.fullmatch(rf"{re.escape(run)}_step(\d+)_val", d.name)
        if m and (d / "metrics.json").exists():
            pts[int(m.group(1))] = _brier(d / "metrics.json")
    for steps, name in [(FULL_TOTAL, f"{run}_val"), (2 * FULL_TOTAL, f"{run}_2ep_val"), (3 * FULL_TOTAL, f"{run}_3ep_val")]:
        if (Path(E) / name / "metrics.json").exists():
            pts[steps] = _brier(Path(E) / name / "metrics.json")
    s = sorted(pts)
    return np.array(s) / FULL_TOTAL, np.array([pts[k] for k in s])


def _train_series(run):
    log = json.load(open(f"outputs/{run}_3ep/train_log.json"))
    step = np.array([r["step"] for r in log]); brier = np.array([r["brier"] for r in log])
    k = np.ones(SMOOTH) / SMOOTH
    return np.convolve(step, k, "valid") / FULL_TOTAL, np.convolve(brier, k, "valid")


def main(out="outputs/figures/val/brier_train_val_3ep.png"):
    plt = _style()
    fig, (tr, va) = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, run in RUNS.items():
        x, y = _train_series(run)
        tr.plot(x, y, color=COLORS[label], lw=1.6, label=label)
        x, y = _val_series(run)
        va.plot(x, y, "-o", color=COLORS[label], lw=1.6, ms=3.5, label=label)
    base = Path(E) / "baseline_val" / "metrics.json"
    if base.exists():
        b = _brier(base)
        va.axhline(b, ls=":", lw=1.2, color=INK2)
        va.text(3.0, b - 0.006, f"Frozen MedGemma ({b:.3f})", ha="right", va="top", color=INK2, fontsize=9)
    tr.set_title("Training batches (smoothed)")
    va.set_title("Validation set (1,272 questions)")
    for ax in (tr, va):
        ax.set_xlabel("Epochs over the training set")
        ax.set_xlim(0, 3.05)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
    tr.set_ylabel("Brier score (lower is better)")
    tr.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("Saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
