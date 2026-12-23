"""Figures vs training epochs (CE vs CE + Brier, λ = 1 and 5), on MedQA validation:
  confidence_gap.png  mean confidence - accuracy
  acc_conf.png        accuracy and mean confidence as separate lines (the two parts of the gap)

Uses whichever evaluations exist in outputs/eval (missing snapshot evals are skipped):
    python -m medcal.gap_figure            # writes both PNGs to outputs/figures/val/
"""
from __future__ import annotations

import sys
from pathlib import Path

from .plots import plot_accuracy_confidence, plot_confidence_gap

E = "outputs/eval"
FULL_STEPS, FULL_TOTAL = (40, 160, 320, 480, 600), 636          # full-data runs: 1 epoch = 636 steps
STRESS_STEPS, STRESS_TOTAL, STRESS_EPOCHS = (60, 120, 180, 240), 313, 5
# λ = 1 stress run (stress_brier_l1_s42) was added later; its points appear once its evals are downloaded.
COLORS = {"CE": "#eb6834", "CE + Brier (λ = 1)": "#7a5cd6", "CE + Brier (λ = 5)": "#1baf7a"}


def _series(run, steps, to_epoch, final_epoch):
    pts = [(0, f"{E}/baseline_val/predictions.jsonl")]
    pts += [(to_epoch(s), f"{E}/{run}_step{s}_val/predictions.jsonl") for s in steps]
    pts.append((final_epoch, f"{E}/{run}_val/predictions.jsonl"))
    return pts


def main(out="outputs/figures/val/confidence_gap.png", out_acc_conf="outputs/figures/val/acc_conf.png"):
    full = lambda s: s / FULL_TOTAL
    stress = lambda s: s * STRESS_EPOCHS / STRESS_TOTAL
    panels = {
        "Full data (10,176 questions), 1 epoch": {
            "CE": _series("ce_s42", FULL_STEPS, full, 1),
            "CE + Brier (λ = 1)": _series("brier_l1_s42", FULL_STEPS, full, 1),
            "CE + Brier (λ = 5)": _series("brier_l5_s42", FULL_STEPS, full, 1),
        },
        f"Stress test (1,000 questions), {STRESS_EPOCHS} epochs": {
            "CE": _series("stress_ce_s42", STRESS_STEPS, stress, STRESS_EPOCHS),
            "CE + Brier (λ = 1)": _series("stress_brier_l1_s42", STRESS_STEPS, stress, STRESS_EPOCHS),
            "CE + Brier (λ = 5)": _series("stress_brier_l5_s42", STRESS_STEPS, stress, STRESS_EPOCHS),
        },
    }
    for plot, path in [(plot_confidence_gap, out), (plot_accuracy_confidence, out_acc_conf)]:
        fig = plot(panels, COLORS)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
        print("Saved", path)


if __name__ == "__main__":
    main(*sys.argv[1:])
