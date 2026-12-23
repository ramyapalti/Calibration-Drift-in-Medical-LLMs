"""Same figures as medcal.gap_figure, with the full-data runs continued to 3 epochs
(ce_s42 -> ce_s42_2ep -> ce_s42_3ep, etc.); the stress panel is unchanged. MedQA validation:
  confidence_gap_3ep.png  mean confidence - accuracy
  acc_conf_3ep.png        accuracy and mean confidence as separate lines

Uses whichever evaluations exist in outputs/eval (missing ones are skipped):
    python -m medcal.gap_figure_3ep        # writes both PNGs to outputs/figures/val/

Snapshot evaluations past epoch 1 use the base run name, e.g. ce_s42_step1600_val
(the step number says which epoch, so they cannot collide with the 1-epoch snapshots).
Snapshots for steps 637-1272 live in /runs/<run>_2ep/snapshots, steps 1273-1908 in /runs/<run>_3ep/snapshots.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .gap_figure import COLORS, E, FULL_STEPS, FULL_TOTAL, STRESS_EPOCHS, STRESS_STEPS, STRESS_TOTAL
from .plots import plot_accuracy_confidence, plot_confidence_gap

LATER_STEPS = (960, 1600)   # epochs ≈ 1.5 and 2.5 (with the finals at 2 and 3: one point every half epoch)


def _full_series(run):
    pts = [(0, f"{E}/baseline_val/predictions.jsonl")]
    pts += [(s / FULL_TOTAL, f"{E}/{run}_step{s}_val/predictions.jsonl") for s in FULL_STEPS + LATER_STEPS]
    pts += [(1, f"{E}/{run}_val/predictions.jsonl"),
            (2, f"{E}/{run}_2ep_val/predictions.jsonl"),
            (3, f"{E}/{run}_3ep_val/predictions.jsonl")]
    return pts


def _stress_series(run):
    pts = [(0, f"{E}/baseline_val/predictions.jsonl")]
    pts += [(s * STRESS_EPOCHS / STRESS_TOTAL, f"{E}/{run}_step{s}_val/predictions.jsonl") for s in STRESS_STEPS]
    pts.append((STRESS_EPOCHS, f"{E}/{run}_val/predictions.jsonl"))
    return pts


def main(out="outputs/figures/val/confidence_gap_3ep.png", out_acc_conf="outputs/figures/val/acc_conf_3ep.png"):
    runs = {"CE": ("ce_s42", "stress_ce_s42"),
            "CE + Brier (λ = 1)": ("brier_l1_s42", "stress_brier_l1_s42"),
            "CE + Brier (λ = 5)": ("brier_l5_s42", "stress_brier_l5_s42")}
    panels = {
        "Full data (10,176 questions), 3 epochs": {k: _full_series(full) for k, (full, _) in runs.items()},
        f"Stress test (1,000 questions), {STRESS_EPOCHS} epochs": {k: _stress_series(st) for k, (_, st) in runs.items()},
    }
    for plot, path in [(plot_confidence_gap, out), (plot_accuracy_confidence, out_acc_conf)]:
        fig = plot(panels, COLORS)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
        print("Saved", path)


if __name__ == "__main__":
    main(*sys.argv[1:])
