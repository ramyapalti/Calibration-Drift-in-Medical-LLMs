"""Same figures as medcal.gap_figure_3ep, with the full-data runs continued to 5 epochs (GCP L4 runs
ce_s42_5ep etc.); the stress panel is unchanged. MedQA validation (1,272 questions):
  confidence_gap_5ep.png  mean confidence - accuracy
  acc_conf_5ep.png        accuracy and mean confidence as separate lines

Epochs 0-3 reuse the existing evaluations; epochs 3.5-5 come from the 5-epoch snapshots
(outputs/eval/<run>_5ep_step<N>_val, N = 2240, 2544, 2860, 3180; 636 steps = 1 epoch).
Missing evaluations are skipped:
    python -m medcal.gap_figure_5ep
"""
from __future__ import annotations

import sys
from pathlib import Path

from .gap_figure import COLORS, E, FULL_STEPS, FULL_TOTAL, STRESS_EPOCHS
from .gap_figure_3ep import LATER_STEPS, _stress_series
from .plots import plot_accuracy_confidence, plot_confidence_gap

STEPS_5EP = (2240, 2544, 2860, 3180)   # epochs ≈ 3.5, 4, 4.5, 5


def _full_series(run):
    pts = [(0, f"{E}/baseline_val/predictions.jsonl")]
    pts += [(s / FULL_TOTAL, f"{E}/{run}_step{s}_val/predictions.jsonl") for s in FULL_STEPS + LATER_STEPS]
    pts += [(1, f"{E}/{run}_val/predictions.jsonl"),
            (2, f"{E}/{run}_2ep_val/predictions.jsonl"),
            (3, f"{E}/{run}_3ep_val/predictions.jsonl")]
    pts += [(s / FULL_TOTAL, f"{E}/{run}_5ep_step{s}_val/predictions.jsonl") for s in STEPS_5EP]
    return pts


def main(out="outputs/figures/val/confidence_gap_5ep.png", out_acc_conf="outputs/figures/val/acc_conf_5ep.png"):
    runs = {"CE": ("ce_s42", "stress_ce_s42"),
            "CE + Brier (λ = 1)": ("brier_l1_s42", "stress_brier_l1_s42"),
            "CE + Brier (λ = 5)": ("brier_l5_s42", "stress_brier_l5_s42")}
    panels = {
        "Full data (10,176 questions), 5 epochs": {k: _full_series(full) for k, (full, _) in runs.items()},
        f"Stress test (1,000 questions), {STRESS_EPOCHS} epochs": {k: _stress_series(st) for k, (_, st) in runs.items()},
    }
    for plot, path in [(plot_confidence_gap, out), (plot_accuracy_confidence, out_acc_conf)]:
        fig = plot(panels, COLORS)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
        print("Saved", path)


if __name__ == "__main__":
    main(*sys.argv[1:])
