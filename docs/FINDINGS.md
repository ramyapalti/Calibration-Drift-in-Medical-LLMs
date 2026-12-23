# Finding: the baseline's miscalibration is mostly a letter bias, and fine-tuning removes it

Per-model numbers (accuracy, confidence, confidence − accuracy with CI, confidence on right/wrong answers, T) are reproduced by `python -m medcal.calibrate summary --latex outputs/eval/*_val/predictions.jsonl`.

Status: analysis of the full-scale runs and the 5-epoch stress test (Dec 2026); MedQA test and MedMCQA not yet evaluated. Numbers are on the **full MedQA validation set (1,272 questions)** unless stated otherwise. Raw predictions are in `outputs/eval/*/predictions.jsonl`; figures are in `outputs/figures/val/`.

## Setup

MedGemma 1.5 4B IT, 4-bit NF4, bf16 compute on an L4 (Modal). LoRA r=8 / alpha=16 on attention projections. 1 epoch over 10,176 MedQA training questions (636 optimizer steps × 16 questions), lr 1e-4, seed 42. Answers are scored with the softmax over the first next-token logits for A/B/C/D.

## Main results

| Model | Accuracy | ECE | Brier | Fitted temperature T |
|---|---|---|---|---|
| Baseline (frozen) | 42.6% | 0.170 | 0.740 | 2.83 (overconfident) |
| CE | 60.5% | 0.033 | 0.508 | 0.89 (≈ calibrated; at most slightly underconfident) |
| CE + 1·Brier | 60.1% | 0.039 | 0.511 | 0.88 |
| CE + 5·Brier | 60.5% | 0.043 | 0.515 | 0.85 |

Paired bootstrap (95% CI) and McNemar tests:
- **Baseline → CE:** accuracy +17.9 pts [+14.7, +20.9], ECE −0.136, Brier −0.232. All significant; McNemar p < 0.001.
- **CE → CE+1·Brier:** no difference on any metric (accuracy McNemar p = 0.64).
- **CE → CE+5·Brier:** no difference in accuracy or ECE. The Brier score is slightly *worse* (+0.007 [+0.002, +0.012]) at this checkpoint; differences of this size change sign between nearby checkpoints (see "Training longer").

## Finding 1: the frozen model avoids answer "C"

| | A | B | C | D |
|---|---|---|---|---|
| True answers | 330 | 316 | **352** | 274 |
| Baseline predictions | 385 | 390 | **42** | 455 |
| Baseline mean probability | 0.29 | 0.31 | **0.07** | 0.33 |
| CE predictions | 343 | 238 | 415 | 276 |

C is the most common correct answer, but the frozen model picks it for only 3% of questions. When the answer is C, the model is almost guaranteed to be wrong, and its confidence is spread over the other three letters. This is a known LLM behavior: *selection bias* / *option-ID bias* in multiple-choice answering (Zheng et al., 2023; Pezeshkpour & Hruschka, 2023).

**Most of the calibration gain from fine-tuning can be reproduced without training.** We fitted a temperature plus a per-letter offset (4 numbers, a "contextual calibration"-style correction; Zhao et al., 2021) on a random half of the baseline's validation predictions and evaluated on the other half:

| Baseline, held-out half | Accuracy | ECE |
|---|---|---|
| As is | 42.3% | 0.164 |
| Temperature only | 42.3% | 0.071 |
| Temperature + letter offset | 46.7% | 0.038 |
| (CE fine-tuned, full set) | 60.5% | 0.033 |

Interpretation: fine-tuning's **calibration** improvement is mostly explained by removing the letter bias. Its **accuracy** improvement (~+14 points beyond the debiased baseline) is genuine learning.

## Finding 2: at the end of the epoch there is no overconfidence left (but this depends on where training stopped)

- **Read this together with "Calibration over training" below.** The numbers in this section are for the final checkpoint (step 636). For most of the epoch, all three models were mildly *over*confident (gap +0.04 to +0.09 between 0.25 and 0.94 epochs); confidence fell by about 0.1 only in the last 16 optimizer steps. So "no overconfidence left" describes where training happened to stop, not a stable property of one epoch of fine-tuning.
- After fine-tuning, all three models are well calibrated (ECE 0.03–0.04) and at most slightly **under**confident (T < 1; reliability bars slightly above the diagonal). For CE this is borderline: mean confidence − accuracy is −0.023 [95% CI −0.048, +0.000], and temperature scaling improves NLL by only 0.004. Only CE + 5·Brier is clearly (but mildly) underconfident: −0.037 [−0.060, −0.013]. CE + 5·Brier's slightly lower confidence at this checkpoint (T = 0.85) is within the checkpoint-to-checkpoint fluctuation (see "Training longer").
- **Where the ECE drop comes from: accuracy, not lower confidence.** From the baseline to CE, mean confidence barely moves (0.596 → 0.582) while accuracy rises 18 points (0.426 → 0.605). Confidence on correct answers is unchanged (0.655 → 0.650); confidence on wrong answers falls (0.552 → 0.478). Fine-tuning does not make the model less sure overall. It makes it right more often and less sure when wrong, so accuracy catches up with confidence. At equal accuracy (60.5%), CE + 5·Brier is slightly less confident than CE on both right (0.633 vs. 0.650) and wrong (0.469 vs. 0.478) answers. (Stress models for comparison: confidence 0.88 / 0.87 at accuracy 0.57.)
- **How confident is the fine-tuned model when it is wrong? Mostly not very.**

  | Model | Wrong answers | Median conf. when wrong | Wrong at conf ≥ 0.8 | Wrong at conf ≥ 0.9 | Accuracy when conf ≥ 0.8 |
  |---|---|---|---|---|---|
  | Baseline | 730 | 0.52 | 8% | 3% | 71% (202 questions) |
  | CE | 503 | 0.45 | 3% | 1% | 93% (239) |
  | CE + 5·Brier | 502 | 0.43 | 3% | 1% | 93% (227) |
  | Stress CE | 553 | 0.94 | 67% | 58% | 62% (988) |

  After fine-tuning, high confidence is trustworthy: 93% of answers given with ≥ 0.8 confidence are correct, vs. 71% for the baseline and 62% for the overfitted stress model. The remaining errors are mostly low-to-moderate confidence (median 0.45, where 0.25 is chance).
- On the CE model's predictions, the gradient of the Brier term with respect to the logits points almost the same way as the CE gradient (mean cosine 0.98). Brier only reweights questions. Grouped by the probability on the correct answer, its gradient is 0.15× CE's when that probability is ≥ 0.9 (confidently right), 0.27× when < 0.1 (confidently wrong), and 0.72× at 0.3–0.6 (uncertain); the overall mean is 0.54× (`python -m medcal.calibrate gradients outputs/eval/ce_s42_val/predictions.jsonl`). AdamW normalizes the overall step size, so λ mostly changes per-question weighting, not the direction of learning.
- The models end up nearly identical. CE+1·Brier picks the same answer as CE on 95.4% of questions, and CE+5·Brier on 91.9%. A second CE seed is still needed to know how much of this difference is just run-to-run noise.
- No overfitting within one epoch: validation CE was still falling at the last step of every run.

## Analysis: training-free debiasing vs. fine-tuning

Command: `python -m medcal.calibrate debias outputs/eval/*/predictions.jsonl` (CPU only). Each method is fitted on a random half of the validation predictions and scored on the other half, repeated over 20 random splits (mean ± sd). ECE on 636 questions runs a bit higher than on all 1,272, so compare rows within this table.

| Method (labels needed?) | Baseline acc | Baseline ECE | CE acc | CE ECE |
|---|---|---|---|---|
| None | 42.9% | 0.168 ± 0.010 | 60.6% | 0.048 ± 0.008 |
| Temperature (yes) | 42.9% | 0.072 ± 0.017 | 60.6% | 0.041 ± 0.011 |
| Divide out the average letter preference (**no**) | 47.9% | 0.089 ± 0.008 | 60.9% | 0.051 ± 0.009 |
| Letter preference + temperature (yes) | 47.9% | **0.049 ± 0.011** | 60.9% | 0.043 ± 0.012 |
| Per-letter offsets + temperature (yes) | 48.7% | 0.054 ± 0.011 | 60.9% | 0.041 ± 0.009 |

- "Divide out the average letter preference" uses no labels at all: it estimates the model's built-in preference for each letter from its own average output (baseline: A 0.29, B 0.31, **C 0.07**, D 0.33) and divides it out. This alone gives the baseline +5 points of accuracy and roughly halves its ECE.
- With a temperature added, the **debiased frozen baseline is as well calibrated as the fine-tuned model** (ECE 0.049 vs. 0.048 on the same halves). Its accuracy stays far lower (48% vs. 61%).
- The same corrections do almost nothing for the fine-tuned models (all three Brier/CE variants behave alike), because fine-tuning has already removed the bias. The fitted offsets show the fine-tuned models now lean slightly *toward* C (they predict C 415 times vs. 352 gold) and a little away from B.
- The best fitted correction for the baseline is T = 1.59 with offsets A −0.20, B −0.30, **C +1.00**, D −0.50 (in logit units). After it, the baseline predicts C 394 times, close to the 352 gold.

**Conclusion:** fine-tuning's *calibration* gain can be matched by a four-number, training-free correction. Its *accuracy* gain (~+12 points over the best debiased baseline) cannot, and is what the GPU time buys.

## Open concern: is the frozen model even in "answer mode"?

Our scoring renormalizes the next-token probabilities over the four tokens A/B/C/D. If the frozen model's next token is usually something else, such as the start of a reasoning chain, then the A–D distribution we score is a small leftover slice of what the model wants to say, and the "avoid C" pattern could be partly an artifact of that.

Early evidence from the pilot notebook (frozen model, 20 validation questions, T4): the whole-vocabulary probability on A–D averaged only **about 0.26** (lowest 0.014; none above 0.9). The most likely first token was often `<unused94>` (MedGemma's thinking-start token), followed by "The"; letters came next. So the frozen model mostly wants to *start reasoning*, not to answer.

What this means for the results so far:
- Fine-tuning trains only on the four letter logits, so the softmax over A–D may become reliable without the model ever moving its whole-vocabulary probability toward the letters. Whether it does is unmeasured.
- The bias against C may come from how the letters compete *within* that small slice when the model is not answering. Testing that requires the measurement below.

Check (added Dec 2026): every evaluation now records each question's whole-vocabulary `letter_mass` and `top_tokens` in `predictions.jsonl`, plus a summary in `metrics.json`. The A–D scoring is unchanged. Planned: re-run the baseline and CE validation evals (about $0.25 total) and compare:
1. letter mass before and after fine-tuning;
2. whether C-avoidance and confident errors concentrate on low-letter-mass questions;
3. how often the top token is `<unused94>` / "The" for each model.

## Literature review: calibration losses

A natural question is what motivates Brier beyond cross-entropy, since both objectives reward assigning more probability to the correct answer. Our results support that concern: on the fine-tuned model's predictions, the Brier gradient with respect to the logits points in nearly the same direction as the CE gradient (mean cosine 0.98). Brier only reweights questions, down-weighting those the model is very sure about. Both are strictly proper scoring rules (Brier, 1950; Gneiting & Raftery, 2007), so both are minimized by the true probabilities, and neither directly targets the gap between confidence and accuracy.

Most trainable calibration methods share an assumption: that standard training makes networks **overconfident** (Guo et al., 2017), so the remedy is to pull confidence down. Label smoothing trains toward softened targets instead of one-hot labels (Müller et al., 2019). Focal loss down-weights examples the model already predicts confidently, and Mukhoti et al. (2020) show it acts like CE plus an entropy bonus; in their comparison Brier also calibrated better than CE, but at some cost in accuracy. These methods help when there is overconfidence to remove. Our 1-epoch fine-tuned models are instead slightly **under**confident (fitted T ≈ 0.85–0.89). Wang et al. (2021) make a related point: confidence-reducing regularizers produce outputs that post-hoc temperature scaling then finds *harder* to improve, so in-training regularization and post-hoc calibration should be designed together.

A second family targets calibration error itself and can correct miscalibration **in either direction**. MMCE (Kumar et al., 2018) is a kernel-based, differentiable measure of the confidence–accuracy gap that can be added to the loss. Soft-binned calibration objectives (Karandikar et al., 2021) and a differentiable approximation of ECE (Bohdal et al., 2021) make the binned ECE itself trainable. In principle these suit our situation better than Brier, focal loss or label smoothing. One practical constraint: they compare confidences and correctness *across* examples, so they need several questions in the same forward/backward pass. Our training loop processes one question at a time and accumulates gradients over 16, so adding them requires batching changes.

Our findings also fit LLM-specific work. Zhu et al. (2023) report that instruction tuning tends to degrade calibration. Our base model, an instruction-tuned checkpoint, is indeed overconfident (ECE 0.17), and a short, supervised, label-only fine-tune largely restores calibration. That is consistent with Kapoor et al. (2024), who find that fine-tuning on a modest set of labeled examples gives LLMs much better-calibrated uncertainty. Much of the base model's miscalibration in our setup is option-ID selection bias (Zheng et al., 2024; Pezeshkpour & Hruschka, 2024), which training-free prior corrections in the spirit of contextual calibration (Zhao et al., 2021) largely remove (see "Training-free debiasing" above). Temperature scaling (Guo et al., 2017) remains a strong, nearly free baseline that any trainable calibration loss should be compared against.

**Implications for our experiments:**
1. Any calibration loss should be judged *after* temperature scaling of every model, not only on raw ECE.
2. Confidence-reducing losses (focal loss, label smoothing) can only help where fine-tuning produces overconfidence: overtraining, small data, or distribution shift (MedMCQA). Testing them there is the fair comparison.
3. A two-directional loss (MMCE or soft-ECE) is the principled candidate when the fine-tuned model is not overconfident, but it requires batched training.

## Stress test: does Brier help once CE overfits?

**Setup.** CE and CE + 5·Brier, each trained for 5 epochs on the same 1,000 training questions (313 steps; same order, seed 42). The 1,000 are the first 1,000 questions of the MedQA training split in source order (`--max-examples 1000` takes the first N; it is not a random sample), versus all 10,176 for the main runs. Every other setting matches the main runs. Both stress models are evaluated on the same full MedQA validation set as the main runs (1,272 questions), so their numbers are directly comparable with Table 3. The goal was to *create* the overconfidence the original hypothesis targets. This deliberately departs from the usual advice to prefer more distinct questions over more epochs, so it serves as a probe of the loss, not as a candidate final model.

**It produced overconfidence.** On the 200-question validation checks, val CE rises from about 1.04 at epoch 0.6 to about 1.9 (CE) and 1.5 (Brier) at epoch 5, while training loss collapses. ECE climbs from about 0.1 to about 0.3. Full validation (1,272 questions):

| Model | Acc | ECE | Brier | NLL | Mean conf − acc | Answers with conf ≥ 0.95 (acc on them) | Wrong at conf ≥ 0.95 | Fitted T |
|---|---|---|---|---|---|---|---|---|
| CE, 1 epoch full data (reference) | 60.5% | 0.033 | 0.508 | 0.94 | −0.02 | 4% (96%) | 2 | 0.89 |
| Stress CE | 56.5% | 0.318 | 0.728 | 1.87 | +0.32 | 62% (67%) | 260 | 3.45 |
| Stress CE + 1·Brier | 55.5% | 0.311 | 0.737 | 1.76 | +0.31 | 57% (67%) | 238 | 3.18 |
| Stress CE + 5·Brier | 57.3% | 0.294 | 0.705 | 1.62 | +0.29 | 52% (71%) | 193 | 2.86 |

Fitted T is fitted on all 1,272 validation questions (`python -m medcal.calibrate summary`), the same method as the main results table. (An earlier version of this table gave 3.24 / 2.64 for the two stress models, from a temperature fitted on a random half.)

- Compared with the 1-epoch full-data CE model, stress CE is significantly worse: accuracy −3.9 points [−6.6, −1.3] (McNemar p = 0.003), ECE +0.28 and Brier +0.22. The model now says "≥ 95% sure" on 62% of questions but is right on only 67% of those.
- Letter mass is about 0.95 for both stress models, and predicted letters are balanced (CE 276/332/353/311). The overconfidence is therefore genuine confidence on the answer letter, not a letter-bias artifact.

**Brier vs. CE under overfitting (paired, n = 1,272, B − A):**
- ECE −0.024 [−0.041, −0.004]. This is one final checkpoint of one run per loss; on the full data, differences of this size change sign between checkpoints 20 steps apart (see "Training longer").
- Brier score −0.023 [−0.047, +0.002] (borderline) and accuracy +0.8 points [−1.1, +2.6] (no difference); McNemar p = 0.44.
- Mean confidence −0.017 [−0.025, −0.009] and confidence − accuracy −0.025 [−0.045, −0.006]; Brier is less confident than CE on 75% of questions. (`python -m medcal.calibrate compare` gives the accuracy/ECE/Brier lines; the confidence lines are the same paired bootstrap over questions.)
- The Brier model also makes fewer confident mistakes: 193 vs. 260 wrong answers at confidence ≥ 0.95. It needs a smaller correction temperature (2.64 vs. 3.24).
- **λ = 1 has no measurable effect.** Stress CE + 1·Brier vs. stress CE (paired, B − A): accuracy −1.0 points [−2.8, +0.8], ECE −0.007 [−0.024, +0.011], Brier score +0.009 [−0.014, +0.031]; McNemar p = 0.30. Its confidence trajectory matches CE's at every checkpoint (see "Calibration over training").
- Along the training run (200-question checks), Brier λ=5 had lower val CE at every check from epoch 2.6 onward (e.g. 1.18 vs. 1.30, 1.21 vs. 1.36, 1.35 vs. 1.61), except epoch 4.5, where both spiked.

**Interpretation.** At the final stress-test checkpoint, CE + 5·Brier is slightly less overconfident than CE (ECE −0.024, against a +0.28 increase caused by overfitting). This is not evidence of a reliable benefit: on the full data, the CE vs. CE + 5·Brier ordering flips between snapshots only 20 steps apart (see "Training longer"), and λ = 1 shows no difference. Post-hoc temperature scaling is far stronger: fitted on half the validation set and scored on the other half, it brings stress CE from ECE 0.337 to 0.060 and stress Brier from 0.321 to 0.077 (NLL 1.98 → 1.13 and 1.74 → 1.14). After temperature scaling the two are indistinguishable. Neither stress model reaches the 1-epoch full-data model (60.5%, ECE 0.033 without any scaling), consistent with more distinct data beating more epochs, for both accuracy and calibration.

Reliability diagram (1-epoch CE vs. both stress models): `outputs/figures/val/reliability_stress.png`. Most stress-model answers fall in the 0.93–1.0 confidence bin, where accuracy is only about 0.65–0.69.

**Caveats.** One seed per arm, two λ values (1 and 5), one subset of training questions. Checkpoints at about 1, 2, 2.9 and 3.8 epochs and the final adapters are evaluated on the full validation set (see "Calibration over training"); the val-CE comparison above uses the 200-question in-training checks (ECE noise about ±0.05).

## Calibration over training (snapshot evaluations)

Figure: `outputs/figures/val/confidence_gap.png` (`python -m medcal.gap_figure`). Each point is a saved snapshot evaluated on the **full** validation set (1,272 questions). Y = mean confidence − accuracy (> 0 overconfident), with 95% bootstrap bands. The learning rate is constant (no schedule).

**Full-data runs** (1 epoch = 636 steps):

| Epoch (step) | CE: acc / conf / gap | CE+1·Brier: acc / conf / gap | CE+5·Brier: acc / conf / gap |
|---|---|---|---|
| 0 (frozen) | 42.6 / 0.596 / **+0.170** | same | same |
| 0.06 (40) | 55.3 / 0.568 / +0.015 | 55.3 / 0.574 / +0.020 | 55.0 / 0.582 / +0.032 |
| 0.25 (160) | 56.9 / 0.616 / +0.047 | 57.0 / 0.613 / +0.043 | 57.2 / 0.623 / +0.051 |
| 0.50 (320) | 59.0 / 0.663 / +0.072 | 59.2 / 0.651 / +0.059 | 58.7 / 0.643 / +0.056 |
| 0.75 (480) | 61.0 / 0.687 / +0.077 | 60.1 / 0.687 / +0.087 | 59.8 / 0.690 / +0.091 |
| 0.94 (600) | 60.7 / 0.674 / +0.067 | 60.8 / 0.668 / +0.059 | 60.6 / 0.650 / +0.044 |
| 0.975 (620)* | 62.8 / 0.684 / +0.056 | not evaluated | 61.2 / 0.700 / +0.088 |
| 1.0 (636, final) | 60.5 / 0.582 / −0.023 | 60.1 / 0.578 / −0.023 | 60.5 / 0.568 / −0.037 |

\* Step 620 was evaluated to locate the late drop; it is left out of the figure.

**Stress runs** (1,000 questions, 5 epochs = 313 steps):

| Epoch (step) | CE: acc / conf / gap | CE+1·Brier: acc / conf / gap | CE+5·Brier: acc / conf / gap |
|---|---|---|---|
| 0 (frozen) | 42.6 / 0.596 / +0.170 | same | same |
| 0.96 (60) | 55.9 / 0.548 / −0.011 | 56.0 / 0.539 / −0.021 | 55.7 / 0.527 / −0.030 |
| 1.92 (120) | 56.8 / 0.637 / +0.070 | 56.7 / 0.629 / +0.062 | 56.8 / 0.616 / +0.048 |
| 2.88 (180) | 57.3 / 0.748 / +0.175 | 57.8 / 0.752 / +0.174 | 57.8 / 0.733 / +0.155 |
| 3.83 (240) | 56.4 / 0.865 / **+0.301** | 55.9 / 0.869 / +0.310 | 57.4 / 0.810 / **+0.236** |
| 5.0 (313, final) | 56.5 / 0.883 / +0.318 | 55.5 / 0.866 / +0.311 | 57.3 / 0.866 / +0.293 |

Accuracy and mean confidence as separate lines: `outputs/figures/val/acc_conf.png` (written by the same command).

**What it shows:**
1. **The letter bias is removed almost immediately.** After only 40 optimizer steps (640 questions, 6% of an epoch), CE predicts C 423 times (vs. 42 frozen; 352 gold), accuracy jumps from 42.6% to 55.3%, and the overconfidence gap falls from +0.17 to +0.02. Most of fine-tuning's calibration gain happens in this first step; the rest of the epoch adds accuracy (55 → 61%). This answers open question 1.
2. **During the full-data epoch, the models are mildly overconfident until the very end.** Accuracy rises steadily, but confidence rises faster, to about 0.69 at 0.75 epochs (gap +0.08 to +0.09 for all three losses). Confidence is still high at 0.94 and 0.975 epochs and then falls by about 0.10–0.13 **in the last 16 optimizer steps** (steps 620 → 636), while accuracy barely moves. Checks on this drop:
   - **It is not an evaluation artifact.** The final models were first evaluated with an older version of `medcal/evaluate.py`; re-evaluating the same step-636 weights with the current code gives identical probabilities for every question (`outputs/eval/*_step636_val`).
   - **It is probably not caused by the resume at step 600.** Both runs were resumed there, but the resume restores optimizer and RNG state, and the size of each update (change in adapter weights per step) continues smoothly across step 600.
   - **It is not explained by the data.** The gold-letter mix of the last 576 training questions (A 27%, B 22%, C 27%, D 24%) is close to the epoch average.
   - **The models are still moving a lot at the end.** About 12–14% of answers change every 16–20 steps, and the predicted-letter mix keeps shifting (CE favors B at 0.5 epochs, A at 0.75, C at the end). With a constant learning rate nothing makes training settle, and all three runs see the questions in the same order, so they rise and fall together.

   The practical consequence: **end-of-training calibration depends on the stopping point more than on the loss.** Between steps 600 and 636, CE's gap ranges from +0.067 to −0.023, several times the CE vs. Brier differences in the main results table. Single-checkpoint comparisons of the losses should be read with that in mind. Brier (λ = 1 or 5) and CE overlap throughout the full-data run.
3. **In the stress test, overconfidence comes purely from repetition.** After the first pass over the 1,000 questions (epoch ~1), all three models are calibrated (gap about −0.01 to −0.03), consistent with the full-data run. From then on, **accuracy stays flat (56–58%) while confidence climbs every epoch** (0.55 → 0.88). The model grows surer of memorized answers without getting more right on new questions.
4. **In the stress runs, λ = 5's gap is below CE's at the checkpoints after the first pass**: by 0.02 at epochs 2–3, 0.065 at epoch 3.8 (0.236 vs. 0.301) and 0.025 at epoch 5; λ = 1 stays within 0.01 of CE. These are five checkpoints of one run per loss. The dense full-data snapshots show that CE vs. Brier differences of this size change sign within 20 steps (see "Training longer"), so this ordering is not read as a systematic effect of the loss.

## Training longer: 3 epochs on the full data, and why Brier's effect flips

**Setup.** The three full-data runs were continued to 2 and then 3 epochs with `--resume` into new folders (`/runs/<run>_2ep`, `/runs/<run>_3ep`; commands in `docs/MODAL.md`). The learning rate is constant and the data order is fixed (seed 42), so this is exactly the same as training 3 epochs from scratch. Steps 637–1272 are in `<run>_2ep/snapshots`, 1273–1908 in `<run>_3ep/snapshots`. All numbers below are on the full validation set (1,272 questions).

**At 3 epochs every fine-tuned model is clearly overconfident** (`python -m medcal.calibrate summary` on `outputs/eval/*_3ep_val`):

| Model (3 epochs) | Acc | Conf | ECE | Brier | Conf − acc [95% CI] | T | Conf on correct / incorrect |
|---|---|---|---|---|---|---|---|
| CE | 0.602 | 0.799 | 0.198 | 0.594 | +0.197 [+0.170, +0.222] | 2.05 | 0.851 / 0.722 |
| CE + 1·Brier | 0.611 | 0.789 | 0.180 | 0.574 | +0.178 [+0.152, +0.202] | 1.87 | 0.841 / 0.707 |
| CE + 5·Brier | 0.601 | 0.808 | 0.208 | 0.594 | +0.208 [+0.181, +0.232] | 2.00 | 0.864 / 0.724 |

- Accuracy stays at about 0.60 from epoch 1 to 3 while confidence rises from about 0.58 to 0.80; ECE ends up worse than the frozen model's (0.170).
- Confidence on wrong answers rises more than on right ones (separation 0.17 at 1 epoch → 0.13–0.14 at 3), and on wrong answers about 80% of the wrong-option probability sits on a single option (about 60% at 1 epoch).
- Temperature scaling (fit on half, score on the other half, 20 splits) fixes it: ECE 0.196 → 0.040 (CE), 0.177 → 0.046 (λ = 1), 0.204 → 0.044 (λ = 5). After scaling, Brier score is 0.529 / 0.520 / 0.524, still worse than the 1-epoch models' 0.505–0.511: the ranking of right vs. wrong answers got worse, which a temperature cannot fix.

**On validation, the CE vs. CE + 5·Brier ordering changes from checkpoint to checkpoint** (acc % / conf / ECE / Brier; Δ = λ5 − CE):

| Epoch (step) | CE | CE + 5·Brier | Δ conf | Δ ECE |
|---|---|---|---|---|
| 1.00 (636) | 60.5 / 0.582 / 0.033 / 0.508 | 60.5 / 0.568 / 0.043 / 0.515 | −0.014 | +0.009 |
| 1.10 (700) | 60.8 / 0.766 / 0.160 / 0.543 | 60.9 / 0.765 / 0.156 / 0.552 | −0.001 | −0.005 |
| 1.13 (720) | 61.6 / 0.718 / 0.108 / 0.524 | 60.4 / 0.708 / 0.104 / 0.527 | −0.010 | −0.004 |
| 1.16 (740) | 61.4 / 0.741 / 0.133 / 0.537 | 60.9 / 0.735 / 0.126 / 0.542 | −0.007 | −0.007 |
| 1.26 (800) | 62.1 / 0.747 / 0.130 / 0.535 | 61.0 / 0.759 / 0.154 / 0.553 | +0.012 | +0.024 |
| 1.51 (960) | 61.8 / 0.730 / 0.117 / 0.526 | 59.7 / 0.740 / 0.143 / 0.546 | +0.010 | +0.026 |
| 2.00 (1272) | 60.2 / 0.689 / 0.090 / 0.515 | 60.8 / 0.725 / 0.116 / 0.528 | +0.035 | +0.027 |
| 2.26 (1440) | 60.5 / 0.828 / 0.222 / 0.597 | 60.4 / 0.824 / 0.220 / 0.591 | −0.004 | −0.003 |
| 2.48 (1580) | 60.1 / 0.795 / 0.194 / 0.580 | 60.8 / 0.752 / 0.143 / 0.551 | −0.043 | −0.051 |
| 2.52 (1600) | 59.5 / 0.838 / 0.242 / 0.618 | 60.6 / 0.825 / 0.219 / 0.596 | −0.012 | −0.023 |
| 2.55 (1620) | 60.1 / 0.853 / 0.254 / 0.618 | 61.2 / 0.864 / 0.253 / 0.625 | +0.010 | −0.001 |
| 2.74 (1740) | 60.7 / 0.794 / 0.190 / 0.573 | 60.2 / 0.785 / 0.183 / 0.562 | −0.009 | −0.007 |
| 2.77 (1760) | 60.0 / 0.809 / 0.211 / 0.590 | 61.2 / 0.791 / 0.182 / 0.568 | −0.018 | −0.029 |
| 2.80 (1780) | 60.4 / 0.809 / 0.206 / 0.587 | 61.6 / 0.816 / 0.200 / 0.580 | +0.006 | −0.005 |
| 2.89 (1840) | 60.6 / 0.807 / 0.202 / 0.583 | 61.2 / 0.790 / 0.178 / 0.564 | −0.017 | −0.024 |
| 3.00 (1908) | 60.2 / 0.799 / 0.198 / 0.594 | 60.1 / 0.808 / 0.208 / 0.594 | +0.009 | +0.009 |

- **What decides better vs. worse at a checkpoint:** the difference in ECE tracks the difference in |confidence − accuracy| almost exactly (correlation 0.99 over these 16 checkpoints). λ = 5's effect is a near-uniform shift of confidence, of similar size on right and wrong answers and at every confidence level. When CE is overconfident and λ = 5 sits lower, λ = 5 is better calibrated; when it sits higher, worse.
- **What decides the direction of the shift: timing, not the loss.** Pre-registered test: evaluate snapshots 20 steps either side of 720, 1600 and 1760. CE's own mean confidence moves by up to 0.047 in 20 steps (0.014–0.047 in 5 of 6 cases), larger than the λ5 − CE gap, and the gap changes sign between neighbours: −0.012 [−0.020, −0.005] at step 1600 vs. +0.010 [+0.003, +0.018] at step 1620 (and −0.018 at 1760 vs. +0.006 at 1780). Averaged over the 15 checkpoints from 1 epoch on, λ5 − CE mean confidence is −0.004. The two runs ride the same large confidence swings slightly out of step, so which one is lower at a given checkpoint is not a property of the Brier term.
- **Ruled out first:** (1) λ = 5 "damping" CE's swings (failed at steps 720/800); (2) the size of the recent training-fit gap predicting the direction (correlation −0.37 to −0.56 depending on window, confounded with epoch); (3) Brier acting differently on unsure vs. sure questions (within a checkpoint the shift has the same sign in every confidence bin; share of very-sure questions correlates −0.24 with the direction).

**Takeaway.** The Brier term has no consistent effect on validation calibration: differences at any single checkpoint are of either sign and come from where each run is in its confidence fluctuation. Temperature scaling corrects the overconfidence that longer training creates, in the right direction by construction (T ≈ 2 at 3 epochs, ≈ 0.87 at 1 epoch).

Figures (CPU only, from saved logs and predictions):
- `outputs/figures/val/confidence_gap_3ep.png`, `acc_conf_3ep.png`: `python -m medcal.gap_figure_3ep`
- `outputs/figures/val/brier_train_val_3ep.png` (training-batch vs. validation Brier): `python -m medcal.brier_train_val_figure`
- `outputs/figures/val/conf_correct_incorrect.png` (confidence on right vs. wrong answers): `python -m medcal.conf_correct_figure`
- `outputs/figures/val/wrong_option_spread_3ep.png`: `python -m medcal.wrong_option_table --epochs 3`
- `outputs/figures/val/reliability_3ep.png`: `load_runs` + `plot_reliability` from `medcal.plots` on the `*_3ep_val` predictions

## Other calibration strategies: post-hoc methods compared

Beyond Brier, we looked at other calibration techniques. Training-time alternatives to Brier are covered in the literature review above. Here we compare six standard **post-hoc** methods on the predictions we already have. They cost no GPU time and are run with `python -m medcal.calibrate posthoc`.

**Methods**, all fitted by minimizing NLL (scaling) or by frequency counts (binning, isotonic):
- **Temperature:** one parameter; rescales confidence and never changes the answer.
- **Letter offsets + temperature:** 1 + 4 parameters.
- **Vector scaling:** 4 + 4 parameters; one scale and one offset per letter.
- **Matrix scaling:** 16 + 4 parameters; a full linear map of the four logits, with a small ridge toward the identity.
- **Histogram binning:** one-vs-rest, 15 equal-width bins per letter.
- **Isotonic regression:** one-vs-rest, one monotone map per letter.

Guo et al. 2017 is the reference for the scaling methods; Zadrozny & Elkan 2001/2002 for binning and isotonic. Every method except temperature can change the predicted letter, and so the accuracy.

**Protocol.** Each method is fitted on a random half of a model's validation predictions and scored on the other half, repeated over 20 splits (mean shown; sd about 0.01 for accuracy and ECE). Note that ECE on 636 questions is biased upward relative to the full set: the 1-epoch CE model scores 0.048 here vs. 0.033 on all 1,272. Compare rows within this table, not with the main results table.

| Model | Raw | Temperature | Offsets + T | Vector | Matrix | Hist. binning | Isotonic |
|---|---|---|---|---|---|---|---|
| **Baseline:** acc / ECE | 42.9 / 0.168 | 42.9 / 0.072 | 48.7 / 0.054 | 48.9 / 0.051 | 48.6 / 0.041 | 47.7 / 0.048 | 48.8 / 0.049 |
| NLL | 1.50 | 1.30 | 1.21 | 1.21 | 1.22 | 1.27 | 1.29 |
| **CE, 1 epoch:** acc / ECE | 60.6 / 0.048 | 60.6 / 0.041 | 60.9 / 0.041 | 61.2 / 0.046 | 61.2 / 0.046 | 59.9 / 0.047 | 60.4 / 0.048 |
| NLL | 0.937 | 0.934 | 0.925 | 0.927 | 0.929 | 0.954 | 0.984 |
| **Brier λ=5, 1 epoch:** acc / ECE | 60.7 / 0.057 | 60.7 / 0.045 | 61.2 / 0.045 | 61.0 / 0.043 | 61.0 / 0.045 | 60.1 / 0.038 | 60.2 / 0.049 |
| **Stress CE:** acc / ECE | 56.7 / 0.315 | 56.7 / 0.058 | 57.7 / 0.060 | 57.9 / 0.057 | 57.3 / 0.057 | 56.3 / 0.053 | 57.7 / 0.060 |
| NLL | 1.86 | 1.09 | 1.09 | 1.09 | 1.09 | 1.31 | 1.15 |
| **Stress Brier λ=5:** acc / ECE | 57.2 / 0.297 | 57.2 / 0.058 | 57.0 / 0.057 | 56.9 / 0.057 | 56.8 / 0.054 | 56.2 / 0.053 | 56.5 / 0.062 |
| NLL | 1.61 | 1.09 | 1.08 | 1.09 | 1.09 | 1.26 | 1.15 |

(Brier λ=1 behaves like λ=5: raw 60.1 / 0.055, temperature 0.046, all methods 0.043–0.049.)

**What this shows:**
1. **Temperature scaling is enough for calibration.** On every fine-tuned model, the 1-parameter temperature does as well as the 20-parameter matrix scaling, within about 0.005 ECE (inside the noise). On the stress models it removes about 80% of the ECE (0.31 → 0.06). The non-parametric methods (binning, isotonic) never beat it meaningfully, and they have clearly worse NLL. Their step-shaped outputs are poorly suited to 636 fitting questions.
2. **Extra parameters only help when there is a letter bias.** On the baseline, every method that can shift individual letters (offsets, vector, matrix, binning, isotonic) gains about 5–6 accuracy points and ECE about 0.04–0.05, where temperature alone reaches only 0.072. This confirms Finding 1: the baseline's problem is which letter it picks, not just how confident it is. On the fine-tuned models the same methods gain at most about 0.6 points (noise level), so no letter bias remains.
3. **The 1-epoch fine-tuned models are already calibrated.** No method improves their ECE by more than about 0.01, and NLL improves by at most 0.01.
4. **After post-hoc calibration, stress CE and stress Brier are indistinguishable.** Stress CE and stress Brier end up at the same ECE (0.058 vs. 0.058) and NLL (1.09 vs. 1.09). The raw-ECE difference (−0.024) is removed by a single fitted temperature, without retraining.
5. **Post-hoc calibration cannot undo overfitting.** The best-calibrated stress model (NLL 1.08–1.09, about 57% accuracy) is still clearly worse than the raw 1-epoch CE model (NLL 0.94, about 61%). Scaling fixes confidence, not the knowledge lost to memorization.

**Caveat.** Methods are fitted and scored on halves of the same validation set. The final check is fitting on all validation predictions and applying them unchanged to MedQA test and MedMCQA (`posthoc --fit ... --apply ...`). That check matters most for MedMCQA, where a map fitted on MedQA may not transfer.

## Relation to the milestone report

The milestone (20 steps on 128 questions, T4 fp32, evaluated on the **first 100** validation questions) reported a baseline of 54% / ECE 0.100, and that fine-tuning *increased* ECE. Both observations are artifacts of the 100-question subset:

| First N validation questions | Baseline acc / ECE | CE acc / ECE | Gold answers that are C |
|---|---|---|---|
| 100 | 52.0% / 0.123 | 64.0% / 0.114 | 23% |
| 200 | 48.0% / 0.145 | 61.0% / 0.101 | 24% |
| 1,272 (all) | 42.6% / 0.170 | 60.5% / 0.033 | 28% |

- The first 100 questions have fewer C answers, so the "avoid C" bias costs the baseline less there, and the baseline looks better than it is. Our new baseline on those 100 questions (52% / 0.123, bf16) is close to the milestone's (54% / 0.100, fp32); the small gap is consistent with precision and run-to-run differences.
- With 100 questions and 15 bins, ECE is very noisy. The same CE model scores ECE 0.114 on the first 100 questions but 0.033 on all 1,272. The milestone's "fine-tuning worsens ECE" does not hold on the full set.

## Caveats

- One seed per configuration. Differences between CE and Brier smaller than about 1 point of accuracy or 0.01 ECE are within the expected noise.
- About 70–80 questions per fine-tuned model have exactly tied top-two probabilities, due to bf16 logits. On a tie, argmax picks the earlier letter. This affects every model the same way.
- Probabilities are conditional on the four letters (forced-choice scoring), not on free-text answers.

## Open questions and planned checks

0. **Letter mass** (see "Open concern" above): re-run the baseline and CE evals with the new logging.
1. **When is the bias removed?** Evaluate CE snapshots at steps 20/40/80/160/320. If C-avoidance and high ECE vanish within the first few dozen steps, the "fine-tuning = debiasing + learning" story is confirmed. → **Done** ("Calibration over training"): within the first 40 steps (C predictions 42 → 423; gap +0.17 → +0.02).
2. **Letter or position?** Re-evaluate the baseline with the options rotated. If the model avoids whatever option is labeled "C", it's a token/label bias; if it avoids a particular answer's content, it's not.
3. **Noise floor:** a second CE seed.
4. **Does Brier help when CE does overfit?** Train CE and CE+5·Brier for several epochs on a small subset (e.g. 1,000 questions × 5 epochs), where CE is expected to become overconfident. This deliberately departs from the usual advice to favor distinct questions over repeated epochs, so it must be framed as a stress test that creates the overconfidence Brier targets, not as a way to train a better model. (The full-data runs were later extended to 3 epochs; see "Training longer".) → **Done** ("Stress test" and "Training longer"): no reliable effect of the Brier term. At the final stress checkpoint λ = 5 has ECE −0.024 vs. CE, but differences of this size change sign between nearby full-data checkpoints, and temperature scaling removes them; λ = 1 shows no difference.
5. **Transfer:** final evaluation on MedQA test and MedMCQA validation. → **Prepared**, not yet run: the 12 commands (6 models × 2 datasets) are in `docs/MODAL.md`. Both datasets were checked locally:
   - MedQA test: 1,273 questions; gold A353 B309 C346 D265.
   - MedMCQA validation: 4,183 questions; gold A1348 B1085 C925 D825. A is over-represented (32%), which matters when reading letter-bias results. 21 questions have duplicate option texts, kept as-is.

## References

- Zheng, Zhou, Meng, Zhou, Huang. *Large Language Models Are Not Robust Multiple Choice Selectors.* ICLR 2024.
- Pezeshkpour & Hruschka. *Large Language Models Sensitivity to the Order of Options in Multiple-Choice Questions.* Findings of NAACL 2024.
- Zhao, Wallace, Feng, Klein, Singh. *Calibrate Before Use: Improving Few-Shot Performance of Language Models.* ICML 2021.
- Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017.
- Mukhoti et al. *Calibrating Deep Neural Networks using Focal Loss.* NeurIPS 2020.
- Brier. *Verification of Forecasts Expressed in Terms of Probability.* Monthly Weather Review, 1950.
- Gneiting & Raftery. *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA, 2007.
- Müller, Kornblith, Hinton. *When Does Label Smoothing Help?* NeurIPS 2019.
- Kumar, Sarawagi, Jain. *Trainable Calibration Measures for Neural Networks from Kernel Mean Embeddings* (MMCE). ICML 2018.
- Karandikar et al. *Soft Calibration Objectives for Neural Networks.* NeurIPS 2021.
- Bohdal, Yang, Hospedales. *Meta-Calibration: Learning of Model Calibration Using Differentiable Expected Calibration Error.* arXiv:2106.09613, 2021.
- Wang, Feng, Zhang. *Rethinking Calibration of Deep Neural Networks: Do Not Be Afraid of Overconfidence.* NeurIPS 2021.
- Zhu, Xu, Wang, Zhang, Mao. *On the Calibration of Large Language Models and Alignment.* Findings of EMNLP 2023.
- Kapoor et al. *Large Language Models Must Be Taught to Know What They Don't Know.* NeurIPS 2024.
- Zadrozny & Elkan. *Obtaining calibrated probability estimates from decision trees and naive Bayesian classifiers.* ICML 2001.
- Zadrozny & Elkan. *Transforming classifier scores into accurate multiclass probability estimates.* KDD 2002.



So the literature-backed takeaway is: "most calibration losses assume overconfidence; when fine-tuning doesn't produce it, you need a two-directional loss like MMCE, or just temperature scaling." That's a meaningful conclusion for the report.