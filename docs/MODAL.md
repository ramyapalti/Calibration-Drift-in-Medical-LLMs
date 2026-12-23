# Running on Modal (cloud L4 GPU)

`modal_app.py` runs training (`medcal.train`) and evaluation (`medcal.evaluate`) as jobs on a Modal L4 GPU, and downloads results to your laptop. Run every command **from the repo root** on your own machine.

Everything inside `--args "..."` is passed straight to the medcal script (`python -m medcal.train --help`, `python -m medcal.evaluate --help`).

## Experiment plan

| Run name | What | Command section |
|---|---|---|
| `eval/baseline_val` | Frozen MedGemma, no training | [Evaluation](#evaluation) |
| `ce_s42` | Standard fine-tuning: four-option cross-entropy (λ = 0) | [Training](#training) |
| `brier_l1_s42` | CE + 1 × Brier | [Training](#training) |
| `brier_l5_s42` | CE + 5 × Brier | [Training](#training) |

All runs: 1 epoch over the 10,176 usable MedQA training questions (2 malformed records are skipped automatically), 16 questions per optimizer step (636 steps), learning rate 1e-4, LoRA rank 8, seed 42. On an L4 everything runs in bf16, so the baseline must also be evaluated here (not compared with the old Colab fp32 numbers).

**Measured cost:** ~12.1 s per step → one epoch ≈ 2.1 h of training, ≈ 2.3 h with validation checks and startup ≈ **$2.10 per run**. A full-validation evaluation is ≈ $0.10–0.15. The three runs together ≈ $6.50 of the $30 monthly credit.

## Where results are saved

Outputs go to a Modal **Volume** (persistent cloud storage) named `medcal-runs`, mounted in the job at `/runs`. `--out-dir /runs/ce_s42` → Volume folder `ce_s42/`. Paths outside `/runs/` would be lost when the job ends, so `modal_app.py` refuses them before launching. A second Volume, `medcal-hf-cache`, caches the MedGemma and dataset downloads.

A training run folder contains:

| Item | What it is | Kept |
|---|---|---|
| `checkpoint/` | Adapter **+ optimizer state, step count, random-number state** | Latest only (replaced at every save) |
| `snapshots/step_XXXXXX/` | Adapter weights at that step + `snapshot_info.json` (step, epoch) | **All, permanently** |
| `adapter/` | Final adapter of the run | Replaced only if the run is extended |
| `train_log.json`, `val_log.json` | Loss per step; validation-subset metrics every 80 steps | Full history |
| `run_info.json`, `processor/` | Settings, precision, runtime; tokenizer files | |

Saves happen every 20 steps (~4 min) **and at the exact end of every epoch** (epoch 1 = `step_000636`, epoch 2 = `step_001272`; the log says `Checkpoint saved at step 636 (end of epoch 1)`). Storage is free up to 1 TiB/month; a run uses ~0.6 GB per epoch.

**Volumes belong to the Modal workspace that ran the job.** Teammates in the same workspace see everything; with separate accounts, download results and share them (e.g. Google Drive).

### Checkpoints vs. snapshots: which do you need?

A LoRA model is the frozen MedGemma plus a small trained **adapter** (~4.5M numbers, ~18 MB). That adapter is all that training changes.

- **Evaluating** a model only needs the adapter: `medcal.evaluate` loads MedGemma, attaches the adapter, and runs the questions. Nothing about *how* the model got there is used. Every snapshot contains exactly the adapter files (`adapter_model.safetensors`, `adapter_config.json`), the same as the final `adapter/` folder. So **snapshots are enough to evaluate the model at any saved point**, and they are never overwritten.
- **Continuing training** needs more than the weights. AdamW keeps two running averages per trained number (momentum of the gradients and of their squares) that decide the size and direction of the next update; restarting without them changes how training proceeds. Resuming exactly also needs the step count (to know which questions come next in the shuffled order) and the random-number state (for dropout). That is what `checkpoint/` adds (~55 MB). It is only needed to continue a run from its latest point, which is why only the latest is kept.

The one thing you can't do: restart training from an *earlier* point (e.g. go back to epoch 1 and continue with a different learning rate), since older optimizer states aren't kept.

## One-time setup

**Per person:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # then open a new terminal
uv tool install modal                                # needs Python >= 3.10; macOS's Python 3.9 + pip gets an outdated modal
python3 -m pip uninstall -y modal                    # only if an old pip-installed modal exists
modal setup                                          # browser login
modal secret create huggingface HF_TOKEN=<your-hf-token>
```

- Type the token in your own terminal only; never commit it or paste it into chats. To replace it: add `--force`; to remove it: `modal secret delete huggingface` (and revoke it on Hugging Face if it leaked).
- The Hugging Face account must have accepted the [MedGemma terms](https://huggingface.co/google/medgemma-1.5-4b-it).

**Workspace owner, once:** Modal requires a card on file to use GPUs, even on the free plan; the $30 monthly credit is applied first. To make sure the card is never charged, go to **modal.com/settings/usage** (Usage & Billing) and **set the spend limit to $0** (or the lowest allowed); when it is reached, Modal stops jobs instead of charging. The default is *not* $0. Optionally also set the workspace budget to $30.

## Training

`--detach` keeps a run going after you close the terminal or laptop. All three can run at the same time (each gets its own GPU; same total cost, done sooner).

```bash
# Standard fine-tuning (CE)
modal run --detach modal_app.py --task train --args "--mode ce --max-examples 0 --epochs 1 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/ce_s42"

# CE + 1 x Brier
modal run --detach modal_app.py --task train --args "--mode ce_brier --lambda-brier 1 --max-examples 0 --epochs 1 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/brier_l1_s42"

# CE + 5 x Brier
modal run --detach modal_app.py --task train --args "--mode ce_brier --lambda-brier 5 --max-examples 0 --epochs 1 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/brier_l5_s42"
```

**Another seed:** same command with `--seed 43` and a new `--out-dir` (e.g. `/runs/ce_s43`).

**Training longer:** a finished run can be continued with a larger `--epochs` and `--resume`. The learning rate is constant and each epoch's data order is fixed, so 1 epoch then extending to 2 gives exactly the same model as training 2 epochs from the start. Runs can be extended, not shortened.

Do **not** extend a run in its own `--out-dir`: that replaces its `adapter/` with the longer-trained model, and every command that evaluates the shorter run would silently evaluate the new one. Copy the checkpoint into a new folder first and continue there (`--out-dir` is not one of the settings the resume check compares). The `medcal-runs` Volume is a V1 Volume, where `modal volume cp -r` is not supported, so copy file by file:

```bash
# 1 epoch -> 2 epochs (folders *_2ep); for 2 -> 3, copy from *_2ep to *_3ep and use --epochs 3
for r in ce_s42 brier_l1_s42 brier_l5_s42; do
  for f in state.pt train_log.json val_log.json adapter/adapter_model.safetensors adapter/adapter_config.json adapter/README.md; do
    modal volume cp medcal-runs /$r/checkpoint/$f /${r}_2ep/checkpoint/$f
  done
done
modal volume ls medcal-runs /ce_s42_2ep/checkpoint   # check: state.pt, adapter/, train_log.json, val_log.json

modal run --detach modal_app.py --task train --args "--mode ce --max-examples 0 --epochs 2 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/ce_s42_2ep"
modal run --detach modal_app.py --task train --args "--mode ce_brier --lambda-brier 1 --max-examples 0 --epochs 2 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/brier_l1_s42_2ep"
modal run --detach modal_app.py --task train --args "--mode ce_brier --lambda-brier 5 --max-examples 0 --epochs 2 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/brier_l5_s42_2ep"

# 2 epochs -> 3 epochs (after copying *_2ep/checkpoint to *_3ep/checkpoint as above)
modal run --detach modal_app.py --task train --args "--mode ce --max-examples 0 --epochs 3 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/ce_s42_3ep"
modal run --detach modal_app.py --task train --args "--mode ce_brier --lambda-brier 1 --max-examples 0 --epochs 3 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/brier_l1_s42_3ep"
modal run --detach modal_app.py --task train --args "--mode ce_brier --lambda-brier 5 --max-examples 0 --epochs 3 --grad-accum 16 --lr 1e-4 --seed 42 --save-every 20 --keep-snapshots --eval-every 80 --eval-examples 200 --resume --out-dir /runs/brier_l5_s42_3ep"
```

The log should start with `Resumed from /runs/<run>_2ep/checkpoint at step 636/1272` (or `1272/1908` for 3 epochs). If it says step 0, the copy is not where the job looks: stop it and check the copy.

**If a run stops** (crash, Ctrl+C, or the 8-hour per-job cap, `MAX_HOURS` in `modal_app.py`): re-run **the exact same command**; `--resume` continues from the last checkpoint, losing at most ~20 steps. Jobs are not retried automatically, so a failure costs one attempt: read the error before re-running. Changing a training setting (learning rate, λ, seed, ...) makes it refuse to resume; use a new `--out-dir` for a new experiment.

## Evaluation

**During development: validation set only** (1,272 questions, `--limit 0` = all):

```bash
# Baseline (frozen MedGemma)
modal run modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --output-dir /runs/eval/baseline_val"

# Final adapter of each run
modal run modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/ce_s42/adapter --output-dir /runs/eval/ce_s42_val"
modal run modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/brier_l1_s42/adapter --output-dir /runs/eval/brier_l1_s42_val"
modal run modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/brier_l5_s42/adapter --output-dir /runs/eval/brier_l5_s42_val"

# Any intermediate point: point --adapter at a snapshot (e.g. halfway through epoch 1)
modal run modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/ce_s42/snapshots/step_000320 --output-dir /runs/eval/ce_s42_step320_val"
```

**2- and 3-epoch models** (validation):

```bash
for r in ce_s42 brier_l1_s42 brier_l5_s42; do
  for e in 2ep 3ep; do
    modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/${r}_${e}/adapter --output-dir /runs/eval/${r}_${e}_val"
  done
done
```

**Training-set diagnostic** (not a held-out evaluation; needs `--allow-train-split`). Scores a model on the questions it was trained on, e.g. to check whether the Brier term improves the training-set Brier score. The 1-epoch runs trained on all 10,176 questions (≈ 27 min each); the stress runs on the first 1,000 (`--limit 1000`):

```bash
for r in ce_s42 brier_l1_s42 brier_l5_s42; do
  modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split train --limit 0 --allow-train-split --adapter /runs/$r/adapter --output-dir /runs/eval/${r}_train"
done
for r in stress_ce_s42 stress_brier_l1_s42 stress_brier_l5_s42; do
  modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split train --limit 1000 --allow-train-split --adapter /runs/$r/adapter --output-dir /runs/eval/${r}_train"
done
```

**Final evaluation, only after choosing the final models and settings** (needs `--allow-final-eval`; MedQA test = 1,273 questions, MedMCQA validation = 4,183). Run for the baseline (drop `--adapter`) and each final model:

```bash
modal run modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --adapter /runs/ce_s42/adapter --output-dir /runs/eval/ce_s42_test"
modal run modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --adapter /runs/ce_s42/adapter --output-dir /runs/eval/ce_s42_medmcqa"
```

### Calibration-over-training figure: snapshot evaluations (14 jobs, validation only)

Fills in the middle of `python -m medcal.gap_figure` (mean confidence − accuracy vs epochs, CE vs CE + 5·Brier). Snapshots already exist on Modal (saved every 20 steps); this only evaluates them. ≈ $0.12 each, ≈ $1.75 total. The output names must stay as below, since the figure script looks for them.

```bash
# Full-data runs: steps 40, 160, 320 of 636 (epochs 0.06, 0.25, 0.5)
for s in 40 160 320; do
  S=$(printf "%06d" $s)
  modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/ce_s42/snapshots/step_$S --output-dir /runs/eval/ce_s42_step${s}_val"
  modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/brier_l5_s42/snapshots/step_$S --output-dir /runs/eval/brier_l5_s42_step${s}_val"
done
# Stress runs: steps 60, 120, 180, 240 of 313 (epochs ≈ 1, 2, 3, 4)
for s in 60 120 180 240; do
  S=$(printf "%06d" $s)
  modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/stress_ce_s42/snapshots/step_$S --output-dir /runs/eval/stress_ce_s42_step${s}_val"
  modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split validation --limit 0 --adapter /runs/stress_brier_l5_s42/snapshots/step_$S --output-dir /runs/eval/stress_brier_l5_s42_step${s}_val"
done
```

Then download and draw:

```bash
for s in 40 160 320; do for r in ce_s42 brier_l5_s42; do modal run modal_app.py --task download --args eval/${r}_step${s}_val; done; done
for s in 60 120 180 240; do for r in stress_ce_s42 stress_brier_l5_s42; do modal run modal_app.py --task download --args eval/${r}_step${s}_val; done; done
python -m medcal.gap_figure
```

### Final evaluation: full command list (6 models × 2 datasets = 12 jobs)

Evaluation only: no training, and nothing already on Modal is overwritten (every job writes a new `/runs/eval/<model>_test` or `<model>_medmcqa` folder). Same code, prompt, scoring and bf16 L4 as the validation evals. Checked locally: MedQA test loads 1,273 questions and MedMCQA validation 4,183, with no parsing errors. Estimated cost: ≈ $0.10 per MedQA-test job and ≈ $0.30–0.40 per MedMCQA job, ≈ $2.5–3 in total. `--detach` lets them run in parallel; download afterwards.

```bash
# MedQA test (1,273 questions)
modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --output-dir /runs/eval/baseline_test"
modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --adapter /runs/ce_s42/adapter --output-dir /runs/eval/ce_s42_test"
modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --adapter /runs/brier_l1_s42/adapter --output-dir /runs/eval/brier_l1_s42_test"
modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --adapter /runs/brier_l5_s42/adapter --output-dir /runs/eval/brier_l5_s42_test"
modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --adapter /runs/stress_ce_s42/adapter --output-dir /runs/eval/stress_ce_s42_test"
modal run --detach modal_app.py --task evaluate --args "--dataset medqa --split test --limit 0 --allow-final-eval --adapter /runs/stress_brier_l5_s42/adapter --output-dir /runs/eval/stress_brier_l5_s42_test"

# MedMCQA validation (4,183 questions; distribution shift)
modal run --detach modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --output-dir /runs/eval/baseline_medmcqa"
modal run --detach modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --adapter /runs/ce_s42/adapter --output-dir /runs/eval/ce_s42_medmcqa"
modal run --detach modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --adapter /runs/brier_l1_s42/adapter --output-dir /runs/eval/brier_l1_s42_medmcqa"
modal run --detach modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --adapter /runs/brier_l5_s42/adapter --output-dir /runs/eval/brier_l5_s42_medmcqa"
modal run --detach modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --adapter /runs/stress_ce_s42/adapter --output-dir /runs/eval/stress_ce_s42_medmcqa"
modal run --detach modal_app.py --task evaluate --args "--dataset medmcqa --split validation --limit 0 --allow-final-eval --adapter /runs/stress_brier_l5_s42/adapter --output-dir /runs/eval/stress_brier_l5_s42_medmcqa"
```

When all 12 have finished (`modal container list` is empty), download them:

```bash
for m in baseline ce_s42 brier_l1_s42 brier_l5_s42 stress_ce_s42 stress_brier_l5_s42; do
  modal run modal_app.py --task download --args eval/${m}_test
  modal run modal_app.py --task download --args eval/${m}_medmcqa
done
```

Analysis (local, CPU only): calibration maps are fitted on each model's **validation** predictions and applied unchanged to its test / MedMCQA predictions:

```bash
python -m medcal.calibrate posthoc --fit outputs/eval/ce_s42_val/predictions.jsonl \
    --apply outputs/eval/ce_s42_test/predictions.jsonl outputs/eval/ce_s42_medmcqa/predictions.jsonl
python -m medcal.calibrate compare outputs/eval/ce_s42_test/predictions.jsonl outputs/eval/brier_l5_s42_test/predictions.jsonl
```

Each evaluation writes `metrics.json` (accuracy, ECE, Brier, `compute_dtype`) and `predictions.jsonl` (per-question probabilities).

## Downloading results

Results land in **`outputs/<run name>/`** on your laptop (git-ignored), mirroring Modal: `/runs/ce_s42` → `outputs/ce_s42/`, `/runs/eval/ce_s42_val` → `outputs/eval/ce_s42_val/`. Re-downloading replaces the older local copy; nothing on Modal is changed.

- **Automatic:** `--task train` / `--task evaluate` download when the job finishes, if your terminal is still attached.
- **Manual** (after a `--detach` run, or while a run is going, to get the latest logs):

```bash
modal run modal_app.py --task download --args ce_s42
modal run modal_app.py --task download --args eval/ce_s42_val
```

`snapshots/` is skipped by default (~32 per epoch, ~18 MB each). To include some, add `--snapshots` (also works on train/evaluate commands):

```bash
modal run modal_app.py --task download --args ce_s42 --snapshots epochs     # end of each epoch (recommended)
modal run modal_app.py --task download --args ce_s42 --snapshots every:5    # every 5th snapshot, plus the last
modal run modal_app.py --task download --args ce_s42 --snapshots 320,636    # specific steps
modal run modal_app.py --task download --args ce_s42 --snapshots all        # everything
```

The download prints which snapshot steps exist on Modal. You don't need snapshots locally to evaluate them: evaluate on Modal by pointing `--adapter` at `/runs/<run>/snapshots/step_XXXXXX`.

## Monitoring and spending

Each `modal run` prints a link and an app ID (`ap-...`). With several runs going, use that ID to pick one.

```bash
modal app list                  # running and recent apps (with their ap-... IDs)
modal container list            # running containers; each holds a GPU. Empty = nothing costing money
modal app logs <ap-ID>          # live log: step, loss, sec_per_step, eta_min, validation results
modal app stop <ap-ID>          # stop a run; checkpoints are kept and --resume continues it later
modal volume ls medcal-runs     # run folders on Modal
modal volume ls medcal-runs ce_s42
```

**Money used:** the Modal dashboard's Usage & Billing page (modal.com/settings/usage) shows credit used this month by app; there is no CLI command for it. The Apps page shows each run's GPU time.

## Analysis on your laptop (no GPU, no credit)

Needs `numpy` and `matplotlib` (`python3 -m pip install numpy matplotlib`). After downloading:

```bash
# Training and validation curves for all three runs
python3 -c "from medcal.plots import plot_training_curves; plot_training_curves({'CE': 'outputs/ce_s42', 'Brier λ=1': 'outputs/brier_l1_s42', 'Brier λ=5': 'outputs/brier_l5_s42'}).savefig('outputs/curves.png', dpi=200)"

# Metric bars, reliability diagrams and most-confident errors for the validation evaluations
python3 -c "from medcal.plots import compare_runs; compare_runs({'Pretrained': 'outputs/eval/baseline_val/predictions.jsonl', 'CE': 'outputs/eval/ce_s42_val/predictions.jsonl', 'Brier λ=1': 'outputs/eval/brier_l1_s42_val/predictions.jsonl', 'Brier λ=5': 'outputs/eval/brier_l5_s42_val/predictions.jsonl'}, out_dir='outputs/figures', show=False)"

# Compare two models on the same questions: B - A with 95% paired bootstrap intervals + McNemar test
python3 -m medcal.calibrate compare outputs/eval/ce_s42_val/predictions.jsonl outputs/eval/brier_l5_s42_val/predictions.jsonl

# Temperature scaling with only validation results: fit on a random half, report on the other half
python3 -m medcal.calibrate temperature --fit outputs/eval/ce_s42_val/predictions.jsonl --split-half

# Temperature scaling, final: fit on validation, report on test and MedMCQA (same model)
python3 -m medcal.calibrate temperature --fit outputs/eval/ce_s42_val/predictions.jsonl \
    --apply outputs/eval/ce_s42_test/predictions.jsonl outputs/eval/ce_s42_medmcqa/predictions.jsonl
```

Every metric is printed with a 95% bootstrap interval.

## Cleaning up

```bash
modal volume rm -r medcal-runs throughput_test
modal volume rm -r medcal-runs resume_test
```
