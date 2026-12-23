# Calibration-Drift-in-Medical-LLMs
COMS 4705 Natural Language Processing, Columbia University


Research prototype for the Fall 2026 Columbia NLP project.

## Research question

How does supervised fine-tuning change confidence calibration on medical multiple-choice QA, and can a Brier-regularized objective reduce miscalibration while preserving accuracy? Do any improvements carry over to MedMCQA or broader topic shifts?

## Planned comparisons

| Configuration | Training | Notes |
|---|---|---|
| Frozen MedGemma 1.5 4B IT | None | First baseline |
| Standard QLoRA | 4-option cross-entropy | First training experiment |
| Brier-augmented QLoRA | Cross-entropy + lambda × multiclass Brier | Second training experiment |

**Important:** This prototype uses *four-option, label-only cross-entropy* as the supervised objective, not full-language-model sequence SFT. The same four-option probabilities are used in training and evaluation. Do not describe this as full-response SFT in the report. The scripts are a carefully specified **pilot, not an end-to-end GPU-validated implementation**; confirm the model/PEFT compatibility and answer tokenization on your VM before launching an expensive full run.

Dataset: [`bigbio/med_qa`](https://huggingface.co/datasets/bigbio/med_qa), config `med_qa_en_4options_bigbio_qa` (10,178 train / 1,272 validation / 1,273 test). External evaluation: [`openlifescienceai/medmcqa`](https://huggingface.co/datasets/openlifescienceai/medmcqa) validation only, after freezing hyperparameters.

### File map

```
medcal/data.py           Load and normalize MedQA/MedMCQA records
medcal/inspect_data.py   Inspect a few examples (no GPU)
medcal/metrics.py        Accuracy, 15-bin ECE, multiclass Brier
medcal/runtime.py        Model, prompt, answer-label scoring, CE+Brier loss
medcal/evaluate.py       Pilot inference and metrics; saves raw predictions
medcal/train.py          Small gradient-accumulated LoRA training pilot
medcal/plots.py          Compare runs: metric bars, reliability diagrams, high-confidence errors
medcal/probes.py         Exploratory checks of next-token letter mass, prefills, free generation
medcal/colab_utils.py    Zip/download output folders from Colab
medcal/calibrate.py      CPU-only: temperature scaling, bootstrap intervals, paired model comparison
modal_app.py             Run training/evaluation on a Modal L4 (see docs/MODAL.md)
DrMaster.ipynb           Colab notebook that runs the pipeline (calls the modules above)
tests/                   Offline unit tests
experiments.csv          Empty shared run log; never enter fabricated scores
```

## Prerequisites

1. NVIDIA CUDA GPU; start with a **G2 `g2-standard-8` / 1 × L4 (24 GB)** if quota and credits permit. This is a proposed hardware choice, **not a verified working VM**.
2. Python 3.10+ and CUDA-enabled PyTorch.
3. Hugging Face account that has accepted the terms at [MedGemma 1.5 4B IT](https://huggingface.co/google/medgemma-1.5-4b-it). Model downloads require authentication; **the course's closed-model API key is not needed**.

## Local/VM installation

```bash
# On the VM, once nvidia-smi works and Python/PyTorch can see CUDA:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
hf auth login  # enter your own Hugging Face token privately, not in the repository
```

**Pin package versions after the first working GPU smoke test:** `python -m pip freeze > requirements-lock.txt`. Dependency versions have not yet been validated on the target VM. Review `requirements-lock.txt` before tracking it.

## Recommended run order

Start **small**, then increase the sample size/number of optimizer steps after the code works and timings are measured. Keep MedQA test and external datasets untouched until hyperparameters are frozen.

```bash
# 1. Validate data schema (CPU okay)
python -m medcal.inspect_data --dataset medqa --split validation --limit 3

# 2. Tiny pretrained baseline; confirm probabilities, metrics and performance
python -m medcal.evaluate --dataset medqa --split validation --limit 20 \
  --output-dir outputs/baseline_20

# 3. Standard CE training pilot (20 optimizer steps; 4 micro-batches per step)
python -m medcal.train --mode ce --max-examples 128 --max-steps 20 \
  --grad-accum 4 --out-dir outputs/ce_pilot

# 4. Evaluate newly saved adapter on THE SAME 20 examples
python -m medcal.evaluate --dataset medqa --split validation --limit 20 \
  --adapter outputs/ce_pilot/adapter --output-dir outputs/ce_pilot_eval_20

# 5. CE + Brier pilot with matched settings
python -m medcal.train --mode ce_brier --lambda-brier 0.1 \
  --max-examples 128 --max-steps 20 --grad-accum 4 \
  --out-dir outputs/brier_pilot

python -m medcal.evaluate --dataset medqa --split validation --limit 20 \
  --adapter outputs/brier_pilot/adapter --output-dir outputs/brier_pilot_eval_20
```

`--limit 20` uses the **first twenty examples**, not a random sample. These results are only for checking correctness; don't interpret their differences as meaningful scientific evidence. Increase to the **full MedQA validation set** (`--limit 0`) when the baseline is stable. For full fine-tuning, adjust `--max-examples` and `--max-steps` based on a throughput pilot. Each training run logs actual elapsed time.

Final evaluation, **only after** finalizing your training/selection protocol:

```bash
python -m medcal.evaluate --dataset medqa --split test --limit 0 \
  --allow-final-eval --output-dir outputs/final_medqa_test
python -m medcal.evaluate --dataset medmcqa --split validation --limit 0 \
  --allow-final-eval --output-dir outputs/final_medmcqa
```

**For adapter models**, add `--adapter outputs/<run>/adapter` to each evaluation command. Ensure identical prompts and scoring across all conditions.

## Running on Modal (cloud L4)

`modal_app.py` runs training and evaluation as Modal jobs on an L4 GPU, saving everything to the Modal Volume `medcal-runs`. Setup, every command, where results are saved and how to download them: **[docs/MODAL.md](docs/MODAL.md)**.

## Safety and validity checks

- Check MedQA's correct answer aligns to A/B/C/D. The loader deliberately **errors rather than guessing** if answer mapping is ambiguous.
- Verify the chat template and candidate label tokenization; the pilot errors if a label cannot be represented as a stable **single next token** after the prompt. If it errors, agree on an alternate scoring protocol **before running experiments**, not a silent fallback.
- Check nonzero LoRA gradients, positive finite losses and repeated evaluations before scaling.
- Keep data splits separate. Avoid tuning on MedQA test, MedMCQA validation or any external test set.
- Calibration measured using normalized option probabilities is a **conditional four-answer notion of confidence**, not real-world clinical safety or general-purpose uncertainty.
- Brier is a strictly proper scoring rule for full distributions, but lower Brier does not guarantee lower binned ECE or higher accuracy.
- Google credit is a financial resource; shut down VMs after use and monitor attached disk charges.
