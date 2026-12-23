"""Shared prompt, label scoring, and MedGemma loading for inference/training."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import DEFAULT_INSTRUCTION, LABELS, make_user_question

MODEL_ID = "google/medgemma-1.5-4b-it"


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def resolve_dtype(dtype="auto"):
    """Compute dtype for the 4-bit model: "auto", "fp32", "bf16", or a torch dtype.

    "auto" = bf16 only on GPUs with native bf16 (compute capability >= 8: L4, A100, ...),
    otherwise fp32. Don't use torch.cuda.is_bf16_supported(): it returns True on a T4
    because bf16 can be emulated there. float16 is not offered: MedGemma overflows to
    non-finite logits in fp16.
    """
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype in (None, "auto"):
        if not torch.cuda.is_available():
            return torch.float32  # load_model raises a clear "no GPU" error
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of auto, {', '.join(DTYPES)}; got {dtype!r}")
    return DTYPES[dtype]


def dtype_name(dtype):
    return {v: k for k, v in DTYPES.items()}[dtype]


def load_model(model_id=MODEL_ID, adapter_path=None, training=False, dtype="auto"):
    """Requires an NVIDIA GPU and accepted Hugging Face model access terms. See resolve_dtype."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Confirm GPU VM, NVIDIA drivers and CUDA PyTorch.")
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    processor = AutoProcessor.from_pretrained(model_id)
    dtype = resolve_dtype(dtype)
    print(f"Loading {model_id} in 4-bit with {dtype_name(dtype)} compute "
          f"on {torch.cuda.get_device_name(0)}", flush=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, quantization_config=quant, device_map="auto", torch_dtype=dtype
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=training)
    if training:
        model.config.use_cache = False
    else:
        model.eval()
    return processor, model


def format_prompt(processor, example, instruction=DEFAULT_INSTRUCTION):
    text = make_user_question(example, instruction)
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": text}]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def prepare_label_batch(processor, examples, device):
    """Safe one-example scoring. Fail closed if candidate answer label is not 1 token.

    This check prevents silently mis-scoring the four labels. Full-sequence
    answer scoring is a possible alternative, but requires a different loss.
    """
    if len(examples) != 1:
        raise ValueError("Initial pilot intentionally supports batch size 1")
    tokenizer = processor.tokenizer
    prompt = format_prompt(processor, examples[0])
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    label_token_ids = []
    for letter in LABELS:
        continuation = tokenizer(prompt + letter, add_special_tokens=False)["input_ids"]
        if continuation[:len(ids)] != ids or len(continuation) != len(ids) + 1:
            raise RuntimeError(
                f"Label {letter} is not a stable single-token continuation. "
                "Do not run training/eval until the team validates a revised prompt/scoring method."
            )
        label_token_ids.append(continuation[-1])
    if len(set(label_token_ids)) != 4:
        raise RuntimeError("The four labels did not map to distinct tokens")
    inputs = {"input_ids": torch.tensor([ids], device=device, dtype=torch.long),
              "attention_mask": torch.ones((1, len(ids)), device=device, dtype=torch.long)}
    return inputs, torch.tensor(label_token_ids, device=device), examples[0]["label"]


def forward_label_logits(model, prepared, return_full=False):
    inputs, label_token_ids, target = prepared
    outputs = model(**inputs, use_cache=False)
    # Taking last-position logits computes the *next* token distribution.
    last = outputs.logits[:, -1, :]
    logits = last.index_select(-1, label_token_ids).float()
    if return_full:  # whole-vocabulary next-token logits, for diagnostics only
        return logits, target, last.float()
    return logits, target


def calc_loss(four_logits, target, lambda_brier):
    y = torch.tensor([target], device=four_logits.device)
    ce = F.cross_entropy(four_logits, y)
    p = torch.softmax(four_logits, dim=-1)
    one_hot = F.one_hot(y, num_classes=4).float()
    brier = torch.sum((p - one_hot) ** 2, dim=-1).mean()
    return ce + lambda_brier * brier, ce, brier
