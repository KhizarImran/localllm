"""
Evaluate fine-tuned vs base model on zeroshot/twitter-financial-news-sentiment.

Label mapping: 0 (Bearish) → negative, 1 (Bullish) → positive, 2 (Neutral) → neutral

Usage:
    # Install dependencies
    uv pip install scikit-learn

    # Compare fine-tuned vs base
    python evaluate.py

    # Fine-tuned only
    python evaluate.py --skip-base

    # Base only
    python evaluate.py --skip-finetuned

    # Use validation split only (2,486 samples) instead of full dataset
    python evaluate.py --split validation

    # Limit samples (useful for a quick sanity check)
    python evaluate.py --max-samples 200
"""

import argparse
import sys
import os
from datetime import datetime
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class _Tee:
    """Write to both stdout and a log file simultaneously."""
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file = open(log_path, "w", buffering=1)
        self._stdout = sys.stdout

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        self._file.close()


LABEL_MAP = {0: "negative", 1: "positive", 2: "neutral"}

INSTRUCTION = (
    "What is the sentiment of this news? "
    "Please choose an answer from {negative/neutral/positive}."
)

SENTIMENT_LABELS = {"positive", "negative", "neutral"}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def make_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_finetuned(base_model_name: str, adapter_path: str):
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=make_bnb_config(),
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer


def load_base(base_model_name: str):
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=make_bnb_config(),
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict(model, tokenizer, text: str) -> str:
    messages = [{"role": "user", "content": f"{INSTRUCTION}\n\n{text}"}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    raw = tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip().lower()

    for label in SENTIMENT_LABELS:
        if label in raw:
            return label

    return "unknown"


def run_eval(model, tokenizer, samples: list[dict], label: str) -> None:
    """Run inference over all samples and print metrics."""
    print(f"\n{'='*60}")
    print(f"  Evaluating: {label}")
    print(f"  Samples: {len(samples)}")
    print(f"{'='*60}")

    true_labels = []
    pred_labels = []
    unknown_count = 0

    for i, sample in enumerate(samples):
        true_label = LABEL_MAP[sample["label"]]
        pred_label = predict(model, tokenizer, sample["text"])

        true_labels.append(true_label)
        pred_labels.append(pred_label)

        if pred_label == "unknown":
            unknown_count += 1

        if (i + 1) % 100 == 0:
            current_acc = accuracy_score(true_labels, pred_labels)
            print(f"  [{i+1}/{len(samples)}] running accuracy: {current_acc:.3f}")

    # Filter out unknowns for clean metrics
    filtered = [(t, p) for t, p in zip(true_labels, pred_labels) if p != "unknown"]
    if filtered:
        t_clean, p_clean = zip(*filtered)
    else:
        t_clean, p_clean = true_labels, pred_labels

    print(f"\nResults for: {label}")
    print(f"  Total samples:    {len(samples)}")
    print(f"  Unknown outputs:  {unknown_count} ({unknown_count/len(samples)*100:.1f}%)")
    print(f"  Accuracy:         {accuracy_score(t_clean, p_clean):.4f}")
    print()
    print(classification_report(t_clean, p_clean, labels=["positive", "negative", "neutral"]))
    print("Confusion matrix (rows=true, cols=pred):")
    print("  Labels: positive, negative, neutral")
    cm = confusion_matrix(t_clean, p_clean, labels=["positive", "negative", "neutral"])
    for row in cm:
        print(" ", row.tolist())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate sentiment model on Twitter financial news")
    parser.add_argument(
        "--adapter",
        default="./output/fingpt-qwen35-lora",
        help="Path to LoRA adapter directory",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-0.8B",
        help="Base model name or path",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation"],
        help="Dataset split to evaluate on (default: validation, 2,486 samples)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap the number of samples (useful for quick checks)",
    )
    parser.add_argument("--skip-base", action="store_true", help="Skip base model evaluation")
    parser.add_argument("--skip-finetuned", action="store_true", help="Skip fine-tuned model evaluation")
    args = parser.parse_args()

    # Set up logging to file
    log_path = os.path.join("eval_logs", datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log")
    tee = _Tee(log_path)
    sys.stdout = tee
    print(f"Logging to: {log_path}\n")

    # Load dataset
    print(f"Loading zeroshot/twitter-financial-news-sentiment ({args.split} split)...")
    dataset = load_dataset("zeroshot/twitter-financial-news-sentiment", split=args.split)
    samples = list(dataset)

    if args.max_samples:
        samples = samples[:args.max_samples]

    print(f"Loaded {len(samples)} samples")
    print(f"Label distribution: { {LABEL_MAP[s['label']] for s in samples} }")

    # Fine-tuned model
    if not args.skip_finetuned:
        print(f"\nLoading fine-tuned model ({args.base_model} + {args.adapter})...")
        model, tokenizer = load_finetuned(args.base_model, args.adapter)
        run_eval(model, tokenizer, samples, label="Fine-tuned (QLoRA adapter)")
        del model, tokenizer
        torch.cuda.empty_cache()

    # Base model
    if not args.skip_base:
        print(f"\nLoading base model ({args.base_model})...")
        model, tokenizer = load_base(args.base_model)
        run_eval(model, tokenizer, samples, label="Base model (no fine-tuning)")
        del model, tokenizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    finally:
        if isinstance(sys.stdout, _Tee):
            sys.stdout.close()
            sys.stdout = sys.__stdout__
