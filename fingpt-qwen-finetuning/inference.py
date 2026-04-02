"""
Run sentiment inference using the fine-tuned QLoRA adapter or the base model.

Usage:
    # Fine-tuned model
    python inference.py --text "Apple reported record earnings this quarter."

    # Base model (no adapter — for comparison)
    python inference.py --text "Apple reported record earnings this quarter." --no-adapter

    # Custom adapter path
    python inference.py --text "..." --adapter ./output/fingpt-qwen35-lora
"""

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SENTIMENT_LABELS = {"positive", "negative", "neutral"}

INSTRUCTION = (
    "What is the sentiment of this news? "
    "Please choose an answer from {negative/neutral/positive}."
)


def make_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_finetuned(base_model_name: str, adapter_path: str, load_in_4bit: bool = True):
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=make_bnb_config() if load_in_4bit else None,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    # Load tokenizer from the adapter dir so special tokens are correct
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    return model, tokenizer


def load_base(base_model_name: str, load_in_4bit: bool = True):
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=make_bnb_config() if load_in_4bit else None,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    return model, tokenizer


def predict_sentiment(model, tokenizer, text: str) -> str:
    messages = [{"role": "user", "content": f"{INSTRUCTION}\n\n{text}"}]

    # enable_thinking=False suppresses Qwen3's <think>...</think> block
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
    generated_ids = output_ids[0][prompt_len:]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip().lower()

    for label in SENTIMENT_LABELS:
        if label in raw_output:
            return label

    return raw_output


def main():
    parser = argparse.ArgumentParser(description="FinGPT sentiment inference")
    parser.add_argument("--text", required=True, help="Financial news text to classify")
    parser.add_argument(
        "--adapter",
        default="./output/fingpt-qwen35-lora",
        help="Path to saved LoRA adapter directory",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-0.8B",
        help="Base model name or local path",
    )
    parser.add_argument(
        "--no-adapter",
        action="store_true",
        help="Run the base model only (no fine-tuning) — useful for comparison",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Load in full BF16 instead of 4-bit (requires more VRAM)",
    )
    args = parser.parse_args()

    load_in_4bit = not args.no_4bit

    if args.no_adapter:
        print(f"Loading base model {args.base_model} (no adapter)...")
        model, tokenizer = load_base(args.base_model, load_in_4bit)
        tag = "base"
    else:
        print(f"Loading {args.base_model} with adapter {args.adapter}...")
        model, tokenizer = load_finetuned(args.base_model, args.adapter, load_in_4bit)
        tag = "fine-tuned"

    print(f"\nInput:     {args.text}")
    label = predict_sentiment(model, tokenizer, args.text)
    print(f"Sentiment ({tag}): {label}")


if __name__ == "__main__":
    main()
