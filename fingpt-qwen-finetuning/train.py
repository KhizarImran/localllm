"""
Fine-tune Qwen3.5-0.8B on FinGPT/fingpt-sentiment-train using QLoRA + TRL SFTTrainer.

Usage:
    python train.py
    python train.py --config config.yaml
"""

import argparse
import os
import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def make_format_fn(tokenizer):
    """
    Converts a FinGPT dataset row into prompt/completion format.

    Dataset columns:
        instruction: "What is the sentiment of this news? ..."
        input:       <financial news text>
        output:      "positive" | "neutral" | "negative"

    SFTTrainer with prompt+completion columns automatically masks prompt tokens
    from the loss, so only the sentiment label contributes to training.

    IMPORTANT: enable_thinking=False suppresses Qwen3's chain-of-thought block
    (<think>...</think>). Without this, the model wraps its answer in reasoning
    text, which breaks single-label output and wastes sequence length.
    """
    def format_row(row):
        user_content = f"{row['instruction']}\n\n{row['input']}"
        messages = [{"role": "user", "content": user_content}]

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,  # appends <|im_start|>assistant\n
            enable_thinking=False,        # no <think> blocks
        )
        completion_text = row["output"] + tokenizer.eos_token

        return {"prompt": prompt_text, "completion": completion_text}

    return format_row


def load_model_and_tokenizer(cfg: dict):
    model_name = cfg["model_name"]
    bnb_cfg = cfg["bnb"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bnb_cfg["load_in_4bit"],
        bnb_4bit_quant_type=bnb_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=bnb_cfg["bnb_4bit_use_double_quant"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",  # switch to "flash_attention_2" if flash-attn is installed
    )

    # Required for gradient checkpointing with quantized models —
    # without these two lines, gradients are silently zero.
    model.config.use_cache = False
    model.enable_input_require_grads()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"  # right-pad during training

    return model, tokenizer


def make_lora_config(cfg: dict) -> LoraConfig:
    lora_cfg = cfg["lora"]
    target_modules = lora_cfg.get("target_modules")  # None triggers PEFT auto-detection

    return LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_cfg = cfg["training"]
    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    print("Loading dataset...")
    dataset = load_dataset(cfg["dataset_name"], split="train")
    format_fn = make_format_fn(tokenizer)
    dataset = dataset.map(
        format_fn,
        remove_columns=dataset.column_names,
        desc="Formatting dataset",
    )

    peft_config = make_lora_config(cfg)

    sft_config = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        num_train_epochs=t_cfg["num_train_epochs"],
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_ratio=t_cfg["warmup_ratio"],
        max_length=t_cfg["max_seq_length"],
        bf16=t_cfg["bf16"],
        fp16=t_cfg["fp16"],
        gradient_checkpointing=t_cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=t_cfg["optim"],
        logging_steps=t_cfg["logging_steps"],
        save_strategy=t_cfg["save_strategy"],
        save_total_limit=t_cfg["save_total_limit"],
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.model.print_trainable_parameters()

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapter to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Training complete.")


if __name__ == "__main__":
    main()
