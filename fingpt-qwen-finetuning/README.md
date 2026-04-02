# FinGPT Qwen3.5-0.8B Sentiment Fine-tuning

Fine-tune `Qwen/Qwen3.5-0.8B` on the FinGPT financial sentiment dataset using QLoRA
(4-bit NF4 + LoRA adapters) via TRL SFTTrainer. Outputs a 3-class sentiment classifier:
**negative / neutral / positive**.

## Hardware Requirements

| GPU VRAM | Status |
|----------|--------|
| 8 GB     | Supported (default config) |
| 16 GB    | Increase `lora.r` to 32, `per_device_train_batch_size` to 2 |
| 24 GB    | Increase batch to 4, `gradient_accumulation_steps` to 4, disable `gradient_checkpointing` |

## Setup

### 1. Create virtual environment with uv

```bash
uv venv .venv
source .venv/bin/activate
```

### 2. Install PyTorch with CUDA

Check your CUDA version with `nvcc --version` or `nvidia-smi`, then install the matching wheel.
Example for CUDA 12.1:

```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install remaining dependencies

```bash
uv pip install -r requirements.txt
```

> **Note on transformers version:** `Qwen3.5` support requires the `main` branch of
> transformers (not yet in a stable PyPI release). `requirements.txt` installs it from
> git automatically. If you see `KeyError: 'qwen3.5'`, re-run the install.

### 4. (Optional) Flash Attention for ~30% training speedup

```bash
uv pip install flash-attn --no-build-isolation
```

Then in `train.py`, change `attn_implementation="eager"` to `attn_implementation="flash_attention_2"`.

## Training

```bash
python train.py
# or with a custom config:
python train.py --config config.yaml
```

Outputs are saved to `./output/fingpt-qwen35-lora/`:
```
output/fingpt-qwen35-lora/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── ...
```

## Inference

```bash
python inference.py --text "Apple reported record-breaking quarterly revenue."
# Sentiment: positive

python inference.py --text "The company filed for bankruptcy protection."
# Sentiment: negative
```

## Configuration

Edit `config.yaml` to adjust hyperparameters:

| Key | Default | Notes |
|-----|---------|-------|
| `lora.r` | 16 | LoRA rank — higher = more capacity, more VRAM |
| `lora.lora_alpha` | 32 | Keep at 2× rank |
| `training.learning_rate` | 2e-4 | Standard QLoRA LR |
| `training.num_train_epochs` | 3 | Usually sufficient for this dataset |
| `training.per_device_train_batch_size` | 1 | Increase if you have more VRAM |
| `training.max_seq_length` | 512 | Covers 99%+ of dataset samples |

## Dataset

[FinGPT/fingpt-sentiment-train](https://huggingface.co/datasets/FinGPT/fingpt-sentiment-train)
— 76,772 financial news/tweet samples labelled with 3-class sentiment.
