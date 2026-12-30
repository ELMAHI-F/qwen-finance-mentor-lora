"""Shared utilities for loading config, 4-bit Qwen models, and generating responses."""

from pathlib import Path
from typing import Dict, List, Optional
import json
import yaml


def load_config(config_path: str = "configs/config.yaml") -> Dict:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_compute_dtype():
    """Use native bf16 only on Ampere+ GPUs (compute capability >= 8.0); otherwise fp16 (e.g., Colab T4)."""
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_tokenizer(model_id: str):
    """Load tokenizer and ensure pad token is defined."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model_and_tokenizer(cfg: Dict, adapter_path: Optional[str] = None):
    """Load Qwen in 4-bit QLoRA mode and optionally attach a trained LoRA adapter."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    model_cfg = cfg["model"]
    model_id = model_cfg["model_id"]
    compute_dtype = get_compute_dtype()

    tokenizer = load_tokenizer(model_id)

    bnb_config = None
    if model_cfg.get("load_in_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = True

    if adapter_path:
        from peft import PeftModel

        adapter_dir = Path(adapter_path)
        if not adapter_dir.exists():
            raise FileNotFoundError(
                f"Adapter not found at {adapter_dir.resolve()}. Run src/03_train_lora.py first."
            )
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    model.eval()
    return model, tokenizer


def generate_reply(
    model,
    tokenizer,
    user_prompt: str,
    system_prompt: str,
    max_new_tokens: int = 384,
    temperature: float = 0.3,
    top_p: float = 0.9,
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Generate a single response using Qwen's chat template."""
    import torch

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def save_json(data, path: str) -> None:
    """Save JSON with UTF-8 encoding, creating parent folders if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str):
    """Load JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
