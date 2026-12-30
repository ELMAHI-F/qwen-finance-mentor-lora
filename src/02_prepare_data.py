"""Step 2: Download, clean, blend finance datasets, and save Qwen chat-ready JSONL files."""

import json
import random
import re
from pathlib import Path
from typing import Dict, List

from utils import load_config


def strip_inst_tags(raw_prompt: str) -> str:
    """Remove legacy Llama [INST] <<SYS>> ... <</SYS>> ... [/INST] tags from FinGPT prompts."""
    text = raw_prompt.strip()
    text = re.sub(r"\[INST\]\s*", "", text)
    text = re.sub(r"\s*\[/INST\]", "", text)
    text = re.sub(r"<<SYS>>.*?<</SYS>>\s*", "", text, flags=re.DOTALL)
    return text.strip()


def build_forecaster_examples(cfg: Dict, mentor_system_prompt: str) -> List[Dict]:
    """Load FinGPT Dow-30 market movement forecaster dataset and format as chat messages."""
    from datasets import load_dataset

    ds_name = cfg["data"]["forecaster_dataset"]
    max_samples = cfg["data"]["forecaster_max_samples"]
    seed = cfg["data"]["seed"]

    print(f"Loading market movement dataset: {ds_name} ...")
    ds = load_dataset(ds_name, split="train")
    ds = ds.shuffle(seed=seed)

    examples = []
    for row in ds:
        if len(examples) >= max_samples:
            break
        prompt_raw = (row.get("prompt") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not prompt_raw or not answer:
            continue
        if row.get("exceed_max_length") is True:
            continue

        clean_user = strip_inst_tags(prompt_raw)
        if not clean_user:
            continue

        # Append a brief educational disclaimer reminder so the mentor tone stays consistent
        if "not financial advice" not in answer.lower():
            answer = (
                f"{answer}\n\n"
                "*Note: This market analysis is for educational purposes only and is not financial advice.*"
            )

        examples.append(
            {
                "source": "fingpt_forecaster",
                "messages": [
                    {"role": "system", "content": mentor_system_prompt},
                    {"role": "user", "content": clean_user},
                    {"role": "assistant", "content": answer},
                ],
            }
        )

    print(f"  -> Collected {len(examples)} FinGPT Forecaster examples.")
    return examples


def build_instruct_examples(cfg: Dict, mentor_system_prompt: str) -> List[Dict]:
    """Load Sujet-Finance-Instruct-177k and keep clean QA / analytical rows."""
    from datasets import load_dataset

    ds_name = cfg["data"]["instruct_dataset"]
    max_samples = cfg["data"]["instruct_max_samples"]
    allowed_tasks = set(cfg["data"].get("instruct_task_types") or [])
    seed = cfg["data"]["seed"]

    print(f"Loading finance instruction dataset: {ds_name} ...")
    # Use streaming so we don't download all 177k rows when only sampling a few hundred
    ds = load_dataset(ds_name, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)

    examples = []
    for row in ds:
        if len(examples) >= max_samples:
            break
        task_type = (row.get("task_type") or "").strip()
        if allowed_tasks and task_type not in allowed_tasks:
            continue

        user_text = (row.get("user_prompt") or row.get("inputs") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not user_text or not answer:
            continue
        # Skip extremely long items that bloat VRAM on free T4
        if len(user_text) + len(answer) > 3000:
            continue

        examples.append(
            {
                "source": f"sujet_{task_type.lower().replace(' ', '_') or 'general'}",
                "messages": [
                    {"role": "system", "content": mentor_system_prompt},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": answer},
                ],
            }
        )

    print(f"  -> Collected {len(examples)} Sujet Finance Instruct examples.")
    return examples


def write_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    cfg = load_config()
    seed = cfg["data"]["seed"]
    random.seed(seed)
    mentor_prompt = cfg["mentor"]["system_prompt"]

    forecaster = build_forecaster_examples(cfg, mentor_prompt)
    instruct = build_instruct_examples(cfg, mentor_prompt)

    combined = forecaster + instruct
    random.shuffle(combined)

    if not combined:
        raise RuntimeError("No training examples were collected. Check dataset names and network access.")

    eval_ratio = cfg["data"]["eval_split_ratio"]
    split_idx = max(1, int(len(combined) * (1.0 - eval_ratio)))
    train_data = combined[:split_idx]
    eval_data = combined[split_idx:]

    out_dir = Path(cfg["data"]["processed_dir"])
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"

    write_jsonl(train_data, train_path)
    write_jsonl(eval_data, eval_path)

    print(f"\nDone! Saved {len(train_data)} train examples -> {train_path}")
    print(f"      Saved {len(eval_data)} eval examples  -> {eval_path}")
    print("\nSample formatted record:")
    print(json.dumps(train_data[0], indent=2, ensure_ascii=False)[:1000])


if __name__ == "__main__":
    main()
