"""Step 4: Evaluate the fine-tuned LoRA adapter and compare side-by-side against baseline."""

from pathlib import Path
from utils import load_config, load_json, load_model_and_tokenizer, generate_reply, save_json


def main():
    cfg = load_config()
    adapter_dir = cfg["training"]["adapter_dir"]
    baseline_file = Path(cfg["outputs"]["baseline_file"])

    baseline_map = {}
    if baseline_file.exists():
        for row in load_json(str(baseline_file)):
            baseline_map[row["id"]] = row["base_response"]
    else:
        print("Warning: baseline_responses.json not found. Run src/01_baseline.py for before/after diffs.")

    print(f"Loading base model + LoRA adapter from: {adapter_dir} ...")
    model, tokenizer = load_model_and_tokenizer(cfg, adapter_path=adapter_dir)

    prompts = load_json(cfg["data"]["prompts_file"])
    system_prompt = cfg["mentor"]["system_prompt"]
    gen_cfg = cfg["generation"]

    comparisons = []
    for item in prompts:
        print(f"\n==================== [{item['id']}] ====================")
        print(f"Prompt: {item['prompt']}\n")

        finetuned_reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            user_prompt=item["prompt"],
            system_prompt=system_prompt,
            max_new_tokens=gen_cfg["max_new_tokens"],
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
        )

        base_reply = baseline_map.get(item["id"], "(No baseline recorded)")
        if base_reply != "(No baseline recorded)":
            print(f"--- BEFORE (Base Qwen) ---\n{base_reply}\n")
        print(f"--- AFTER (Finance Mentor LoRA) ---\n{finetuned_reply}\n")

        comparisons.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "base_response": base_reply,
                "finetuned_response": finetuned_reply,
            }
        )

    out_file = cfg["outputs"]["comparison_file"]
    save_json(comparisons, out_file)
    print(f"Saved comparison report to: {out_file}")


if __name__ == "__main__":
    main()
