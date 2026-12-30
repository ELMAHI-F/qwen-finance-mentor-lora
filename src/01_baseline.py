"""Step 1: Run fixed finance mentor prompts on the BASE Qwen model (before training)."""

import torch
from utils import load_config, load_json, load_model_and_tokenizer, generate_reply, save_json


def main():
    cfg = load_config()
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"\nLoading base model: {cfg['model']['model_id']} ...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    prompts = load_json(cfg["data"]["prompts_file"])
    system_prompt = cfg["mentor"]["system_prompt"]
    gen_cfg = cfg["generation"]

    results = []
    for item in prompts:
        print(f"\n--- [{item['id']}] ({item['category']}) ---")
        print(f"Prompt: {item['prompt']}")
        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            user_prompt=item["prompt"],
            system_prompt=system_prompt,
            max_new_tokens=gen_cfg["max_new_tokens"],
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
        )
        print(f"Base Qwen:\n{reply}\n")
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "base_response": reply,
            }
        )

    out_file = cfg["outputs"]["baseline_file"]
    save_json(results, out_file)
    print(f"Saved baseline responses to: {out_file}")


if __name__ == "__main__":
    main()
