"""Step 5: Interactive chat with your fine-tuned Qwen Finance & Markets Mentor."""

from utils import load_config, load_model_and_tokenizer, generate_reply


def main():
    cfg = load_config()
    adapter_dir = cfg["training"]["adapter_dir"]
    print(f"Loading Finance Mentor ({cfg['model']['model_id']} + {adapter_dir}) ...")
    model, tokenizer = load_model_and_tokenizer(cfg, adapter_path=adapter_dir)

    system_prompt = cfg["mentor"]["system_prompt"]
    gen_cfg = cfg["generation"]
    history = []

    print("\nFinance Mentor is ready! Type your question (or 'exit' to quit, 'reset' to clear chat).\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.lower() == "reset":
            history.clear()
            print("[Conversation cleared]\n")
            continue

        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            user_prompt=user_input,
            system_prompt=system_prompt,
            max_new_tokens=gen_cfg["max_new_tokens"],
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            history=history,
        )
        print(f"\nMentor: {reply}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
