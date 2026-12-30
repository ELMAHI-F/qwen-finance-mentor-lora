"""Step 3: Fine-tune Qwen with QLoRA (4-bit) using PEFT + TRL SFTTrainer."""

import inspect
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from utils import get_compute_dtype, load_config, load_model_and_tokenizer, save_json
from plot_loss import plot_training_curves, detect_overfitting, extract_loss_series


def format_chat_texts(examples, tokenizer):
    """Apply Qwen's native chat template to each conversation."""
    texts = [
        tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        for msgs in examples["messages"]
    ]
    return {"text": texts}


def main():
    cfg = load_config()
    processed_dir = Path(cfg["data"]["processed_dir"])
    train_file = processed_dir / "train.jsonl"
    eval_file = processed_dir / "eval.jsonl"

    if not train_file.exists() or not eval_file.exists():
        raise FileNotFoundError(
            "Processed datasets not found. Run `python src/02_prepare_data.py` first."
        )

    print(f"Loading 4-bit base model: {cfg['model']['model_id']} ...")
    model, tokenizer = load_model_and_tokenizer(cfg)
    model.config.use_cache = False  # required during training with gradient checkpointing

    print("Loading processed JSONL datasets ...")
    train_ds = load_dataset("json", data_files=str(train_file), split="train")
    eval_ds = load_dataset("json", data_files=str(eval_file), split="train")

    train_ds = train_ds.map(lambda batch: format_chat_texts(batch, tokenizer), batched=True)
    eval_ds = eval_ds.map(lambda batch: format_chat_texts(batch, tokenizer), batched=True)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )

    tr_cfg = cfg["training"]
    compute_dtype = get_compute_dtype()
    use_bf16 = compute_dtype.name == "bfloat16" if hasattr(compute_dtype, "name") else str(compute_dtype).endswith("bfloat16")

    sft_kwargs = dict(
        output_dir=tr_cfg["output_dir"],
        num_train_epochs=tr_cfg["num_train_epochs"],
        per_device_train_batch_size=tr_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tr_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tr_cfg["gradient_accumulation_steps"],
        learning_rate=float(tr_cfg["learning_rate"]),
        weight_decay=tr_cfg["weight_decay"],
        warmup_ratio=tr_cfg["warmup_ratio"],
        lr_scheduler_type=tr_cfg["lr_scheduler_type"],
        optim=tr_cfg["optim"],
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        logging_steps=tr_cfg["logging_steps"],
        eval_strategy=tr_cfg["eval_strategy"],
        save_strategy=tr_cfg["save_strategy"],
        save_total_limit=tr_cfg["save_total_limit"],
        report_to=tr_cfg["report_to"],
    )

    # Compatibility across TRL versions (max_length vs max_seq_length)
    sig_params = inspect.signature(SFTConfig.__init__).parameters
    if "max_length" in sig_params:
        sft_kwargs["max_length"] = cfg["model"]["max_seq_length"]
    elif "max_seq_length" in sig_params:
        sft_kwargs["max_seq_length"] = cfg["model"]["max_seq_length"]

    if "dataset_text_field" in sig_params:
        sft_kwargs["dataset_text_field"] = "text"

    training_args = SFTConfig(**sft_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
    )
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    print("\nStarting QLoRA fine-tuning ...")
    trainer.train()

    adapter_dir = Path(tr_cfg["adapter_dir"])
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Save training log history & generate loss curve PNG
    log_path = "outputs/training_log_history.json"
    save_json(trainer.state.log_history, log_path)
    curve_path = plot_training_curves(
        trainer.state.log_history,
        output_path="outputs/loss_curve.png",
        show=False,
    )
    warning = detect_overfitting(extract_loss_series(trainer.state.log_history)["eval_loss"])

    print(f"\nTraining complete! LoRA adapter saved to: {adapter_dir.resolve()}")
    print(f"Training logs saved to: {Path(log_path).resolve()}")
    print(f"Loss curve saved to:    {curve_path.resolve()}")
    if warning:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
