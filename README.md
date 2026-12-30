# Qwen Finance & Markets Mentor — QLoRA Fine-Tuning

A beginner-friendly, end-to-end project for fine-tuning **`Qwen/Qwen2.5-1.5B-Instruct`** (or `3B-Instruct`) with **QLoRA** on a free **Google Colab T4 GPU (15 GB VRAM)** to act as a **Finance & Market Movement Mentor**.

---

## Project Structure

```text
Finetunning/
├── README.md                              # This guide
├── requirements.txt                       # Colab / GPU dependencies
├── configs/
│   └── config.yaml                        # Model, dataset mix, LoRA & training settings
├── data/
│   └── mentor_prompts.json                # Fixed prompts to compare Before vs. After
├── src/
│   ├── __init__.py
│   ├── utils.py                           # Shared config, 4-bit model loader & generation helper
│   ├── 01_baseline.py                     # Step 1: Run base Qwen before training
│   ├── 02_prepare_data.py                 # Step 2: Download, clean & format finance datasets
│   ├── 03_train_lora.py                   # Step 3: QLoRA fine-tuning with PEFT + TRL
│   ├── 04_evaluate.py                     # Step 4: Compare base vs. fine-tuned adapter
│   └── 05_chat_mentor.py                  # Step 5: Interactive chat with your mentor
└── notebooks/
    └── qwen_finance_mentor_colab.ipynb    # All-in-one notebook ready for Google Colab
```

---

## Recommended Datasets (Used in This Project)

| Dataset | Purpose | Key Columns |
| :--- | :--- | :--- |
| **[`FinGPT/fingpt-forecaster-dow30-202305-202405`](https://huggingface.co/datasets/FinGPT/fingpt-forecaster-dow30-202305-202405)** | Market movement reasoning on Dow 30 stocks using historical prices & news. | `prompt`, `answer`, `label`, `symbol`, `period` |
| **[`sujet-ai/Sujet-Finance-Instruct-177k`](https://huggingface.co/datasets/sujet-ai/Sujet-Finance-Instruct-177k)** | Broad finance QA, sentiment, accounting, and concept explanations. | `system_prompt`, `user_prompt`, `inputs`, `answer`, `task_type` |

Other great alternatives you can swap in later:
- `gbharti/finance-alpaca` (general finance instruction QA)
- `FinGPT/fingpt-sentiment-train` (headline & tweet sentiment classification)
- `virattt/financial-qa-10K` (SEC 10-K filing Q&A)

---

## How to Adapt Qwen Into a "Finance Mentor"

Instead of just memorizing definitions, we shape the model with **three levers**:
1. **Consistent Mentor System Prompt** (in `configs/config.yaml`): instructs Qwen to break down concepts simply, separate *bullish catalysts / risks / data signals*, explain *why* markets react, and remind learners this is educational (not financial advice).
2. **Blended Training Data** (`src/02_prepare_data.py`): mixes *market movement analysis* (FinGPT Forecaster) with *foundational finance QA* (Sujet-Finance-Instruct-177k).
3. **Clean Chat Formatting**: strips legacy `[INST] <<SYS>> ... [/INST]` tags from FinGPT Forecaster and formats every example into Qwen's native `messages` chat template.

---

## Quick Start on Google Colab (T4 GPU)

### Option A: All-in-One Notebook (Easiest)
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `notebooks/qwen_finance_mentor_colab.ipynb`.
3. Go to **Runtime → Change runtime type → T4 GPU**.
4. Run the cells top to bottom.

### Option B: Run the Modular Scripts in Colab
Upload this folder to Google Drive (e.g., `/content/drive/MyDrive/Finetunning`), mount Drive in Colab, then run:

```bash
pip install -r requirements.txt

python src/01_baseline.py        # Save base model answers
python src/02_prepare_data.py    # Build train/eval JSONL files in data/processed/
python src/03_train_lora.py      # Train QLoRA adapter + auto-save outputs/loss_curve.png
python src/plot_loss.py          # Re-plot loss curve from outputs/training_log_history.json
python src/04_evaluate.py        # Compare baseline vs. fine-tuned side-by-side
python src/05_chat_mentor.py     # Chat interactively with your mentor
pytest -q                        # Run CPU-only unit tests in tests/
```

---

## Recommended Lab Experiments (Change 1 Thing at a Time)

Once your first run works, keep notes on `eval_loss` and output quality:
1. **LoRA rank `r`:** try `8`, `16`, `32` (keep `lora_alpha = 2 * r`).
2. **Learning rate:** try `5e-5`, `2e-4`, `5e-4`.
3. **Data mix:** 100% Forecaster vs. 50/50 mix vs. adding your own hand-written mentor examples.
4. **Epochs:** `1` vs. `2` vs. `4` (if `eval_loss` rises while `train_loss` falls, you're overfitting).
5. **Model size:** upgrade from `Qwen/Qwen2.5-1.5B-Instruct` to `Qwen/Qwen2.5-3B-Instruct`.
