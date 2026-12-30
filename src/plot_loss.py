"""Plot training loss, evaluation loss, and learning rate from TRL Trainer log_history."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def extract_loss_series(log_history: List[Dict]) -> Dict[str, List[Tuple[float, float]]]:
    """Extract (step, value) series for train_loss, eval_loss, and learning_rate."""
    train_loss: List[Tuple[float, float]] = []
    eval_loss: List[Tuple[float, float]] = []
    learning_rate: List[Tuple[float, float]] = []

    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        if "loss" in entry:
            train_loss.append((float(step), float(entry["loss"])))
        if "eval_loss" in entry:
            eval_loss.append((float(step), float(entry["eval_loss"])))
        if "learning_rate" in entry:
            learning_rate.append((float(step), float(entry["learning_rate"])))

    return {
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "learning_rate": learning_rate,
    }


def detect_overfitting(eval_loss: List[Tuple[float, float]]) -> Optional[str]:
    """Return a warning message if final eval loss rose above the best eval loss."""
    if len(eval_loss) < 2:
        return None
    best_step, best_val = min(eval_loss, key=lambda x: x[1])
    last_step, last_val = eval_loss[-1]
    if last_val > best_val * 1.02:
        return (
            f"Possible overfitting detected: eval_loss rose from {best_val:.4f} "
            f"(step {int(best_step)}) to {last_val:.4f} (step {int(last_step)})."
        )
    return None


def plot_training_curves(
    log_history: List[Dict],
    output_path: str = "outputs/loss_curve.png",
    show: bool = False,
) -> Path:
    """Save a two-panel figure showing Train/Eval loss and Learning Rate."""
    import matplotlib.pyplot as plt

    series = extract_loss_series(log_history)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    if series["train_loss"]:
        steps, vals = zip(*series["train_loss"])
        ax1.plot(steps, vals, label="Train Loss", marker="o", markersize=3)
    if series["eval_loss"]:
        steps, vals = zip(*series["eval_loss"])
        ax1.plot(steps, vals, label="Eval Loss", marker="s", markersize=5, linewidth=2)
    ax1.set_title("QLoRA Training & Eval Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    if series["train_loss"] or series["eval_loss"]:
        ax1.legend()

    if series["learning_rate"]:
        steps, vals = zip(*series["learning_rate"])
        ax2.plot(steps, vals, label="Learning Rate", color="tab:green")
    ax2.set_title("Learning Rate Schedule")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("LR")
    ax2.grid(True, alpha=0.3)

    warning = detect_overfitting(series["eval_loss"])
    if warning:
        fig.suptitle(warning, fontsize=10, color="crimson")

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out


def main():
    log_file = Path("outputs/training_log_history.json")
    if not log_file.exists():
        raise FileNotFoundError(
            f"Log history not found at {log_file.resolve()}. Run `python src/03_train_lora.py` first."
        )
    with log_file.open("r", encoding="utf-8") as f:
        log_history = json.load(f)

    out_path = plot_training_curves(log_history, output_path="outputs/loss_curve.png", show=False)
    print(f"Saved loss visualization to: {out_path.resolve()}")

    series = extract_loss_series(log_history)
    warning = detect_overfitting(series["eval_loss"])
    if warning:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
