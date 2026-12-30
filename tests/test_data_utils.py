"""CPU-only unit tests for config, prompt data, preprocessing, and loss plotting utilities."""

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from plot_loss import detect_overfitting, extract_loss_series  # noqa: E402
from utils import load_config, load_json, save_json  # noqa: E402


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_has_required_sections():
    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    for key in ("model", "mentor", "data", "lora", "training", "generation", "outputs"):
        assert key in cfg, f"Missing config section: {key}"
    assert cfg["lora"]["r"] > 0
    assert cfg["lora"]["lora_alpha"] >= cfg["lora"]["r"]
    assert 0.0 < cfg["data"]["eval_split_ratio"] < 1.0
    assert float(cfg["training"]["learning_rate"]) > 0


def test_mentor_prompts_schema():
    prompts = load_json(str(ROOT / "data" / "mentor_prompts.json"))
    assert isinstance(prompts, list) and len(prompts) >= 3
    ids = set()
    for item in prompts:
        assert item.get("id") and item["id"] not in ids
        assert item.get("category")
        assert item.get("prompt")
        ids.add(item["id"])


def test_strip_inst_tags_removes_legacy_llama_markup():
    prep = _load_module("prepare_data", "02_prepare_data.py")
    raw = (
        "[INST] <<SYS>>\nYou are an analyst.\n<</SYS>>\n\n"
        "Analyze AAPL news for this week. [/INST]"
    )
    cleaned = prep.strip_inst_tags(raw)
    assert "[INST]" not in cleaned
    assert "[/INST]" not in cleaned
    assert "<<SYS>>" not in cleaned
    assert "<</SYS>>" not in cleaned
    assert cleaned == "Analyze AAPL news for this week."


def test_save_and_load_json_roundtrip(tmp_path):
    target = tmp_path / "nested" / "sample.json"
    payload = {"metric": "eval_loss", "values": [1.4, 1.1]}
    save_json(payload, str(target))
    assert load_json(str(target)) == payload


def test_extract_loss_series_and_overfitting_check():
    log_history = [
        {"step": 10, "loss": 2.1, "learning_rate": 2e-4},
        {"step": 20, "loss": 1.6, "learning_rate": 1.5e-4},
        {"step": 25, "eval_loss": 1.5},
        {"step": 30, "loss": 1.2, "learning_rate": 1e-4},
        {"step": 50, "eval_loss": 1.7},
    ]
    series = extract_loss_series(log_history)
    assert len(series["train_loss"]) == 3
    assert len(series["eval_loss"]) == 2
    assert len(series["learning_rate"]) == 3

    warning = detect_overfitting(series["eval_loss"])
    assert warning is not None and "overfitting" in warning.lower()

    healthy = detect_overfitting([(25, 1.5), (50, 1.3)])
    assert healthy is None
