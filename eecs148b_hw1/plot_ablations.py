"""
Plot ablation comparison: baseline vs no-LayerNorm vs NoPE.
Usage: uv run python eecs148b_hw1/plot_ablations.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_log(path: Path) -> tuple[list, list, list, list]:
    train_steps, train_losses = [], []
    val_steps, val_losses = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if "train_loss" in entry:
                train_steps.append(entry["step"])
                train_losses.append(entry["train_loss"])
            if "val_loss" in entry:
                val_steps.append(entry["step"])
                val_losses.append(entry["val_loss"])
    return train_steps, train_losses, val_steps, val_losses


def main():
    root = Path(__file__).parent.parent / "checkpoints"

    runs = {
        "Baseline": root / "training_log.jsonl",
        "No LayerNorm": root / "training_log_no_layer.jsonl",
        "NoPE": root / "training_log_nope.jsonl",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, log_path in runs.items():
        if not log_path.exists():
            print(f"Skipping {name} — {log_path} not found")
            continue
        ts, tl, vs, vl = load_log(log_path)
        axes[0].plot(ts, tl, label=name, alpha=0.7, linewidth=1)
        axes[1].plot(vs, vl, label=name, marker="o", markersize=3, linewidth=2)
        if vl:
            print(f"{name}: best val loss = {min(vl):.4f} at step {vs[vl.index(min(vl))]}")

    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].set_title("Validation Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = root / "ablation_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {out}")
    plt.show()


if __name__ == "__main__":
    main()
