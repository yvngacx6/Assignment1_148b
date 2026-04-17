"""
Plot training and validation loss curves from the training log.
Usage: uv run python eecs148b_hw1/plot_losses.py [--log-path checkpoints/training_log.jsonl]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description="Plot loss curves")
    p.add_argument("--log-path", type=str, default="checkpoints/training_log.jsonl")
    p.add_argument("--output", type=str, default="checkpoints/loss_curves.png")
    args = p.parse_args()

    root = Path(__file__).parent.parent
    log_path = root / args.log_path
    output_path = root / args.output

    train_steps, train_losses = [], []
    val_steps, val_losses, val_perplexities = [], [], []

    with open(log_path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if "train_loss" in entry:
                train_steps.append(entry["step"])
                train_losses.append(entry["train_loss"])
            if "val_loss" in entry:
                val_steps.append(entry["step"])
                val_losses.append(entry["val_loss"])
                val_perplexities.append(entry.get("perplexity", None))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Train and Val Loss
    ax = axes[0]
    ax.plot(train_steps, train_losses, label="Train Loss", alpha=0.7, linewidth=1)
    ax.plot(val_steps, val_losses, label="Val Loss", marker="o", markersize=4, linewidth=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Validation Perplexity
    ax = axes[1]
    if val_perplexities and val_perplexities[0] is not None:
        ax.plot(val_steps, val_perplexities, marker="o", markersize=4, linewidth=2, color="tab:orange")
    ax.set_xlabel("Step")
    ax.set_ylabel("Perplexity")
    ax.set_title("Validation Perplexity")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Loss curves saved to: {output_path}")

    # Print summary
    if val_losses:
        best_idx = val_losses.index(min(val_losses))
        print(f"\nBest val loss: {val_losses[best_idx]:.4f} at step {val_steps[best_idx]}")
        if val_perplexities[best_idx]:
            print(f"Best perplexity: {val_perplexities[best_idx]:.2f}")
    if train_losses:
        print(f"Final train loss: {train_losses[-1]:.4f}")

    plt.show()


if __name__ == "__main__":
    main()
