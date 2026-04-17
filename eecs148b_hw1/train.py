"""
Training script for the Transformer LM on TinyStories.
Usage: uv run python eecs148b_hw1/train.py [OPTIONS]

Section 5.2 of the assignment.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from eecs148b_hw1.model import TransformerLM, cross_entropy, get_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Transformer LM on TinyStories")

    # Data
    p.add_argument("--train-data", type=str, default="tokenized/train_tokens.npy")
    p.add_argument("--val-data", type=str, default="tokenized/valid_tokens.npy")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")

    # Model
    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=2048)

    # Training
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--total-tokens", type=int, default=40_960_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Logging
    p.add_argument("--log-interval", type=int, default=50, help="Log every N steps")
    p.add_argument("--val-interval", type=int, default=200, help="Validate every N steps")
    p.add_argument("--val-batches", type=int, default=50, help="Batches per validation")
    p.add_argument("--save-interval", type=int, default=500, help="Save checkpoint every N steps")

    # Ablations
    p.add_argument("--no-layernorm", action="store_true", help="Ablation: remove all LayerNorms")
    p.add_argument("--no-pos-emb", action="store_true", help="Ablation: remove positional embeddings")

    # Device
    p.add_argument("--device", type=str, default=None, help="Force device (auto-detect if omitted)")

    return p.parse_args()


def get_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_lr(step: int, warmup_steps: int, max_lr: float, total_steps: int) -> float:
    """Linear warmup followed by cosine decay to 0."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_val_loss(
    model: TransformerLM,
    val_data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: torch.device,
    num_batches: int,
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(num_batches):
        x, y = get_batch(val_data, batch_size, context_length, str(device))
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
    model.train()
    return total_loss / num_batches


def main():
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {device}")

    # Compute derived values
    tokens_per_step = args.batch_size * args.context_length
    total_steps = args.total_tokens // tokens_per_step
    print(f"Tokens per step: {tokens_per_step:,}")
    print(f"Total steps: {total_steps:,}")

    # ---- Data (memory-mapped) ----
    root = Path(__file__).parent.parent
    train_data = np.load(root / args.train_data, mmap_mode="r")
    val_data = np.load(root / args.val_data, mmap_mode="r")
    print(f"Train tokens: {len(train_data):,}, Val tokens: {len(val_data):,}")

    # ---- Model ----
    use_ln = not args.no_layernorm
    use_pe = not args.no_pos_emb
    if not use_ln:
        print("ABLATION: LayerNorm disabled")
    if not use_pe:
        print("ABLATION: Positional embeddings disabled (NoPE)")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        use_layernorm=use_ln,
        use_pos_emb=use_pe,
        device=device,
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # ---- Checkpoint directory ----
    ckpt_dir = root / args.checkpoint_dir
    ckpt_dir.mkdir(exist_ok=True)

    # ---- Training log ----
    log_path = ckpt_dir / "training_log.jsonl"
    log_file = open(log_path, "w", encoding="utf-8")

    def log_entry(entry: dict):
        log_file.write(json.dumps(entry) + "\n")
        log_file.flush()

    # ---- Training loop ----
    model.train()
    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(1, total_steps + 1):
        # Learning rate schedule
        lr = get_lr(step, args.warmup_steps, args.lr, total_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Forward
        x, y = get_batch(train_data, args.batch_size, args.context_length, str(device))
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        # ---- Logging ----
        if step % args.log_interval == 0:
            elapsed = time.time() - start_time
            tokens_seen = step * tokens_per_step
            print(
                f"Step {step:>6d}/{total_steps} | "
                f"loss {loss.item():.4f} | "
                f"lr {lr:.2e} | "
                f"tokens {tokens_seen:,} | "
                f"time {elapsed:.0f}s"
            )
            log_entry({
                "step": step,
                "train_loss": loss.item(),
                "lr": lr,
                "tokens_seen": tokens_seen,
                "elapsed_s": elapsed,
            })

        # ---- Validation ----
        if step % args.val_interval == 0:
            val_loss = estimate_val_loss(
                model, val_data, args.batch_size, args.context_length, device, args.val_batches
            )
            elapsed = time.time() - start_time
            perplexity = math.exp(val_loss)
            print(f"  --> Val loss: {val_loss:.4f}, Perplexity: {perplexity:.2f}")
            log_entry({
                "step": step,
                "val_loss": val_loss,
                "perplexity": perplexity,
                "elapsed_s": elapsed,
            })

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
                print(f"  --> New best model saved (val_loss={val_loss:.4f})")

        # ---- Periodic checkpoint ----
        if step % args.save_interval == 0:
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
            }, ckpt_dir / f"checkpoint_step{step}.pt")

    # ---- Final save ----
    torch.save(model.state_dict(), ckpt_dir / "final_model.pt")
    log_file.close()

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.0f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Logs saved to: {log_path}")


if __name__ == "__main__":
    main()
