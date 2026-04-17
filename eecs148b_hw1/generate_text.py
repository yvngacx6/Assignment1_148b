"""
Generate text from a trained Transformer LM checkpoint.
Usage: uv run python eecs148b_hw1/generate_text.py [OPTIONS]

Section 6 of the assignment.
"""
import argparse
import json
from pathlib import Path

import torch

from eecs148b_hw1.model import TransformerLM, generate
from eecs148b_hw1.tokenizer import Tokenizer


def load_tokenizer(bpe_dir: Path, special_tokens: list[str]) -> Tokenizer:
    with open(bpe_dir / "vocab.json", encoding="utf-8") as f:
        vocab_raw = json.load(f)
    vocab = {int(k): bytes(v) for k, v in vocab_raw.items()}

    merges = []
    with open(bpe_dir / "merges.txt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            a_str, b_str = line.split(" ", 1)
            a = bytes(int(x) for x in a_str.split(","))
            b = bytes(int(x) for x in b_str.split(","))
            merges.append((a, b))

    return Tokenizer(vocab, merges, special_tokens)


def main():
    p = argparse.ArgumentParser(description="Generate text from trained LM")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    p.add_argument("--bpe-dir", type=str, default="bpe_output")
    p.add_argument("--prompt", type=str, default="Once upon a time")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)

    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    root = Path(__file__).parent.parent

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load tokenizer
    tokenizer = load_tokenizer(root / args.bpe_dir, ["<|endoftext|>"])
    eos_id = tokenizer.bytes_to_id["<|endoftext|>".encode("utf-8")]
    print(f"Tokenizer loaded (vocab size: {len(tokenizer.vocab)})")

    # Load model
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        device=device,
    )
    state_dict = torch.load(root / args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print(f"Model loaded from {args.checkpoint}")

    # Encode prompt
    prompt_ids = tokenizer.encode(args.prompt)
    print(f"\nPrompt: {args.prompt!r}")
    print(f"Prompt tokens: {prompt_ids}")
    print(f"Temperature: {args.temperature}, Top-p: {args.top_p}")
    print("-" * 60)

    # Generate
    output_ids = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=eos_id,
        context_length=args.context_length,
    )

    # Decode and print
    output_text = tokenizer.decode(output_ids)
    print(output_text)
    print("-" * 60)
    print(f"Generated {len(output_ids) - len(prompt_ids)} new tokens")


if __name__ == "__main__":
    main()
