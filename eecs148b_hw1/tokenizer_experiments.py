"""
Section 2.7 Tokenizer Experiments.
Usage: uv run python eecs148b_hw1/tokenizer_experiments.py

(a) Sample 10 documents, encode them, report compression ratio.
(b) Encode full train + validation sets and save as uint16 numpy arrays.
"""
import json
import time
from pathlib import Path

import numpy as np

from eecs148b_hw1.tokenizer import Tokenizer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
BPE_DIR = ROOT / "bpe_output"
OUT_DIR = ROOT / "tokenized"
OUT_DIR.mkdir(exist_ok=True)

TRAIN_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"
VALID_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"
VOCAB_PATH = BPE_DIR / "vocab.json"
MERGES_PATH = BPE_DIR / "merges.txt"

SPECIAL_TOKENS = ["<|endoftext|>"]
DOCUMENT_SEPARATOR = "<|endoftext|>"

# ---------------------------------------------------------------------------
# Load the tokenizer from the serialized vocab + merges
# ---------------------------------------------------------------------------
print("Loading tokenizer...")
with open(VOCAB_PATH, encoding="utf-8") as f:
    vocab_raw = json.load(f)
vocab: dict[int, bytes] = {int(k): bytes(v) for k, v in vocab_raw.items()}

merges: list[tuple[bytes, bytes]] = []
with open(MERGES_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.rstrip()
        if not line:
            continue
        a_str, b_str = line.split(" ", 1)
        a = bytes(int(x) for x in a_str.split(","))
        b = bytes(int(x) for x in b_str.split(","))
        merges.append((a, b))

tokenizer = Tokenizer(vocab, merges, SPECIAL_TOKENS)
print(f"  Vocab size: {len(tokenizer.vocab)}, Merges: {len(tokenizer.merges)}")

# ---------------------------------------------------------------------------
# (a) Sample 10 documents and compute compression ratio
# ---------------------------------------------------------------------------
print("\n--- Part (a): Compression ratio on 10 sampled documents ---")

with open(TRAIN_PATH, encoding="utf-8") as f:
    full_text = f.read()

# Documents are separated by <|endoftext|>
documents = full_text.split(DOCUMENT_SEPARATOR)
# Drop empty strings from leading/trailing separators
documents = [d for d in documents if d.strip()]

# Sample every N-th document to spread across the dataset
step = max(1, len(documents) // 10)
sampled = documents[::step][:10]
print(f"  Total documents: {len(documents)}, sampled 10 spread evenly")

total_bytes = 0
total_tokens = 0
for i, doc in enumerate(sampled):
    doc_bytes = len(doc.encode("utf-8"))
    ids = tokenizer.encode(doc)
    doc_tokens = len(ids)
    ratio = doc_bytes / doc_tokens if doc_tokens > 0 else 0
    print(f"  Doc {i+1:2d}: {doc_bytes:6d} bytes, {doc_tokens:5d} tokens, ratio={ratio:.2f}")
    total_bytes += doc_bytes
    total_tokens += doc_tokens

overall_ratio = total_bytes / total_tokens if total_tokens > 0 else 0
print(f"\n  Overall compression ratio: {overall_ratio:.3f} bytes/token")

# ---------------------------------------------------------------------------
# (b) Encode full train + validation sets as uint16 numpy arrays
# ---------------------------------------------------------------------------
print("\n--- Part (b): Encoding full datasets as uint16 numpy arrays ---")

for split, path, out_name in [
    ("train", TRAIN_PATH, "train_tokens.npy"),
    ("valid", VALID_PATH, "valid_tokens.npy"),
]:
    print(f"\n  Encoding {split} set from {path.name} ...")
    start = time.time()

    all_ids: list[int] = []
    lines_processed = 0

    with open(path, encoding="utf-8") as f:
        for token_id in tokenizer.encode_iterable(f):
            all_ids.append(token_id)
            if len(all_ids) % 1_000_000 == 0:
                elapsed_so_far = time.time() - start
                print(f"    {len(all_ids)/1e6:.1f}M tokens — {elapsed_so_far:.0f}s elapsed",
                      end="\r")

    print()
    arr = np.array(all_ids, dtype=np.uint16)
    out_path = OUT_DIR / out_name
    np.save(out_path, arr)

    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Total tokens : {len(arr):,}")
    print(f"  Max token ID : {arr.max()} (vocab size: {len(tokenizer.vocab)})")
    print(f"  Saved to     : {out_path}")

print("\nAll done.")
