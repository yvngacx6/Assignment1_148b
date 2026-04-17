"""
Train a BPE tokenizer on TinyStories and serialize the results to disk.
Usage: uv run python eecs148b_hw1/train_tinystories_bpe.py
"""
import json
import time
from pathlib import Path

from eecs148b_hw1.tokenizer import train_bpe

# Paths are relative to the project root (hw1/), so go up one level
DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent.parent / "bpe_output"
OUT_DIR.mkdir(exist_ok=True)

TRAIN_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"
VOCAB_SIZE = 10_000
SPECIAL_TOKENS = ["<|endoftext|>"]

print(f"Training BPE tokenizer on {TRAIN_PATH} ...")
print(f"  vocab_size={VOCAB_SIZE}, special_tokens={SPECIAL_TOKENS}")

start = time.time()
vocab, merges = train_bpe(TRAIN_PATH, VOCAB_SIZE, SPECIAL_TOKENS)
elapsed = time.time() - start
print(f"Training complete in {elapsed:.1f}s")

# ------------------------------------------------------------------
# Serialize vocab: JSON mapping str(id) -> list of byte values
# (bytes objects are not JSON-serializable directly)
# ------------------------------------------------------------------
vocab_path = OUT_DIR / "vocab.json"
vocab_serializable = {str(k): list(v) for k, v in vocab.items()}
with open(vocab_path, "w", encoding="utf-8") as f:
    json.dump(vocab_serializable, f)
print(f"Vocab saved to {vocab_path}")

# ------------------------------------------------------------------
# Serialize merges: one merge per line, two space-separated tokens
# represented as comma-joined byte values
# e.g.  "116,104 101"  means (b'th', b'e')
# ------------------------------------------------------------------
merges_path = OUT_DIR / "merges.txt"
with open(merges_path, "w", encoding="utf-8") as f:
    for a, b in merges:
        a_str = ",".join(str(x) for x in a)
        b_str = ",".join(str(x) for x in b)
        f.write(f"{a_str} {b_str}\n")
print(f"Merges saved to {merges_path}")

# ------------------------------------------------------------------
# Find and report the longest token
# ------------------------------------------------------------------
longest_id, longest_bytes = max(vocab.items(), key=lambda kv: len(kv[1]))
print(f"\nLongest token: ID={longest_id}, length={len(longest_bytes)} bytes")
print(f"  bytes repr : {longest_bytes}")
try:
    print(f"  decoded    : {longest_bytes.decode('utf-8')!r}")
except UnicodeDecodeError:
    print(f"  decoded    : (not valid UTF-8)")
