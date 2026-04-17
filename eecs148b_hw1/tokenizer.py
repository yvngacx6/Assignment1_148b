from __future__ import annotations

from collections import defaultdict
import regex as re
from typing import Iterable, Iterator

# GPT-2 pre-tokenization pattern (requires the `regex` package for \p{L}, \p{N})
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


# ---------------------------------------------------------------------------
# Helpers for train_bpe
# ---------------------------------------------------------------------------

def _get_pair_counts(
    word_freqs: dict[tuple[int, ...], int],
) -> dict[tuple[int, int], int]:
    """Count how often each adjacent pair of token IDs appears across all
    pre-tokens, weighted by each pre-token's frequency.

    Args:
        word_freqs: Maps each pre-token (tuple of token IDs) to its count.

    Returns:
        Maps each adjacent pair (a, b) to its total weighted count.

    Example:
        word_freqs = {(116, 104, 101): 3, (104, 105): 1}
        -> {(116, 104): 3, (104, 101): 3, (104, 105): 1}
    """
    pair_counts = {}
    for w, f in word_freqs.items():
        for i in range(len(w) - 1):
            current_pair = (w[i], w[i+1])
            pair_counts[current_pair] = pair_counts.get(current_pair, 0) + f
    return pair_counts

def _build_pair_index(
    word_freqs: dict[tuple[int, ...], int],
) -> dict[tuple[int, int], set[tuple[int, ...]]]:
    """Build a reverse index mapping each adjacent pair to the set of
    pre-token words that contain that pair.

    This lets us quickly find which words need updating after a merge,
    without scanning the entire vocabulary.

    Args:
        word_freqs: Maps each pre-token (tuple of token IDs) to its count.

    Returns:
        Maps each pair (a, b) to the set of words containing that pair.
    """
    # TODO: similar loop to _get_pair_counts, but instead of accumulating
    # a count, add the word to a set keyed by the pair.
    pair_to_words = defaultdict(set)
    for w in word_freqs.keys():
        for i in range(len(w) - 1):
            current_pair = (w[i], w[i+1])
            pair_to_words[current_pair].add(w)
    return pair_to_words


def _merge_word(
    word: tuple[int, ...], pair: tuple[int, int], new_id: int
) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair` in `word` with `new_id`.

    Scan left to right; when you see the pair, emit new_id and skip both
    elements. Otherwise emit the current element unchanged.

    Args:
        word:   Tuple of token IDs representing a pre-token.
        pair:   The (left_id, right_id) pair to merge.
        new_id: The ID of the newly created merged token.

    Returns:
        A new tuple with every occurrence of `pair` replaced by `new_id`.

    Example:
        _merge_word((1, 2, 1, 2, 3), (1, 2), 99) -> (99, 99, 3)
    """
    new_word = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i:i+2] == pair:
            new_word.append(new_id)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)

# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer on the text at `input_path`.

    Args:
        input_path:     Path to the training corpus (UTF-8 text file).
        vocab_size:     Target vocabulary size, including the 256 initial byte
                        tokens, all merge tokens, and any special tokens.
        special_tokens: Strings that are never split; added after all merges.

    Returns:
        vocab:  dict mapping token ID (int) -> bytes representation.
        merges: list of (bytes_a, bytes_b) merge pairs in creation order.
    """

    # ------------------------------------------------------------------
    # Step 1: Initialize vocabulary with all 256 single-byte tokens.
    # IDs 0-255 map to bytes([0]) through bytes([255]).
    # ------------------------------------------------------------------
    vocab = {i: bytes([i]) for i in range(256)}

    # Compute how many merge operations to perform.
    # vocab_size = 256 (bytes) + num_merges + len(special_tokens)
    num_merges = vocab_size - 256 - len(special_tokens)

    # ------------------------------------------------------------------
    # Step 2: Read the corpus and pre-tokenize.
    #
    # (a) Read the file as a UTF-8 string.
    # (b) Split on special tokens so no merge crosses a boundary.
    #     Use: re.split("|".join(re.escape(t) for t in special_tokens), text)
    # (c) For each chunk, use re.finditer(PAT, chunk) to get pre-tokens.
    #     Encode each match as UTF-8 bytes, then convert to a tuple of ints.
    #     Count occurrences in `word_freqs: dict[tuple[int,...], int]`.
    # ------------------------------------------------------------------
    # (a)
    with open(input_path, encoding="utf-8") as f:
        text = f.read()

    # (b) 
    if special_tokens:
        splitter = "|".join(re.escape(tok) for tok in special_tokens)
        chunks = re.split(splitter, text)
    else:
        chunks = [text]
    
    # (c) 
    word_freqs: dict[tuple[int, ...], int] = {}
    for chunk in chunks:
        for match in re.finditer(PAT, chunk):
            word = tuple(match.group().encode("utf-8"))
            word_freqs[word] = word_freqs.get(word, 0) + 1

    # ------------------------------------------------------------------
    # Step 3: Build initial pair counts and the reverse index.
    # ------------------------------------------------------------------
    pair_counts = _get_pair_counts(word_freqs)
    pair_to_words = _build_pair_index(word_freqs)

    # ------------------------------------------------------------------
    # Step 4: Merge loop — repeat `num_merges` times.
    #
    # Each iteration:
    #   (a) Find the best pair: highest count; ties broken lexicographically
    #       on the *bytes* values: max(..., key=lambda p: (count, vocab[p[0]], vocab[p[1]]))
    #   (b) Create a new token: new_id = len(vocab),
    #                           new_bytes = vocab[best[0]] + vocab[best[1]]
    #       Add it to vocab and append (vocab[best[0]], vocab[best[1]]) to merges.
    #   (c) For every word in pair_to_words[best_pair]:
    #       - compute new_word = _merge_word(word, best_pair, new_id)
    #       - decrement pair counts for all pairs in `word` (weighted by freq)
    #       - remove `word` from word_freqs and from pair_to_words entries
    #       - add new_word to word_freqs, increment pair counts, update index
    #   (d) Remove best_pair from pair_counts (it no longer exists).
    # ------------------------------------------------------------------
    merges: list[tuple[bytes, bytes]] = []
    
    # training loop
    for _ in range(num_merges):
        # (a)
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], vocab[p[0]], vocab[p[1]]))

        # (b)
        new_id = len(vocab)
        new_bytes = vocab[best_pair[0]] + vocab[best_pair[1]]
        vocab[new_id] = new_bytes
        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

        # (c)
        for word in list(pair_to_words[best_pair]):
            freq = word_freqs[word]
            new_word = _merge_word(word, best_pair, new_id)
            del word_freqs[word]
            for i in range(len(word) - 1):
                pair = (word[i], word[i+1])
                pair_counts[pair] -= freq
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                pair_to_words[pair].discard(word)
                if not pair_to_words[pair]:
                    del pair_to_words[pair]
            word_freqs[new_word] = word_freqs.get(new_word, 0) + freq
            for i in range(len(new_word) - 1):
                pair = (new_word[i], new_word[i+1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                pair_to_words[pair].add(new_word)

        # (d)
        pair_counts.pop(best_pair, None)

    # ------------------------------------------------------------------
    # Step 5: Append special tokens at the end of the vocabulary.
    # ------------------------------------------------------------------
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")

    return vocab, merges


# ---------------------------------------------------------------------------
# Tokenizer class (Section 2.6 — encoding and decoding)
# ---------------------------------------------------------------------------

class Tokenizer:
    """Byte-level BPE tokenizer.

    Args:
        vocab:          Mapping from token ID to bytes.
        merges:         Ordered list of (bytes_a, bytes_b) merge pairs.
        special_tokens: Optional list of special token strings.
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = dict(vocab)
        self.merges = merges
        self.special_tokens: list[str] = special_tokens or []

        # build self.bytes_to_id: dict[bytes, int]
        self.bytes_to_id = {v: k for k, v in self.vocab.items()}

        # check for new special tokens
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self.bytes_to_id:
                new_id = max(self.vocab) + 1
                self.vocab[new_id] = tok_bytes
                self.bytes_to_id[tok_bytes] = new_id

        # lookup merge rank (bytes-based, kept for compatibility)
        self._merge_rank = {m: i for i, m in enumerate(self.merges)}

        # byte value -> token ID lookup (avoids creating bytes objects at encode time)
        self._byte_to_id = [self.bytes_to_id[bytes([b])] for b in range(256)]

        # integer-based merge lookups for fast encoding
        self._id_pair_rank: dict[tuple[int, int], int] = {}
        self._id_pair_result: dict[tuple[int, int], int] = {}
        for rank, (ba, bb) in enumerate(self.merges):
            id_a = self.bytes_to_id[ba]
            id_b = self.bytes_to_id[bb]
            merged_id = self.bytes_to_id[ba + bb]
            self._id_pair_rank[(id_a, id_b)] = rank
            self._id_pair_result[(id_a, id_b)] = merged_id

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """Load a Tokenizer from serialized vocab and merges files.

        You get to decide the file format — just make sure from_files and
        whatever serialization you write in train_bpe are consistent.
        """
        # TODO: read vocab_filepath and merges_filepath, reconstruct the
        # vocab dict and merges list, then return cls(vocab, merges, special_tokens).
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token IDs.

        Steps:
        1. Split `text` on special tokens (so they are never split further).
           Use re.split(f"({splitter})", text) with a capturing group so the
           special tokens themselves are kept as parts.
        2. For parts that ARE a special token, look up their ID directly.
        3. For all other parts, run re.finditer(PAT, part) and call
           _encode_pre_token on each match's UTF-8 bytes.
        """
        
        ids = []
        if self.special_tokens:
            sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
            splitter = "|".join(re.escape(tok) for tok in sorted_tokens)
            parts = re.split(f"({splitter})", text)
        else:
            parts = [text]

        for part in parts:
            if part in self.special_tokens:
                ids.append(self.bytes_to_id[part.encode("utf-8")])
            else:
                for match in re.finditer(PAT, part):
                    ids.extend(self._encode_pre_token(tuple(match.group().encode("utf-8"))))

        return ids

    def _encode_pre_token(self, word: tuple[int, ...]) -> list[int]:
        """Apply BPE merges to a single pre-token (tuple of byte ints).

        Start with each byte as its own token ID (bytes 0-255 map to IDs 0-255).
        Repeatedly find the merge with the lowest rank that applies to any
        adjacent pair, apply it, and repeat until no merge applies.

        Returns a list of token IDs.
        """
        byte_to_id = self._byte_to_id
        ids = [byte_to_id[b] for b in word]
        id_pair_rank = self._id_pair_rank
        id_pair_result = self._id_pair_result
        num_merges = len(self.merges)

        while len(ids) > 1:
            best_rank = num_merges
            best_idx = -1
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = id_pair_rank.get(pair, num_merges)
                if rank < best_rank:
                    best_rank = rank
                    best_idx = i
                    best_pair = pair

            if best_idx == -1:
                break

            ids[best_idx] = id_pair_result[best_pair]
            del ids[best_idx + 1]

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode an iterable of strings, yielding token IDs one at a time."""
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        """Decode a list of token IDs back into a string.

        Look up each ID in self.vocab to get its bytes, concatenate all of
        them, then decode the resulting bytes to a UTF-8 string.
        Use errors='replace' to handle any invalid byte sequences.
        """
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")
