from __future__ import annotations

import math

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# 3.1.2  Linear Module
# ---------------------------------------------------------------------------

class Linear(nn.Module):
    """Linear transformation y = Wx (no bias), following the assignment spec.

    Weight is stored as shape (out_features, in_features) and initialized with
    truncated normal: mean=0, std=sqrt(2 / (in + out)), clipped at ±3σ.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        lin_std = math.sqrt(2/(in_features + out_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        torch.nn.init.trunc_normal_(self.weight, mean=0, std=lin_std, a=-3*lin_std, b=3*lin_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

# ---------------------------------------------------------------------------
# 3.1.3  Embedding Module
# ---------------------------------------------------------------------------

class Embedding(nn.Module):
    """Embedding lookup table: maps integer token IDs to dense vectors.

    Weight has shape (num_embeddings, embedding_dim) and is initialized with
    truncated normal: mean=0, std=1, clipped at [-3, 3].
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        emb_std = 1
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        torch.nn.init.trunc_normal_(self.weight, mean=0, std=emb_std, a=-3*emb_std, b=3*emb_std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


# ---------------------------------------------------------------------------
# 3.2.1  Layer Normalization
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """Layer Normalization with learnable affine parameters (Eq. 2 in handout).

    Normalizes over the last dimension (d_model), then applies learned
    scale (weight) and shift (bias).  Input is upcast to float32 for
    numerical stability, then cast back to the original dtype.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        mu = x.mean(dim=-1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
        norm_x = (x - mu) / torch.sqrt(var + self.eps)
        result = self.weight * norm_x + self.bias
        return result.to(in_dtype)


# ---------------------------------------------------------------------------
# 3.2.2  Position-Wise Feed-Forward Network
# ---------------------------------------------------------------------------

class FFN(nn.Module):
    """Two-layer feed-forward network with ReLU: FFN(x) = W2(ReLU(W1·x)).

    Uses the custom Linear class (no bias). d_ff is typically 4 * d_model.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.fc1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.fc2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        hidden = torch.clamp(hidden, min=0)
        return self.fc2(hidden)


# ---------------------------------------------------------------------------
# 3.2.3  Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional embeddings (Eq. 5 in handout).

    Precomputes a (max_seq_len, d_model) table of PE values and stores it
    as a non-persistent buffer.  Forward indexes into this table.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        positions = torch.arange(max_seq_len)
        dim_indices = torch.arange(0, d_model, 2)
        freq = torch.exp(-dim_indices * (math.log(10000.0) / d_model))
        angles = positions.unsqueeze(1) * freq.unsqueeze(0)
        pe = torch.zeros(max_seq_len, d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, token_positions: torch.Tensor) -> torch.Tensor:
        return self.pe[token_positions]


# ---------------------------------------------------------------------------
# 3.2.4  Softmax (numerically stable)
# ---------------------------------------------------------------------------

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Numerically stable softmax along the given dimension.

    softmax(x)_i = exp(x_i) / sum_j exp(x_j)

    To avoid overflow, subtract the max along `dim` before exponentiating:
        x_stable = x - x.max(dim=dim, keepdim=True).values
        exp_x = torch.exp(x_stable)
        return exp_x / exp_x.sum(dim=dim, keepdim=True)
    """
    x_stable = x - x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x_stable)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


# ---------------------------------------------------------------------------
# 3.2.4  Scaled Dot-Product Attention
# ---------------------------------------------------------------------------

def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention (Eq. 7 in handout).

    Args:
        Q: (..., queries, d_k)
        K: (..., keys, d_k)
        V: (..., values, d_v)
        mask: (..., queries, keys) boolean — True = attend, False = ignore.

    Returns:
        (..., queries, d_v)
    """
    d_k = Q.shape[-1]
    raw_scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        raw_scores = raw_scores.masked_fill(~mask, float('-inf'))
    attn_weights = softmax(raw_scores, dim=-1)
    return attn_weights @ V


# ---------------------------------------------------------------------------
# 3.2.5  Causal Multi-Head Self-Attention
# ---------------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention (Section 3.2.5 of handout).

    Uses batched projections: one Linear each for Q, K, V, plus an output
    projection.  Applies a causal mask so token i attends only to j <= i.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        # get our full q, k, v tensors
        Q, K, V = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # reshape and transpose to get the heads in the first dimension
        # we split the the matrix as follows: get matrix from X @ W -> Q [batch, seq_len, d_model]
        # then split into heads [batch, seq_len, num_heads, d_k] and transpose to [batch, num_heads, seq_len, d_k]
        # think tensors stacked on top of each other where vertical is seq_len and horizontal is d_k
        # then the layers of the same shape are heads and each set of these layers are the batches
        Q = Q.reshape(Q.shape[0], Q.shape[1], self.num_heads, self.d_k).transpose(1, 2)
        K = K.reshape(K.shape[0], K.shape[1], self.num_heads, self.d_k).transpose(1, 2)
        V = V.reshape(V.shape[0], V.shape[1], self.num_heads, self.d_k).transpose(1, 2)

        # build the causal mask: (seq_len, seq_len), True where j <= i
        seq_len = Q.shape[2]
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()

        # scaled dot product attention
        attn_out = scaled_dot_product_attention(Q, K, V, mask)

        # transpose back: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, num_heads, d_k) -> (batch, seq_len, d_model)
        batch = attn_out.shape[0]
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, self.d_model)

        # apply the output projection
        return self.output_proj(attn_out)


# ---------------------------------------------------------------------------
# 3.3  Transformer Block (pre-norm)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-norm Transformer block.

    Sub-layer 1: y = x + MultiHeadSelfAttention(LayerNorm(x))
    Sub-layer 2: y = x + FFN(LayerNorm(x))
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        use_layernorm: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.ln1 = LayerNorm(d_model, device=device, dtype=dtype) if use_layernorm else nn.Identity()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, device=device, dtype=dtype)
        self.ln2 = LayerNorm(d_model, device=device, dtype=dtype) if use_layernorm else nn.Identity()
        self.ffn = FFN(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# 3.3  Full Transformer Language Model
# ---------------------------------------------------------------------------

class TransformerLM(nn.Module):
    """Transformer language model: embed + positional encoding + blocks + LM head.

    Architecture:
        1. Token embedding (Embedding)
        2. Add sinusoidal positional embeddings
        3. num_layers TransformerBlocks
        4. Final LayerNorm
        5. LM head (Linear: d_model -> vocab_size) producing logits
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        use_layernorm: bool = True,
        use_pos_emb: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.use_pos_emb = use_pos_emb
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        if use_pos_emb:
            self.position_encoding = SinusoidalPositionalEncoding(d_model, context_length, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, use_layernorm=use_layernorm, device=device, dtype=dtype)
            for _ in range(num_layers)
        ])
        self.ln_final = LayerNorm(d_model, device=device, dtype=dtype) if use_layernorm else nn.Identity()
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(token_ids)
        if self.use_pos_emb:
            positions = torch.arange(token_ids.shape[-1], device=token_ids.device)
            x = x + self.position_encoding(positions)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        return self.lm_head(x)


# ---------------------------------------------------------------------------
# 4.1  Cross-Entropy Loss
# ---------------------------------------------------------------------------

def cross_entropy(
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Numerically stable cross-entropy loss, averaged over the batch.

    Args:
        inputs:  (batch_size, vocab_size) — unnormalized logits
        targets: (batch_size,) — integer class indices

    Returns:
        Scalar tensor — mean cross-entropy loss.

    The naive formula is:
        loss_i = -log(softmax(inputs_i)[targets_i])
               = -log(exp(inputs_i[targets_i]) / sum_j exp(inputs_i[j]))

    For stability, subtract the max and cancel log/exp:
        m = max_j(inputs_i[j])
        loss_i = -(inputs_i[targets_i] - m) + log(sum_j exp(inputs_i[j] - m))

    This is called the "log-sum-exp trick".
    """
    m = inputs.max(dim=-1, keepdim=True).values
    shifted = inputs - m
    target_logits = shifted[torch.arange(inputs.shape[0]), targets]
    lse = torch.log(torch.exp(shifted).sum(dim=-1))
    losses = -target_logits + lse
    return losses.mean()


# ---------------------------------------------------------------------------
# 5.1  Data Loading
# ---------------------------------------------------------------------------

def get_batch(
    dataset: "np.ndarray",
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of (input, target) pairs for language modeling.

    Args:
        dataset:        1D numpy array of integer token IDs.
        batch_size:     Number of sequences in the batch.
        context_length: Length of each input sequence.
        device:         PyTorch device string (e.g., 'cpu' or 'cuda:0').

    Returns:
        (x, y) where both are LongTensors of shape (batch_size, context_length).
        y is x shifted right by 1 (next-token targets).
    """
    max_start = len(dataset) - context_length
    start_indices = np.random.randint(0, max_start, size=(batch_size,))
    x = torch.stack([torch.from_numpy(dataset[i:i + context_length].copy()) for i in start_indices]).long().to(device)
    y = torch.stack([torch.from_numpy(dataset[i + 1:i + 1 + context_length].copy()) for i in start_indices]).long().to(device)
    return x, y


# ---------------------------------------------------------------------------
# 6.  Text Generation / Decoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(
    model: TransformerLM,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    context_length: int = 256,
) -> list[int]:
    """Generate a token sequence from a trained Transformer LM.

    Args:
        model:          Trained TransformerLM (already on the correct device).
        prompt_ids:     List of integer token IDs for the prompt.
        max_new_tokens: Maximum number of tokens to generate.
        temperature:    Softmax temperature (τ).  Lower = more deterministic,
                        higher = more random.  τ→0 gives greedy decoding.
        top_p:          Nucleus sampling threshold. 1.0 = no filtering (sample
                        from full distribution). Smaller = only sample from the
                        top tokens whose cumulative probability >= top_p.
        eos_token_id:   If not None, stop generating when this token is produced.
        context_length: Maximum context window the model supports.

    Returns:
        List of token IDs: the prompt followed by the generated tokens.
    """
    device = next(model.parameters()).device
    generated = list(prompt_ids)
    model.eval()

    for _ in range(max_new_tokens):
        # Truncate to the model's context window if needed
        input_ids = generated[-context_length:]
        x = torch.tensor([input_ids], dtype=torch.long, device=device)

        # Forward pass — logits shape: (1, seq_len, vocab_size)
        logits = model(x)

        # Take logits for the last position: (vocab_size,)
        next_logits = logits[0, -1, :]

        if temperature < 1e-8:
            next_id = next_logits.argmax().item()
            generated.append(next_id)
            if eos_token_id is not None and next_id == eos_token_id:
                break
            continue
        scaled_logits = next_logits / temperature
        probs = softmax(scaled_logits, dim=-1)

        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative_probs - sorted_probs >= top_p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum()
        next_id = torch.multinomial(sorted_probs, num_samples=1)
        next_id = sorted_indices[next_id].item()
        
        generated.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break

    return generated