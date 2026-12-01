---
title: Transformer & Attention Costs
---

[← ML Systems index](index.md)

# Transformer & Attention Costs

> **Core idea.** Almost every systems question about LLMs reduces to counting three things for a transformer: **parameters** (memory), **FLOPs** (compute), and **bytes moved** (bandwidth). Attention is the one part whose cost depends on sequence length, so it drives the long-context story.

Notation: `L` = layers, `d` = hidden size, `h` = query heads, `d_h = d/h` = head dim, `s` = sequence length, `V` = vocab size, `d_ff` = MLP inner size.

---

## 1. One decoder block

```
x ──► RMSNorm ──► Attention (QKV proj → softmax(QKᵀ/√d_h)·V → out proj) ──► + x
  ──► RMSNorm ──► MLP (SwiGLU: down(silu(gate(x)) ⊙ up(x)))                ──► + x
```

Repeat `L` times, then a final norm and the LM head (a `d × V` matmul) to get logits.

| Piece | What to know |
|---|---|
| **Pre-norm + RMSNorm** | Norm before each sublayer is more stable to train than post-norm. RMSNorm drops the mean-centring and the bias, so it is cheaper than LayerNorm. |
| **RoPE** | Rotary position embedding: rotates Q and K by a position-dependent angle so that `q·k` depends on the relative distance. Applied inside attention, with no learned position table. Context extension tricks (position interpolation, YaRN) rescale the angles. |
| **SwiGLU MLP** | Three matrices (gate, up, down) with `d_ff ≈ 8d/3`, which keeps the parameter count near the classic `4d` GELU MLP. |
| **Causal mask** | Token `i` attends only to tokens `≤ i`. That is what makes the KV cache valid. |
| **Scaling by `1/√d_h`** | Keeps the dot products from growing with head dimension, which would saturate the softmax. |

---

## 2. Counting parameters

Per layer (full multi-head attention, SwiGLU MLP):

```
attention  = 4 · d²            (Wq, Wk, Wv, Wo)
MLP        = 3 · d · d_ff      (gate, up, down)
```

The classic shortcut, for a GELU MLP with `d_ff = 4d`: `params per layer ≈ 12 d²`, so `N ≈ 12 · L · d²` (plus embeddings `V·d`, doubled if untied).

**Worked example: Llama-2 7B** (`L=32, d=4096, d_ff=11008, V=32000`):

| Part | Params |
|---|---|
| Attention, 4d² per layer | 67.1M |
| MLP, 3·d·d_ff per layer | 135.3M |
| Per layer total | 202.4M |
| × 32 layers | 6.48B |
| Embedding + LM head, 2·V·d | 0.26B |
| **Total** | **≈ 6.74B** |

Memory for the weights: `N × bytes` (bf16 = 2 B, so ~13.5 GB; int4 ≈ 3.4 GB).

---

## 3. Counting FLOPs

A matmul of `(m × k)·(k × n)` costs `2·m·k·n` FLOPs (one multiply and one add per term).

**Matmul FLOPs per token, forward pass:** about `2N`, since every weight is used once per token. Backward is about 2× the forward, giving the `6N` per token rule for training.

**Attention score FLOPs.** These come on top of the weight matmuls, because `QKᵀ` and `P·V` have no weights:

```
per layer, per token:   QKᵀ: 2·s·d     P·V: 2·s·d     → 4·s·d
per token, all layers:  4·L·s·d          (halve it for causal on average)
```

**When does attention dominate?** Compare `4·s·d` per layer against the weight FLOPs of about `24·d²` per layer (`2 × 12d²`):

```
attention score FLOPs ≈ weight FLOPs   when   s ≈ 6·d
```

For `d = 4096` that is `s ≈ 24K` tokens. Below that, the MLP and projections dominate. Above it, the quadratic term takes over, which is why long context needs FlashAttention and sparse or sliding-window variants.

**Prefill vs decode.**

- **Prefill** of `s` tokens: `≈ 2N·s` for the weights, plus `O(s²)` attention. All matmuls are large, so it is compute-bound.
- **Decode**, one token: `≈ 2N` FLOPs, but it reads all `N` weights and the whole KV cache for that single token, so it is memory-bound. See [LLM Serving](llm-serving.md) for the arithmetic intensity calculation.

---

## 4. Attention variants: shrinking the KV cache

Standard multi-head attention (**MHA**) stores K and V for every head. The cache is the main memory cost at serving time, so the variants cut `kv_heads`:

| Variant | KV heads | KV cache vs MHA | Notes |
|---|---|---|---|
| **MHA** | `h` | 1× | Original. Best quality per head, biggest cache. |
| **MQA** | 1 | `1/h` | All query heads share one K/V. Fastest decode, some quality loss. |
| **GQA** | `g` (e.g. 8 for 64 query heads) | `g/h` | Groups of query heads share a K/V head. Near-MHA quality. The default in Llama 2/3 70B, Mistral. |
| **MLA** (DeepSeek) | Compressed latent | ~5–10× smaller | Caches a low-rank latent vector per token and re-expands it to K/V when needed (with a trick that folds the up-projection into `Wq` and `Wo`). |

KV cache per token: `2 × L × kv_heads × d_h × bytes`. For Llama-3 70B (`L=80, kv_heads=8, d_h=128`, bf16) that is `2·80·8·128·2 = 327,680 B ≈ 320 KB` per token, and 128K of context is ~42 GB for one sequence. A worked table is in [LLM Serving, section 2](llm-serving.md).

---

## 5. Attention is memory-bound too

The naive implementation materialises the `s × s` score matrix in HBM. At `s = 8K`, per head, in fp16, that is 128 MB, read and written several times. The arithmetic is small compared with the traffic, so the kernel is bandwidth-bound. **FlashAttention** tiles Q, K, V into SRAM and uses an online softmax so the matrix never reaches HBM. It is exact, uses `O(s)` memory, and is faster. The recurrence and a step-by-step walkthrough are in [Serving Pipeline, section 5](serving-pipeline.md).

Other ways to handle long context:

- **Sliding-window attention** (Mistral): each token attends to the last `w` tokens. Cost `O(s·w)`, and the KV cache is capped at `w`.
- **Sparse or hybrid layers**: some layers use full attention and others local attention (Gemma, Llama 4 style).
- **Ring attention / context parallelism**: shard the sequence across GPUs and pass K/V blocks around a ring. See [Distributed Training, section 5](distributed-training.md).
- **Linear attention and state-space models** (Mamba): `O(s)` with a fixed-size state, at some quality cost on recall-heavy tasks.

---

## 6. Training activation memory (why attention matters there)

Per layer, the activations saved for backward are about `s·b·d·(34 + 5·a·s/d)` bytes (Korthikanti et al.). The `5·a·s/d` term is the attention matrix, and FlashAttention removes it by recomputing in backward. See [Distributed Training, section 1](distributed-training.md) and the section on activation checkpointing there.

---

## Quick reference

| Quantity | Formula |
|---|---|
| Params per layer (GELU, MHA) | `≈ 12·d²` |
| Params per layer (SwiGLU) | `4d² + 3·d·d_ff` |
| Forward FLOPs per token | `≈ 2N + 4·L·s·d` |
| Training FLOPs per token | `≈ 6N` (+ attention term) |
| Attention ≈ weights when | `s ≈ 6d` |
| KV cache per token | `2·L·kv_heads·d_h·bytes` |

## Likely interview questions

- Count the parameters of a transformer given `L`, `d`, `d_ff`, `V`. Check it against Llama-7B.
- Why is training about `6N` FLOPs per token, and where does the attention term come in?
- At what sequence length does attention overtake the MLP in FLOPs?
- MHA vs MQA vs GQA vs MLA: what does each trade, and why did GQA win?
- Why does the causal mask make a KV cache possible?
- Why is the naive attention kernel memory-bound, and how does FlashAttention fix that?
- How would you extend a model's context from 8K to 128K? What breaks (positions, memory, compute)?

## Reading list

- [CMU ML Systems course (mlsyscourse.org)](https://mlsyscourse.org/schedule): Week 5 (transformers, attention, optimizations)
