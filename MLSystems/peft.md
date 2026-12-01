---
title: Parameter-Efficient Fine-Tuning (LoRA & QLoRA)
---

[← ML Systems index](index.md)

# Parameter-Efficient Fine-Tuning (LoRA & QLoRA)

> **Core idea.** Full fine-tuning needs gradients and Adam state for every parameter (~16 bytes/param). PEFT freezes the base model and trains a **tiny set of extra parameters**, so the optimizer state shrinks by orders of magnitude and a 7B–70B model fits on one or a few GPUs.

---

## 1. Why full fine-tuning is expensive

Mixed-precision Adam holds about 16 bytes per parameter ([Distributed Training, section 1](distributed-training.md)).

| Model | Full fine-tune state | Weights only (bf16) |
|---|---|---|
| 7B | ~112 GB | 14 GB |
| 13B | ~208 GB | 26 GB |
| 70B | ~1.1 TB | 140 GB |

On top of that you need activations, and you store a full copy of the model for every task you fine-tune.

---

## 2. LoRA (Low-Rank Adaptation)

For a frozen weight `W ∈ ℝ^{d_out × d_in}`, learn a low-rank update:

```
W' = W + (α / r) · B · A         A ∈ ℝ^{r × d_in},  B ∈ ℝ^{d_out × r},  r ≪ min(d_in, d_out)
y  = W·x + (α / r) · B·(A·x)
```

- **Init:** `A` random (Gaussian or Kaiming), `B = 0`. So `ΔW = 0` at the start and training begins exactly at the base model.
- **Trainable parameters** per adapted matrix: `r · (d_in + d_out)` instead of `d_in · d_out`.
- **Scaling `α/r`**: a constant that keeps the update's magnitude stable when you change `r`. A common setting is `α = 2r` or `α = r`.
- **Where to apply it:** originally just `Wq` and `Wv`. Today it is usually applied to **all linear layers** (attention projections and MLP), which gives better quality for the same rank.
- **Rank:** `r = 8–64` is typical. Higher ranks help on harder tasks that need more new capability.

**Worked example (Llama-2 7B, `d = 4096`, `r = 16`, adapting `Wq, Wk, Wv, Wo` in all 32 layers):**

```
per matrix: 16 · (4096 + 4096) = 131,072
per layer:  4 × 131,072        = 524,288
× 32 layers                    ≈ 16.8M trainable parameters   (~0.25% of 6.7B)
```

### Memory with LoRA

| Item | Full FT (7B) | LoRA (7B) |
|---|---|---|
| Base weights | 14 GB (bf16) | 14 GB (frozen) |
| Gradients | 14 GB | ~0.03 GB (adapters only) |
| Optimizer state | 84 GB | ~0.2 GB |
| Activations | Same | **Same** |

Total drops from ~112 GB+ to ~14 GB plus activations. Activations don't shrink, because the backward pass still has to propagate gradients **through** the frozen layers to reach the adapters. Use activation checkpointing and FlashAttention to control them.

### Inference and serving

- **Merge:** `W ← W + (α/r)·B·A`. The merged model has the original shape and zero extra latency.
- **Keep unmerged** to serve many adapters over one shared base. **S-LoRA** and vLLM's multi-LoRA batch requests that use different adapters in the same step, running the base matmul once and a small per-request low-rank matmul on top. One base model in memory serves hundreds of fine-tunes.
- Adapters are small (tens of MB), which makes storing, swapping, and versioning per-customer models cheap.

---

## 3. QLoRA

QLoRA fine-tunes LoRA adapters on top of a **4-bit quantized base model**:

- **NF4 (NormalFloat4)**: a 4-bit data type whose levels are quantiles of a normal distribution, a good fit for the roughly Gaussian weight distribution.
- **Double quantization**: quantize the per-block quantization constants too, saving ~0.4 bits per parameter.
- **Paged optimizers**: use unified memory to page optimizer state to CPU RAM during memory spikes instead of crashing with OOM.
- **Compute:** weights are dequantized to bf16 on the fly for each matmul. Gradients flow through the dequantized weights into the bf16 LoRA adapters.

Result: a 7B model's base weights take ~3.5 GB, and a **65B/70B model can be fine-tuned on a single 48 GB GPU**. It is slower than plain LoRA because of the dequantization, and quality is close to 16-bit LoRA.

---

## 4. Other PEFT methods

| Method | Idea | Note |
|---|---|---|
| **Adapters** (Houlsby) | Small bottleneck MLPs inserted into each layer | Adds inference latency, since they can't be merged. |
| **Prefix / prompt tuning** | Learn a few virtual-token embeddings (or per-layer K/V prefixes) | Tiny, but it uses up context and is often weaker. |
| **IA³** | Learn per-channel scaling vectors for K, V and the MLP activations | Even fewer parameters than LoRA. |
| **DoRA** | Split the weight into magnitude and direction, then apply LoRA to the direction | Slightly better quality than LoRA at the same rank. |
| **BitFit** | Train only bias terms | Very small and rarely competitive. |

---

## 5. When to use which

| Situation | Choice |
|---|---|
| Lots of data, large compute budget, need maximum quality (continued pre-training, new domain) | Full fine-tuning (FSDP/ZeRO) |
| Style, format or task adaptation, limited GPUs | LoRA |
| A big model on a small GPU | QLoRA |
| Many customers or tasks on one base | LoRA adapters with multi-LoRA serving |

**Limits.** LoRA learns less and forgets less than full fine-tuning. It is great for steering behaviour and teaching formats, and less effective at injecting large amounts of new knowledge. In RL post-training LoRA also works well, since the policy update is small, and it simplifies weight sync because only the adapter needs to be sent ([RL Post-Training](rl-post-training.md)).

## Reading list

- [CMU ML Systems course (mlsyscourse.org)](https://mlsyscourse.org/schedule): Week 10 (PEFT / LLM fine-tuning)
- Hu et al. 2021, *LoRA: Low-Rank Adaptation of Large Language Models*
- Dettmers et al. 2023, *QLoRA*
- Biderman et al. 2024, *LoRA Learns Less and Forgets Less*
- S-LoRA (serving thousands of adapters) and the Hugging Face PEFT docs

## Likely interview questions

- How much memory does it take to fine-tune a 7B model fully vs with LoRA vs with QLoRA?
- Why is B initialised to zero? What would go wrong if both A and B were random?
- Does LoRA reduce activation memory? Why or why not?
- How would you serve 1,000 customer-specific fine-tunes of one base model?
- What are the quality limits of LoRA, and when would you choose full fine-tuning?
- What does QLoRA add to LoRA, and where does the dequantization cost go?
