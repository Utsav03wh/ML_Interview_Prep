---
title: Mixture of Experts (MoE)
---

[← ML Systems index](index.md)

# Mixture of Experts (MoE)

> **Core idea.** Replace each dense MLP with many parallel MLPs (**experts**) and a **router** that sends each token to only a few of them. You get the capacity of a huge model at the FLOPs of a small one. The price is memory (all experts must be stored), **all-to-all communication**, and a load-balancing problem.

---

## 1. Architecture

In an MoE transformer only the MLP block changes. Attention stays dense.

```
token x ──► router: scores = softmax(x · W_r)       (one score per expert)
        ──► pick top-k experts (k = 1, 2, or 8)
        ──► output = Σ_{i in top-k} g_i · Expert_i(x)    (g_i = renormalised gate weights)
        (optionally + a shared expert that every token uses)
```

| Model | Total params | Active params / token | Experts | Top-k |
|---|---|---|---|---|
| Mixtral 8×7B | ~47B | ~13B | 8 | 2 |
| DeepSeek-V3 | 671B | 37B | 256 routed + 1 shared | 8 |

**Total vs active parameters** is the number to keep straight:

- **Compute (FLOPs per token) scales with active parameters**: `≈ 2 × N_active`.
- **Memory scales with total parameters**: weights, and for training the full 16 bytes/param of optimizer state on all experts.

Design choices that recur:

- **Fine-grained experts** (DeepSeek): many small experts with a larger top-k, which allows more combinations per token.
- **Shared experts**: one or more always-on experts hold common knowledge, so the routed experts can specialise.
- **Dense first layers**: DeepSeek-V3 keeps the first few layers dense, since routing there is less useful.

---

## 2. Load balancing

If the router sends most tokens to a few experts, those experts' GPUs become stragglers and the rest idle. In training the router can also **collapse**: popular experts get more gradient, improve, and attract more tokens.

| Technique | How it works | Cost |
|---|---|---|
| **Auxiliary balance loss** (Switch Transformer) | Add `α · N · Σᵢ fᵢ · Pᵢ`, where `fᵢ` is the fraction of tokens routed to expert i and `Pᵢ` is the mean router probability for it. It is minimised when both are uniform. | Extra gradient that competes with the language-modelling loss. `α` needs tuning. |
| **Capacity factor + token dropping** | Each expert has a buffer of `C = cf · (tokens / experts)` slots. Overflow tokens skip the expert (they pass through the residual). | Dropped tokens lose computation. Hurts quality, and it makes outputs depend on the rest of the batch. |
| **Aux-loss-free balancing** (DeepSeek-V3) | Add a per-expert bias to the routing scores for top-k selection only, nudged up or down depending on whether the expert is under- or over-loaded. | A small extra mechanism, but no balance-loss gradient. |
| **Router z-loss** | Penalise large router logits, for numerical stability in bf16. | Small. |
| **Expert-choice routing** | Experts choose their top tokens, so load is balanced by construction. | A token may get no experts, and it's awkward for autoregressive decoding. |

---

## 3. Expert parallelism (EP)

With dozens or hundreds of experts, the experts are **sharded across GPUs**: each GPU holds `E / EP` experts. Tokens then have to travel to wherever their expert lives.

```
per MoE layer, forward:
  1. router assigns each token to its top-k experts
  2. all-to-all DISPATCH: send each token's hidden state to the GPU(s) holding its experts
  3. each GPU runs its local experts on the tokens it received
  4. all-to-all COMBINE: send results back and sum with the gate weights
```

- That is **2 all-to-alls per MoE layer in the forward pass** and 2 more in backward.
- Volume per layer per GPU: about `tokens × k × d × bytes`, with most of it crossing GPUs. It is on the critical path unless overlapped with compute.
- All-to-all is **bandwidth-hungry and sensitive to stragglers**: the layer waits for the most loaded expert.
- **Placement:** EP is usually kept inside a node on NVLink where possible. Across nodes it is slower, so systems such as DeepSeek-V3 use **node-limited routing** (each token can go to at most M nodes) to cap cross-node traffic.
- **Overlap:** split the batch into two micro-batches so that one's all-to-all runs during the other's compute. DeepSeek's DualPipe does this inside the pipeline schedule.

### How EP combines with the other parallelisms

| Dimension | Role in an MoE model |
|---|---|
| **DP / FSDP** | Applies to the dense (attention) parameters. Expert parameters are sharded by EP and are replicated or sharded across the remaining data-parallel group. |
| **TP** | Can split each expert's matmuls, or the attention. Fine-grained experts are small, so TP is less attractive for them. |
| **PP** | Layers across stages, as usual. |
| **EP** | Experts across GPUs, with all-to-all. |

See [Distributed Training, section 7](distributed-training.md) for how the dimensions fit together.

---

## 4. MoE in training vs serving

**Training.**

- FLOPs per token are low (active params), but **memory is high**: 16 bytes × total params. A 671B model needs ~10.7 TB of model state, so it must be sharded across many GPUs.
- MFU is usually lower than for a dense model because of all-to-all time and imbalance.
- Gradients for experts that received few tokens are noisy, and token dropping can add variance.

**Serving.**

- Decode is memory-bandwidth-bound. In a dense model each step reads all weights once. For an MoE at a **small batch**, only the selected experts are read, which is a real saving. At a **large batch**, nearly every expert is activated by some token, so each step loads almost **all** the weights. Serving MoEs efficiently therefore needs large batches, which in turn needs expert parallelism across many GPUs (DeepSeek runs "wide EP" over dozens of GPUs).
- You must hold all the expert weights in memory even though only a few are used per token, so the cost per token is dominated by the memory for total params.
- Load imbalance shows up as tail latency. Some systems replicate hot experts (expert load balancers, EPLB).
- Quantization (FP8/INT4) matters even more, since the weights are so large.

---

## 5. Trade-offs at a glance

| | Dense | MoE |
|---|---|---|
| FLOPs per token | `2N` | `2·N_active` (much lower) |
| Memory | `N` | `N_total` (much higher) |
| Quality at fixed FLOPs | Baseline | Better, because of more parameters |
| Communication | TP/DP collectives | + all-to-all |
| Serving at small batch | Simple | Awkward: memory-heavy, low utilisation |
| Failure modes | | Router collapse, imbalance, token dropping |

## Reading list

- [CMU ML Systems course (mlsyscourse.org)](https://mlsyscourse.org/schedule): Week 11 (mixture of experts)
- Shazeer et al. 2017 (sparsely-gated MoE), GShard, Switch Transformer
- Mixtral of Experts, DeepSeekMoE, DeepSeek-V3 technical report (aux-loss-free balancing, node-limited routing, DualPipe)
- DeepEP and DeepSeek's inference-system write-up (wide expert parallelism)
- Megatron-Core MoE docs

## Likely interview questions

- Why does an MoE with 47B total parameters run at the speed of a ~13B dense model, but need the memory of a 47B one?
- Walk through the forward pass of an MoE layer under expert parallelism. Where are the all-to-alls?
- What goes wrong if the router sends all tokens to a few experts? Name three ways to prevent it.
- Why is serving an MoE at batch size 1 inefficient, and at batch size 512 efficient?
- How would you place TP, EP, PP and DP for a 600B MoE on 1,024 GPUs?
- What is token dropping, and what are its downsides?
