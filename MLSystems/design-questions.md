---
title: Worked Design Questions
---

[← ML Systems index](index.md)

# Worked Design Questions

Two full interview-style questions with model answers. Each follows the same shape: **clarify → back-of-envelope → architecture → deep dives → monitoring → follow-ups**. The concepts behind them are in [RL Post-Training](rl-post-training.md), [LLM Serving](llm-serving.md), [Distributed Training](distributed-training.md) and [Metrics](metrics.md).

- [Q1. RL training system for a reasoning model (GRPO)](#q1-design-the-rl-training-system-for-a-reasoning-model-grpo)
- [Q2. Serving a 70B chat assistant at 1,000 req/s](#q2-design-the-serving-system-for-a-70b-chat-assistant)

> **How the two connect.** The rollout workers in Q1 are the same kind of engine as the model servers in Q2. In RL they are tuned for throughput with no latency SLO, so they can run very large batches. In chat serving they are tuned for goodput under TTFT and TPOT SLOs. Being able to explain how one engine is tuned differently for the two workloads is a strong signal in either interview.

---

# Q1. Design the RL training system for a reasoning model (GRPO)

> **The question.** A 32B dense base model has already been SFT'd on reasoning traces. Improve its math and coding reasoning with RL using GRPO on verifiable rewards. Responses go up to 32k tokens. You have 256 H100s. Design the system end to end, say where the bottlenecks are, and how you would handle them.

**What the interviewer wants:** you know GRPO well enough to know what the system must do, you identify that **rollout generation, not the gradient step, is the defining systems problem**, you put numbers on it, and you reason about trade-offs instead of listing components.

## 1.1 Clarify and state assumptions (~2 min)

| Question | Assumption |
|---|---|
| Reward type? | Purely verifiable (math answer match, unit tests). A learned reward model may come later. |
| Batch shape? | 512 prompts per step, group size `G = 16`, so **8,192 rollouts per step**. |
| Response length? | Mean ~8k tokens, heavy tail out to 32k. |
| Objective? | Maximise eval improvement per GPU-hour, with stable and reproducible training. |

## 1.2 What GRPO requires from the system

For each prompt, sample `G` responses from the current policy and score them. Advantage is group-relative, then a PPO-style clipped token-level objective is applied:

```
A_i = (r_i − mean(r)) / std(r)
```

| Property | System implication |
|---|---|
| **No critic** | No value network to store, train or run. Saves a whole model's memory and compute. This is why GRPO is popular at large scale. |
| **Groups are the unit of work** | Advantages need all `G` rewards for a prompt, so the slowest response gates its group. |
| **Uniform groups are wasted** | If all 16 are right or all are wrong, every advantage is 0 and the gradient is 0. Filter them out (DAPO-style dynamic sampling), which means **over-generating**. |
| **Up to three sets of log-probs per token** | Current policy (trainable), old/behaviour policy (for the ratio), reference policy (for KL). Many recipes drop KL, which removes the reference model entirely. |

## 1.3 Back-of-envelope: where does the time go?

One step generates about `8,192 × 8k ≈ 65M tokens`.

**Training.** About `6N` FLOPs per token, plus `2N` to recompute old log-probs and `2N` for the reference forward, so roughly `10N`:

```
10 × 32e9 × 65e6 ≈ 2.1e19 FLOPs
at ~400 TFLOP/s effective per H100 (~40% MFU)  →  ≈ 52k GPU-seconds
```

**Rollout.** Decode is memory-bandwidth-bound, and at long context the KV cache dominates. Assume ~1.5k tokens/s per GPU at high batch:

```
65e6 / 1.5e3 ≈ 43k GPU-seconds   (before long-tail effects)
```

**Takeaway.**

- The two phases are the **same order of magnitude**, so naive sequencing leaves about half the cluster idle at any moment.
- The length tail makes effective generation time much longer than the mean suggests.
- On 256 GPUs the ideal step is ~6 minutes. A naive implementation might take 15 or more.
- The numbers are illustrative. What matters is doing the maths out loud and letting it drive the architecture.

## 1.4 Architecture: six components

| Component | Role |
|---|---|
| **Controller** (e.g. Ray) | Owns the step loop, data loading, placement of the other components, and the policy version counter. |
| **Rollout workers** | vLLM or SGLang with TP = 2–4 for a 32B model. Continuous batching and **prefix caching** (all `G` samples share the prompt). |
| **Reward service** | CPU-heavy, horizontally scaled. Math answer extraction and symbolic equivalence, plus code in sandboxed containers with strict timeouts and resource limits. **Async and streaming**: score a response as soon as it finishes. |
| **Experience buffer** | Assembles complete groups, computes advantages, filters zero-variance groups, tags each sample with the policy version that produced it. |
| **Trainer** | FSDP or Megatron, context parallelism for 32k sequences, **sequence packing** (lengths vary hugely, padding would waste most compute), activation checkpointing. Recomputes old log-probs itself instead of trusting the engine's. |
| **Weight sync** | Pushes updated weights from trainer to rollout engines after each step. |

## 1.5 The key decision: colocated vs disaggregated

| | Colocated (hybrid engine, e.g. veRL) | Disaggregated |
|---|---|---|
| Layout | Same GPUs alternate inference and training. Weights are resharded in place from training layout to inference TP layout. KV cache or optimizer state is offloaded in the other phase. | Separate rollout and training pools. Weights broadcast over NCCL (32B in bf16 = 64 GB, seconds over InfiniBand when bucketed and pipelined). |
| Pros | No idle pools, trivial weight sync, fully on-policy. | Can pipeline: rollouts for step `k+1` run while the trainer does step `k`. |
| Cons | Phases are strictly sequential. The long tail idles the whole cluster at the end of every rollout. | Slightly off-policy data. You must balance pool sizes (the estimate above helps). |

**Answer:** start **colocated and synchronous** for a correct, debuggable baseline. Then move to **disaggregated with bounded staleness** (at most one policy version behind), with the clipped ratio and importance weights absorbing the off-policyness. It is typically a large throughput win and is the direction most large systems have taken.

## 1.6 Killing the long tail

The longest few percent of responses can dominate step time.

1. **Over-provision and cut off.** Request more prompts than needed. Once enough complete, non-degenerate groups exist, start training and abort the rest.
2. **Partial rollouts.** Cap tokens generated per iteration. Unfinished responses are saved and resumed next iteration with the newer weights (used in Kimi k1.5). Adds small, bounded staleness.
3. **Length-aware scheduling.** Spread groups evenly across engines so no single engine collects all the long ones. Add an overlong penalty or soft length cap to the reward so the policy isn't rewarded for rambling.

## 1.7 Subtle correctness issue: training–inference mismatch

The inference engine and the trainer compute slightly different probabilities for the same tokens (different kernels, precision, batching, and for MoE, different routing). If you use the engine's log-probs as the "old" policy, the ratio is biased even in a supposedly on-policy setup. This has been a real source of training collapse.

Fixes:

- **Recompute old log-probs in the trainer.**
- Monitor per-token **mismatch** (KL between engine and trainer log-probs) as a first-class metric.
- Apply a **truncated importance-sampling correction** for the remaining gap.

Raising this unprompted is a strong signal of hands-on experience.

## 1.8 Algorithmic knobs that affect the system

| Knob | Why it matters |
|---|---|
| **Token-level loss averaging** (not per-sequence) | Otherwise long responses are under-weighted per token. A DAPO fix. |
| **Asymmetric clipping ("clip-higher")** | Prevents entropy collapse. |
| **Dropping the KL term** | Removes the reference model's memory and compute, at some stability cost. |
| **Group size `G`** | Trades advantage-estimate variance against prompts per step. `G = 8–16` is typical. |

## 1.9 Reliability

- Checkpoint the policy, optimizer, data-loader position, RNG states and **buffered partial rollouts**.
- Rollout and reward tasks are **idempotent and retryable**: a dead worker means requeued work, not a crashed job.
- The sandbox must be truly isolated (no network, CPU and memory limits, timeouts), because the policy will eventually find ways to exploit the grader.
- NaN and loss-spike detection with automatic rollback to the last good checkpoint.

## 1.10 What to monitor

| Learning health | Systems health |
|---|---|
| Mean reward and pass@1 on a held-out eval (fixed decoding settings) | Generation and training tokens/s |
| Response length | Idle time per pool |
| Policy entropy | Step-time breakdown |
| Clip fraction | Reward-service p99 latency |
| KL to reference | Weight-sync time |
| **Fraction of zero-advantage groups** (high means data too easy or too hard: a curriculum signal) | |
| Engine-vs-trainer log-prob mismatch | |

**Reward hacking:** inspect samples by hand. Look for rewards that rise while eval doesn't, or code that special-cases the tests.

## 1.11 Likely follow-ups

| Follow-up | Short answer |
|---|---|
| Scale to a 600B MoE? | Expert parallelism in both trainer and engines. Weight sync becomes a real cost, so use incremental or bucketed transfer. Routing mismatch makes the importance-sampling correction more important. The rollout pool grows much larger relative to training. See [MoE](moe.md). |
| Why GRPO over PPO? | No critic, so roughly half the model memory and compute. A value function is hard to train well for sparse, terminal, verifiable rewards anyway. The trade-off is `G` samples per prompt. |
| How do you choose training data? | A difficulty-filtered prompt pool. Prompts the SFT model solves 0% or 100% of the time give no gradient, so pre-filter by pass rate and refresh as the model improves. |
| Add a learned reward model? | A separate scorer service, batched on GPU. Watch harder for reward hacking and consider mixing with verifiable rewards. |
| How do you know async isn't hurting? | Compare against the synchronous baseline at equal samples (reward and eval curves), then plot against wall-clock to show the speedup. |

**Pacing (45 min):** 5 clarify + GRPO, 5 estimate, 15 architecture and colocated-vs-disaggregated, 10 long tail and mismatch, rest on monitoring and follow-ups.

---

# Q2. Design the serving system for a 70B chat assistant

> **The question.** A chat assistant backed by a 70B dense model. Peak ~1,000 requests/s. Prompts average 2,000 tokens (system prompt plus history), responses average 500 tokens, streamed. SLOs: **p95 TTFT < 1 s** and **p95 TPOT < 50 ms**. Design the serving system for the lowest cost per token. You have H100s.

**What the interviewer wants:** you understand why LLM serving differs from ordinary model serving (autoregressive decoding, the KV cache, the prefill/decode split), you put numbers on it, and you reason about the central trade-off: **bigger batches lower cost but raise latency**.

## 2.1 Clarify and define the metrics (~3 min)

Questions worth asking:

- **Traffic mix.** All interactive chat, or also offline batch and agent traffic? Batch work has no latency SLO and can soak up spare capacity.
- **Length distributions**, not just averages. The tail matters for memory planning.
- **Prefix reuse.** In multi-turn chat each request resends the whole conversation, so most of each prompt has been seen before. This is the most important fact in the design.
- **Model flexibility.** Is quantization acceptable if quality holds? Can easy queries go to a smaller model?
- Priority tiers and availability targets.

| Metric | Definition |
|---|---|
| **TTFT** | Queueing plus prefill. Feels like responsiveness. |
| **TPOT** | Time between streamed tokens. Feels like reading speed. 50 ms is 20 tokens/s, faster than people read. |
| **Goodput** | Throughput counting only requests that met their SLOs. This is what we maximise, since raw throughput can always be raised by blowing the latency budget. |
| **Cost per million tokens** | GPU-hours ÷ tokens served. |

## 2.2 Core idea: two phases with opposite bottlenecks

- **Prefill** processes all 2,000 prompt tokens in parallel in one forward pass. **Compute-bound**, like training.
- **Decode** generates one token per sequence per step, reading all weights and the whole KV cache for a handful of tokens. **Memory-bandwidth-bound**.

Almost every serving technique manages one of these phases or the interference between them.

## 2.3 Back-of-envelope

Assume a Llama-70B-style model: 80 layers, 8 KV heads of dim 128, bf16.

**KV cache per token:**

```
2 (K and V) × 80 × 8 × 128 × 2 bytes ≈ 320 KB
~2,250 tokens of average context ≈ 0.7 GB per request
```

**Prefill load:**

```
1,000 req/s × 2,000 tokens = 2M tokens/s
2P ≈ 1.4e11 FLOPs/token  →  2.8e17 FLOP/s
at ~500 TFLOP/s effective per GPU (~50% of peak)  →  ≈ 560 GPUs
```

With **prefix caching** at a 75% hit rate, only 500k new tokens/s need computing: **~140 GPUs**. That one optimisation saves ~400 GPUs, so call it out first.

**Decode load**, one 8-GPU node, TP = 8:

```
weights:       140 GB / 8 = 17.5 GB per GPU, leaving ~45 GB per GPU (360 GB per node) for KV cache
concurrency:   360 / 0.7 ≈ 500 sequences per node
step time:     ~62 GB read per GPU / 3.35 TB/s ≈ 19 ms     (well inside the 50 ms TPOT budget)
throughput:    500 tokens / 19 ms ≈ 26k tokens/s per node
demand:        500k tokens/s / 26k ≈ 20 nodes ≈ 160 GPUs
```

**Little's Law check:** each response takes `500 × 19 ms ≈ 9.5 s`, so concurrency = `1,000 × 9.5 ≈ 9,500` sequences, `/ 500` per node ≈ 19 nodes. Consistent.

**Total:** roughly **300 GPUs at peak in bf16**. FP8 weights and KV cache roughly double prefill FLOPs and decode capacity, giving **~150–200 GPUs**.

**Cost:** at an assumed $2.50 per GPU-hour, 300 GPUs is $750/hour for 1.8B output tokens/hour, about **$0.40 per million output tokens** (plus prompt work). The exact price doesn't matter. Turning the design into a cost number does.

## 2.4 Architecture

| Component | Role |
|---|---|
| **Gateway** | Auth, per-tenant rate limits and token quotas, request validation (max prompt length, max output tokens), streams responses back. |
| **Router** (most underrated) | Routes on two signals, below. |
| **Model servers** | vLLM, SGLang or TensorRT-LLM on each node. |
| **Tiered KV cache** | Prefixes evicted from GPU spill to CPU DRAM, then SSD. A user returning minutes later reloads the cache instead of recomputing it. Loading is far cheaper than recomputing for long contexts. |
| **Control plane** | Autoscaler, model registry and rollout, monitoring. |

**Router signals:**

1. **Prefix affinity.** Send a conversation's next turn to the replica that already holds its KV cache (hash on conversation ID or match the prompt prefix). Without this the 75% hit rate collapses.
2. **Load.** Queue depth and KV-cache utilisation per replica, not CPU usage or request count. If the affine replica is overloaded, recompute the prefix elsewhere rather than queue.

## 2.5 Deep dives (pick two or three)

### Continuous batching
Static batching waits for the whole batch to finish, so short responses idle until the longest ends. **Iteration-level** batching admits and retires sequences at every decode step, keeping the batch full. The single biggest throughput win over naive serving, often several-fold.

### PagedAttention
Reserving contiguous KV memory per request's maximum length wastes most of it. Allocating KV in fixed-size blocks, like virtual-memory pages, nearly eliminates fragmentation. It also makes **prefix sharing cheap**: requests with the same system prompt point at the same physical blocks, with copy-on-write on divergence.

### Prefill–decode interference
A 2,000-token prefill landing in a batch stalls every decoding sequence on that GPU, causing TPOT spikes.

| Fix | How | Cost |
|---|---|---|
| **Chunked prefill** | Break long prefills into chunks mixed into decode steps, so each step has bounded prefill work. | Simple, one pool. |
| **Disaggregation** | Separate prefill and decode pools, each tuned to its bottleneck, KV transferred over RDMA. | Transfer: `2,000 × 320 KB ≈ 640 MB` per request, ~160 GB/s cluster-wide after prefix caching. Feasible on InfiniBand but a real concern. |

**Choice:** start with chunked prefill. Move to disaggregation when TTFT and TPOT SLOs conflict at scale, since then each pool scales independently.

### Parallelism and replica size
A 70B model in bf16 needs at least TP = 4 to fit with room for KV cache. Larger TP lowers per-token latency but adds all-reduce overhead and reduces the number of independent replicas. With FP8, **TP = 4 with two replicas per node** often gives better goodput than one TP = 8 replica. Keep TP inside a node.

### Quantization
FP8 weights and KV cache on H100 are typically near-lossless and halve memory traffic, which directly speeds up memory-bound decode and doubles KV capacity. INT4 weight-only helps further at small batch. Every change must pass the quality eval suite before rollout.

### Speculative decoding
A small draft model (or extra heads, as in EAGLE or Medusa) proposes several tokens and the big model verifies them in one pass. Decode is memory-bound, so verifying 4 tokens costs about the same as generating 1. At 80% per-token acceptance and 4 draft tokens you get ~3 tokens per step. It helps most at **low batch** (latency-critical traffic). At high batch the GPU is compute-bound and the extra verification stops being free.

### Scheduling and SLO protection
- **Batch size is the latency/cost dial.** Bigger batches lower cost per token until step time exceeds the TPOT budget. Cap the batch from measured step time.
- **Admission control.** When the queue would blow the TTFT SLO, reject early or shed lower tiers instead of missing SLOs for everyone.
- **Preemption.** When KV memory runs out, preempt the lowest-priority sequences, swapping KV to CPU or discarding and recomputing later.
- **Fairness.** Per-tenant fair queuing so one heavy user can't starve the rest.

### Autoscaling and cost
- Loading 140 GB of weights takes minutes from cold storage, so autoscaling can't react to second-level bursts. Keep a **warm buffer** sized to the expected burst, load from local NVMe or peer GPUs, scale on KV utilisation and queue depth.
- Traffic is diurnal, so fill overnight capacity with a discounted **batch API** with no latency SLO.
- A **model cascade** routing easy queries to a smaller model can cut cost substantially, if a classifier can pick them reliably.

### Reliability
Health checks and rerouting on replica failure (a stream that fails mid-way is retried from its prefix, another use of the KV cache), multi-region deployment, and graceful degradation under overload: cap max output tokens, fall back to a smaller model, shed low-priority traffic.

## 2.6 What to monitor

| Area | Metrics |
|---|---|
| **Latency** | TTFT and TPOT at p50/p95/p99. Queue time separate from compute time. |
| **Efficiency** | Goodput, average batch size, KV-cache utilisation, prefix-cache hit rate, preemption rate, speculative acceptance rate, cost per million tokens. |
| **Quality** | A continuous eval suite on production-like prompts, to catch regressions from quantization, engine upgrades or new kernels. |

## 2.7 Likely follow-ups

| Follow-up | Short answer |
|---|---|
| 128k-token contexts? | KV cache dominates: ~40 GB per request at 320 KB/token, so one long request can fill most of a GPU. Use context parallelism for prefill, FP8 or compressed KV, offloading, admission control on KV budget, and price long-context requests separately. |
| A mixture-of-experts model? | Expert parallelism with all-to-all routing. Decode is more compute-efficient per token (few experts active), but weight memory is the full model, and expert load imbalance becomes a scheduling problem. See [MoE](moe.md). |
| Hundreds of fine-tuned variants? | Multi-LoRA serving: one base model, many small adapters swapped per request, with batched kernels (S-LoRA, Punica) mixing adapters in one batch. See [PEFT](peft.md). |
| Traffic suddenly triples? | The warm buffer absorbs the first part. Admission control protects priority tiers while lower tiers are shed or degraded. The autoscaler catches up in minutes. Batch-tier work pauses first. |
| Why not the biggest batch possible? | Step time grows with batch size (more KV to read each step), so past a point TPOT exceeds the SLO. The goal is maximum **goodput**, not throughput. |

**Pacing (45 min):** 5 clarify + metrics, 5 prefill vs decode and estimate, 10 architecture and routing, 15 on two or three deep dives (prefix caching, continuous batching with paged KV, prefill–decode interference are the strongest), rest on monitoring and follow-ups.

---

## Reusable pattern

Both answers follow the same template, which works for most ML systems questions:

1. **Clarify** workload, SLOs, hardware. Pin down the metric you optimise.
2. **Back-of-envelope** for the two or three numbers that decide the architecture (tokens, FLOPs, KV bytes, GPUs).
3. **Name the central trade-off** (rollout vs train GPUs; batch size vs latency) and let the numbers choose.
4. **Components and the key decision**, then **deep dives** where the interviewer shows interest.
5. **Monitoring and failure modes**, then rehearsed **follow-ups**.
