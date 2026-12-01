---
title: GPU Architecture & CUDA Basics
---

[← ML Systems index](index.md)

# GPU Architecture & CUDA Basics

> **Core idea.** A GPU has enormous arithmetic throughput but a steep memory hierarchy. Fast kernels keep data in the small, fast levels (registers, shared memory) and touch slow HBM as little as possible. Most "optimizations" in this repo (FlashAttention, kernel fusion, tiling, quantization) are applications of that one idea.

---

## 1. The hardware

An H100 is made of **streaming multiprocessors (SMs)**: 132 on the SXM part. Each SM contains:

- **CUDA cores** for scalar FP32/INT work.
- **Tensor cores**: matrix-multiply units that do small matrix tiles per instruction. Nearly all the bf16/FP8 throughput comes from these, and a kernel that doesn't use them gets a small fraction of the peak.
- A **register file** (256 KB per SM) and **shared memory / L1** (up to ~228 KB per SM, programmer-managed).
- Warp schedulers that issue instructions from many resident warps.

### The memory hierarchy

| Level | Scope | Size (H100) | Speed |
|---|---|---|---|
| **Registers** | Per thread | 256 KB per SM | Fastest, ~1 cycle |
| **Shared memory (SRAM)** | Per thread block, on the SM | up to ~228 KB per SM | ~10× HBM bandwidth, tens of cycles |
| **L2 cache** | Whole GPU | ~50 MB | Between SRAM and HBM |
| **HBM (global memory)** | Whole GPU | 80 GB | ~3.35 TB/s, hundreds of cycles |
| **Host memory over PCIe** | CPU RAM | TBs | ~64 GB/s (PCIe 5 x16), very slow in comparison |

The ratio of compute to HBM bandwidth (~300 FLOPs/byte on H100) is the **ridge point** in [Metrics](metrics.md). Anything with lower arithmetic intensity is memory-bound.

---

## 2. The programming model

```
Grid  ─ contains many ─►  Thread blocks  ─ each runs on one SM ─►  Warps (32 threads)  ─►  Threads
```

- A **kernel** is a function launched over a grid of thread blocks. Every thread runs the same code and uses `blockIdx` and `threadIdx` to pick its data.
- A **block** runs on one SM and can use shared memory and `__syncthreads()` to cooperate. Blocks cannot synchronize with each other inside a kernel.
- A **warp** is 32 threads that execute in lockstep (SIMT). Warps are the unit of scheduling.
- The GPU hides memory latency by **switching between resident warps**, not with big caches. That is why you want many warps in flight.

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) c[i] = a[i] + b[i];                   // 1 FLOP, 12 bytes moved: memory-bound
}
// launch: add<<<(n + 255) / 256, 256>>>(a, b, c, n);
```

This kernel does 1 FLOP for 12 bytes of traffic (arithmetic intensity ~0.08), so it runs at memory bandwidth and the cores mostly idle.

---

## 3. What makes a kernel fast

### Memory coalescing

When the 32 threads of a warp access **consecutive addresses**, the hardware merges them into a few wide memory transactions. If they access strided or scattered addresses, the same warp triggers many transactions and effective bandwidth collapses. Rule: make `threadIdx.x` index the contiguous dimension. A transposing copy done naively is the classic example, and the fix is to stage the tile through shared memory.

### Shared memory and bank conflicts

Shared memory is split into 32 banks. If several threads in a warp hit **different addresses in the same bank**, the accesses serialise (a bank conflict). The usual fix is padding the array (for example `tile[32][33]`).

### Occupancy

Occupancy is the number of warps resident on an SM compared with the maximum. It is limited by registers per thread, shared memory per block, and block size. More warps hide latency better, but higher occupancy isn't always faster: a kernel with more registers per thread and better data reuse can win at lower occupancy.

### Warp divergence

If threads of one warp take different branches of an `if`, the warp executes both paths one after the other with threads masked off. Keep branches uniform across a warp.

### Tensor cores and precision

Matmuls only hit peak throughput through tensor cores, with aligned shapes (multiples of 8 or 16 for bf16) and low-precision inputs (bf16/FP16/FP8) accumulating in FP32. Odd shapes fall to slower paths, so pad the hidden and vocab dimensions to multiples of 64 or 128.

---

## 4. Tiling: why matmul is fast

A naive matmul reads each input element from HBM many times. **Tiling** has each thread block load a tile of `A` and a tile of `B` into shared memory, compute with them, then slide along the `K` dimension.

For an output tile of size `M_t × N_t`, looping over `K`:

```
FLOPs  = 2 · M_t · N_t · K
bytes  = (M_t + N_t) · K · bytes_per_element
arithmetic intensity = M_t · N_t / ((M_t + N_t) · bytes_per_element / 2)
```

In bf16 (2 bytes) this simplifies to `M_t·N_t / (M_t + N_t)` FLOPs per byte. A 128 × 256 tile gives ~85. Bigger tiles mean more reuse but more shared memory and registers, which means lower occupancy. Production GEMM kernels (CUTLASS, cuBLAS) combine this with software pipelining so loads for the next `K` block overlap compute on the current one. On Hopper, **TMA** (Tensor Memory Accelerator) does bulk asynchronous copies and **warp specialisation** dedicates some warps to loading and others to computing. FlashAttention 3 uses both.

---

## 5. Kernel fusion

Elementwise ops (bias add, GELU, dropout, residual add), softmax and LayerNorm all have **low arithmetic intensity**: each does a little math per byte read. Run separately, each one reads its input from HBM and writes its output back, so the cost is dominated by memory traffic.

**Fusion** combines several ops into one kernel so the intermediate stays in registers or shared memory:

```
unfused:  x → [HBM] → bias → [HBM] → gelu → [HBM] → dropout → [HBM]    (3 round trips)
fused:    x → [HBM] → bias+gelu+dropout in registers → [HBM]            (1 round trip)
```

FlashAttention is the extreme case: matmul, softmax and matmul fused into one kernel. Tools that do fusion for you:

- **`torch.compile`** (Inductor): traces the graph and generates fused Triton kernels.
- **Triton**: a Python DSL for writing tile-level kernels, where the compiler handles shared memory and coalescing. Used for custom fused kernels.
- Hand-written CUDA/CUTLASS for the hottest kernels (attention, GEMM).

---

## 6. Launch overhead, streams and CUDA graphs

- Kernel launches are **asynchronous**. The CPU queues work and the GPU runs it. If kernels are tiny (as in decode with a small batch), CPU launch overhead (~5–10 µs each) can exceed kernel time, and the GPU sits idle. This is "overhead-bound" in [Metrics](metrics.md).
- **CUDA graphs** record a whole sequence of kernel launches and replay it with a single launch. Serving engines (vLLM, TensorRT-LLM) use them for decode steps.
- **Streams** let independent work run concurrently. Communication (NCCL) is put on a separate stream from compute so all-reduce can **overlap** with backward.
- Avoid host-device syncs in hot paths (`.item()`, `.cpu()`, printing a tensor). They stall the CPU until the GPU catches up.

---

## 7. Putting numbers on it

| Operation | Intensity | Bound by |
|---|---|---|
| Large GEMM (prefill, training matmuls) | hundreds+ FLOPs/byte | Compute |
| GEMV / small-batch GEMM (decode) | ~1–2 FLOPs/byte at batch 1 | HBM bandwidth |
| Softmax, LayerNorm, GELU, residual add | ~1 FLOP/byte | HBM bandwidth |
| Naive attention (materialised `s × s`) | low | HBM bandwidth |
| FlashAttention | high (stays in SRAM) | Compute |
| All-reduce | none (data movement) | NVLink / network |

## Reading list

- [CMU ML Systems course (mlsyscourse.org)](https://mlsyscourse.org/schedule): Week 4 (GPU architecture and CUDA programming) and Week 7 (data layouts, GEMM)
- NVIDIA CUDA C++ Programming Guide (the first chapters) and the H100 architecture whitepaper
- Horace He, *Making Deep Learning Go Brrrr From First Principles*
- Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*
- The Triton tutorials (vector add, fused softmax, matmul)
- Dao et al., FlashAttention 1, 2, 3

## Likely interview questions

- Describe the GPU memory hierarchy. What are the sizes and bandwidths, and what lives where?
- What is a warp? What is warp divergence, and why does it hurt?
- What is memory coalescing? Give an example of a kernel that gets it wrong.
- Why is a softmax or LayerNorm memory-bound, and how does fusion speed it up?
- How does tiling raise the arithmetic intensity of a matmul?
- Why can a small-batch decode step be slower than its FLOPs suggest? (launch overhead, CUDA graphs)
- What does `torch.compile` do, and when would you write a Triton kernel instead?
