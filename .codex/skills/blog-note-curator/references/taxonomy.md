# Blog Note Taxonomy (AI Infra 5-Layer Architecture)

Use this reference when an answer should become or update a blog note.

## Category Selection

Every public or in-progress AI Infra post MUST be placed under `source/_posts/<Category>/` with a single matching `categories` entry:

- `推理调度与引擎` *(Core Focus)*: Request lifecycle & state machines, Continuous Batching, Chunked Prefill, PagedAttention / RadixAttention KV Cache pools, prefix reuse, HBM-DRAM-SSD tiered offloading, Prefill-Decode (PD) disaggregation, KV-aware & SLO routing, Speculative Decoding scheduling, vLLM / SGLang / TensorRT-LLM / Mooncake / Dynamo internals.
- `算子与GPU体系`: GPU/DCU microarchitecture (SM, Warp, Tensor Core, TMA, memory hierarchy), CUDA / Triton / CuTe kernel development, FlashAttention / FlashInfer / MoE GroupGEMM kernels, FP8/FP4/INT4 quantization execution, CUDA Graph & CPU launch overhead elimination.
- `分布式与集群系统`: TP / PP / EP (MoE expert parallelism) / SP / DP-Attention, NVLink / NVSwitch / PCIe / RDMA (InfiniBand / RoCEv2), NCCL / NVSHMEM, cross-node KV transfer engines, Kubernetes / Ray cluster scheduling, Linux & container network tuning for AI clusters.
- `模型架构与演进`: Infra-centric analysis of model structures that shift compute/memory/communication bottlenecks — MHA/MQA/GQA/MLA, Linear & Hybrid Attention, MoE routing & load balancing, Pre-LN/RMSNorm stability, long-context, multimodal, and Agent workload patterns.
- `工程效能与思考`: End-to-end profiling methodology (Nsight Systems / Nsight Compute / PyTorch Profiler), Roofline & Goodput benchmarking, Token TCO economics, architectural retrospectives, and durable engineering judgment.

Non-public archive folder:

- `历史归档`: Legacy pre-pivot posts (CV, classic ML drills, basic algorithm notes, general desktop tool memos) kept strictly with `published: false`. Do not place new active AI Infra posts here.

Do not invent new top-level categories unless the 5-layer site architecture itself is intentionally redesigned (in which case update `/start/`, `/guide/`, `scripts/ensure-pillar-categories.js`, and `blog-manager` together).

## File Naming & Cross-Linking

- Use clear Chinese + standard English technical identifiers: `现代LLM推理系统与调度架构全景.md`, `vLLM-Chunked-Prefill调度机制.md`, `CUDA教程-1-GPU架构与编程模型.md`.
- Avoid shell-hostile punctuation (`&`, spaces, quotes) in new filenames.
- Cross-post series links can use plain filename targets (`[1. GPU架构与编程模型](CUDA教程-1-GPU架构与编程模型)`); `scripts/resolve-post-links.js` resolves them to `:year/:month/:hash.html` automatically at build time.

## Publication Status

Use `published: false` by default for newly captured notes from Q&A. Change to `true` only when:

- the topic belongs squarely to one of the 5 AI Infra pillars
- the note has a clear title and hand-written `excerpt` (40–80 chars)
- the opening defines the system problem without relying on chat context
- mechanisms, numbers, or code examples are verified

## Core Anchor Posts To Check First

- LLM Inference System & Scheduling Overview: `source/_posts/推理调度与引擎/现代LLM推理系统与调度架构全景.md`
- GPU Architecture, Memory, Compilation, Debugging & Kernels: `source/_posts/算子与GPU体系/CUDA教程-1-GPU架构与编程模型.md` .. `CUDA教程-5-经典算子阅读修改.md`
- Transformer Normalization & Gradient Flow: `source/_posts/模型架构与演进/pre-ln-vs-post-ln.md`
