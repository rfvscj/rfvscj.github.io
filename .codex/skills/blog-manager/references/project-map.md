# Project Map & AI Infra Taxonomy

## Purpose & Stack

Personal technical blog (`Hexo 8 + Fluid 1.9`, deployed to GitHub Pages `gh-pages` branch at `https://rfvscj.github.io`), dedicated to **AI Infra System Architecture** with a primary focus on **LLM Inference Frameworks & Scheduling**. All user interaction is conducted in **Chinese**.

## Key Entry Files

- `_config.yml`: Site metadata, `:year/:month/:hash.html` permalinks, `default_category: 推理调度与引擎`, `auto_category` (`depth: 1`), `mermaid.enable: false` (disables legacy conflicting plugin), `gh-pages` deploy config.
- `_config.fluid.yml`: Navbar (`首页 / 导读 / 专题 / 文章 / 维护 / 关于`), banners, slogan, TOC (`collapseDepth: 1`), `category_bar`, native Mermaid/MathJax, dark mode, `/css/custom-theme.css`.
- `source/css/custom-theme.css`: Unified typography across `.post-content`, `.page-content`, `.about-content`, plus dark-mode-adaptive hybrid component tokens (`--ai-card-bg`, `--ai-card-surface`, `--ai-card-border`, `--ai-text-primary`, `--ai-text-secondary`, `--ai-accent`) and `.ai-widget` / `.ai-svg-card` containers.
- `scripts/resolve-post-links.js`: Resolves Obsidian/relative post filename links (`[Title](Other-Post)`) to `:year/:month/:hash.html` at build time.
- `scripts/ensure-pillar-categories.js`: Guarantees valid Fluid category pages for all 5 core AI Infra categories even when a category has 0 published posts.
- `scripts/protect-math.js`: Protects `$$...$$` and `$...$` LaTeX blocks from `hexo-renderer-marked` (preventing `_` -> `<em>` and `\{` -> `{` corruption) before client-side MathJax rendering.
- `scaffolds/infra.md` & `scaffolds/post.md`: Post templates (`npx hexo new infra "Title"` includes quantitative bottleneck table and Mermaid block).
- `source/start/index.md` (`/start/`), `source/about/index.md` (`/about/`), `source/guide/index.md` (`/guide/`).
- `.codex/skills/blog-manager/scripts/find_related_posts.py`: Duplicate/related post search helper (mirrored in `.agents` and `.claude`).

## 5-Layer AI Infra Taxonomy (`source/_posts/<Category>/`)

Folder name under `source/_posts/` maps 1:1 to `categories`:

1. `推理调度与引擎` *(Core Focus)*: Request state machines, Continuous Batching, Chunked Prefill, PagedAttention / RadixAttention KV Cache pools, prefix reuse, tiered offloading, Prefill-Decode (PD) disaggregation, KV-aware & SLO routing, Speculative Decoding scheduling, vLLM / SGLang / TensorRT-LLM / Mooncake / Dynamo internals.
   - Anchor: `现代LLM推理系统与调度架构全景.md` (pinned, includes hybrid Roofline & KV interactive sandbox).
2. `算子与GPU体系`: GPU/DCU microarchitecture, memory hierarchy, CUDA / Triton / CuTe kernels, FlashAttention / FlashInfer / GroupGEMM, FP8/INT4 quantization kernels, CUDA Graph & CPU launch overhead elimination.
   - Anchor: `CUDA教程-1-GPU架构与编程模型.md` .. `CUDA教程-5-经典算子阅读修改.md`.
3. `分布式与集群系统`: TP / PP / EP (MoE expert parallelism) / DP-Attention, NVLink / PCIe / RDMA (IB / RoCEv2), NCCL / NVSHMEM, cross-node KV transfer engines, Kubernetes / Ray cluster scheduling & fault tolerance.
4. `模型架构与演进`: Infra-centric analysis of model structures shifting compute/memory/communication bottlenecks — MHA/GQA/MLA, Linear/Hybrid Attention, MoE routing & load balance, Pre-LN/RMSNorm stability (`pre-ln-vs-post-ln.md`), long-context / Agent operational intensity.
5. `工程效能与思考`: Nsight Systems/Compute profiling methodology, Roofline & Goodput benchmarking, Token TCO economics, architectural retrospectives, and durable engineering judgment.
6. `历史归档` *(Unpublished Archive)*: Legacy pre-pivot notes kept strictly at `published: false` (never rendered publicly).

## Post Front Matter & Authoring Conventions

```yaml
---
title: 文章标题
date: YYYY-MM-DD HH:mm:ss
updated:
categories:
  - 推理调度与引擎
tags:
  - LLM推理
index_img:
excerpt: 一句话说明系统问题、约束指标与核心结论（40~80 字）。
mermaid: false
category_bar: false
published: false
---
```

- **Tone**: Direct, quantitative Chinese systems-engineering prose (Compute / HBM / Interconnect / CPU control-plane numbers first, zero filler).
- **Hiding**: Use `published: false` exclusively (no `notshow`, no `hide`).
- **Standalone Labs**: Full-screen HTML tools bypassing Fluid layout go under `source/labs/*.html` with `layout: false`.
