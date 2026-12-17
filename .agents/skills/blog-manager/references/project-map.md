# Project Map

## Purpose

This repository is a personal technical blog built with `Hexo 8 + Fluid`, dedicated to **AI Infra System Architecture** with a primary focus on **LLM Inference Frameworks & Scheduling** (connecting workload characteristics, request/KV scheduling, GPU/DCU kernels, distributed communication, and performance methodology).

## Core Stack

- Static site generator: `Hexo` 8.x
- Theme: `Fluid` 1.9.x
- Package manager: `npm`
- Deployment target: GitHub Pages (`gh-pages` branch, plus `.github/workflows/pages.yml`)

## High-Value Files

- `_config.yml`
  Site metadata, URL, `:year/:month/:hash.html` permalink rules, `default_category: 推理调度与引擎`, `auto_category` (`depth: 1`), `mermaid.enable: false` (disables legacy filter conflict), and deploy settings.
- `_config.fluid.yml`
  Fluid configuration: navbar (`首页 / 导读 / 专题 / 文章 / 维护 / 关于`), banners, slogan, TOC (`collapseDepth: 1`), `category_bar`, native Mermaid/MathJax, dark mode, and `/css/custom-theme.css`.
- `scaffolds/infra.md` & `scaffolds/post.md`
  Post templates (`npx hexo new infra "Title"` provides a structured AI Infra systems deep-dive skeleton with quantitative bottleneck table and Mermaid block; `post.md` is the minimal default).
- `scripts/resolve-post-links.js`
  Build-time Hexo `after_post_render` filter that resolves Obsidian/relative post filename links (e.g. `[2. 内存模型与优化](CUDA教程-2-内存模型与优化)`) into real `:year/:month/:hash.html` URLs.
- `scripts/ensure-pillar-categories.js`
  Hexo generator ensuring all 5 core AI Infra category URLs (`/categories/<pillar>/`) render valid Fluid category pages even when a pillar currently has 0 published posts.
- `scripts/yaml-charset.js`
  Dev server middleware setting UTF-8 charset on `.yaml`/`.yml` assets.
- `source/css/custom-theme.css`
  Unified visual & technical typography layer across `.post-content`, `.page-content`, and `.about-content` (monospace ASCII diagram alignment, systems comparison tables, callouts, inline code badges, and dark-mode-safe Mermaid diagram containers).
- `source/start/index.md`
  Public architectural reading guide (`/start/`) presenting the 5-layer AI Infra stack and symptom-driven reading paths without brittle manual article lists.
- `source/about/index.md`
  About page body copy (`/about/`).
- `source/guide/index.md`
  In-site maintenance contract (`/guide/`).

## Content Layout & 5-Layer AI Infra Taxonomy

`source/_posts/` uses top-level folders mapped 1:1 to `categories` via `hexo-auto-category`:

1. `推理调度与引擎/` *(Core Pillar)* — Request state machines, Continuous Batching, Chunked Prefill, PagedAttention / RadixAttention KV Cache pools, tiered offloading, Prefill-Decode (PD) disaggregation, KV-aware & SLO routing, Speculative Decoding scheduling, vLLM / SGLang / TensorRT-LLM / Mooncake / Dynamo internals.
2. `算子与GPU体系/` — GPU/DCU microarchitecture, memory hierarchy, CUDA / Triton / CuTe kernels (houses the 5-part `CUDA编程教程` series), FlashAttention / FlashInfer, FP8/INT4 quantization kernels, CUDA Graph & CPU launch overhead elimination.
3. `分布式与集群系统/` — TP / PP / EP (MoE expert parallelism) / DP-Attention, NVLink / PCIe / RDMA (IB / RoCEv2), NCCL / NVSHMEM, cross-node KV transfer engines, Kubernetes / Ray cluster scheduling & fault tolerance.
4. `模型架构与演进/` — Infra-centric workload analysis: MHA/GQA/MLA KV compression, MoE routing & communication imbalance, Pre-LN/RMSNorm stability (`pre-ln-vs-post-ln.md`), long-context / multimodal / Agent operational intensity.
5. `工程效能与思考/` — Nsight Systems/Compute profiling methodology, Roofline & Goodput benchmarking, Token TCO modeling, architectural trade-offs, and long-term engineering judgment.
6. `历史归档/` *(Unpublished Archive)* — Legacy off-topic or pre-pivot notes (CV/autonomous driving, basic algorithm drills, misc tool memos) preserved with `published: false` so they never appear on public pages or search indexes.

## Site Identity & Aesthetic Boundaries

- Site title: `叔莫少州令`
- Slogan direction: AI Infra system architecture, LLM inference engine scheduling, KV Cache, and distributed execution
- Personal visual flavor preserved by design: existing `source/img/bg0.png`..`bg6.png` banners and CDN Live2D widget in `themes/fluid/layout/layout.ejs` remain intact; visual polish focuses on clean technical typography, diagrams, tables, and low-noise homepage curation.
- Language / Timezone / URL: `zh-CN`, `Asia/Shanghai`, `https://rfvscj.github.io`

## Operational Commands

```bash
npm install
npm run clean
npm run build
npm run server
npm run deploy
```

## Durable Maintenance Conventions

- Standard post front matter fields: `title`, `date`, `updated`, `categories` (single pillar matching folder), `tags`, `index_img`, `excerpt` (hand-written), `mermaid` (`true` when using ` ```mermaid `), `category_bar` (`true` for series/core posts), optional `sticky`, and `published` (`true`/`false`).
- **Guided-learning & confirmed section-by-section co-authoring**: Technical discussions default to short, Socratic guided-learning turns (100–250 words + one active reasoning/estimation question) rather than long lectures; only content worked through and explicitly confirmed by the user is written to `source/_posts/`, one digestible section at a time with `published: false` until final sign-off (see `blog-note-curator`).
- **Hybrid Markdown + Embedded HTML/SVG/JS standard**: Use Markdown as the primary document format, and embed custom `<svg>` architecture/timeline diagrams (`.ai-svg-card`) or interactive quantitative simulators (`.ai-widget`, see `现代LLM推理系统与调度架构全景.md`) wrapped in `{% raw %} ... {% endraw %}` using the `--ai-card-bg`, `--ai-card-surface`, `--ai-card-border`, `--ai-text-primary`, `--ai-text-secondary`, and `--ai-accent` variables defined in `source/css/custom-theme.css`. For standalone full-screen lab tools bypassing Fluid's layout, place `.html` files under `source/labs/` with `layout: false`.
- Use `published: false` as the sole hiding mechanism (no `notshow`, no new `hide`).
- Keep `/start/` at the architectural layer/category level; never turn `/start/` or `/about/` into a hand-maintained post index.
- Whenever taxonomy or maintenance rules change, synchronize `.codex/skills/`, `.agents/skills/`, and `.claude/skills/` copies of `blog-manager` and `blog-note-curator`.
