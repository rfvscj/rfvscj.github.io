---
name: blog-note-curator
description: Answer AI Infra, LLM inference scheduling, GPU/CUDA, and distributed systems questions in rfvscj.github.io and maintain durable blog notes afterward. Use when the user asks a technical question, debugging question, architecture/scheduling trade-off, kernel optimization, or project maintenance question in this blog repository and the answer may be worth preserving as a post under source/_posts/. First answer the user directly, then decide whether to create a new note, update an existing related note, or skip note maintenance. Avoid duplicate notes by checking existing posts before writing.
---

# Blog Note Curator

Use this skill after answering the user's technical question. The goal is to opportunistically turn reusable AI Infra engineering knowledge into blog notes without interrupting the main response.

## Workflow

1. Answer the user's question first.
2. Decide whether note maintenance is warranted (prioritize topics aligned with the blog's **AI Infra System Architecture & LLM Inference Scheduling** focus).
3. Check existing posts (including `published: false` drafts) for related notes before creating anything.
4. Update the best existing note when it covers the same concept or workflow.
5. Create a new post only when no existing note is a good home.
6. Keep newly captured drafts `published: false` unless the note is already coherent, quantitative, and complete enough for the public blog.

## When To Maintain Notes

Maintain a note when the answer contains durable AI Infra / systems knowledge, such as:

- an LLM inference scheduling, KV Cache, or PD disaggregation mechanism analysis
- a Roofline / memory / bandwidth / latency bottleneck calculation
- a CUDA / Triton / GPU profiling or debugging pattern likely to recur
- a distributed communication (NCCL / RDMA / TP / EP) or cluster orchestration workflow
- an Infra-centric model architecture comparison (GQA / MLA / MoE / long context)
- a blog/project maintenance convention

Skip note maintenance when the request is:

- a one-off command result or status check
- purely conversational or off-topic from AI Infra & engineering methodology
- too narrow to be useful later
- sensitive, private, or unsuitable for publishing
- already fully covered by an existing note and no meaningful update is needed

## Duplicate Check

Run the helper before editing posts:

```bash
python3 .codex/skills/blog-note-curator/scripts/find_related_posts.py "question or proposed title"
```

Use the output as a starting point, then read the top candidates before deciding. Note that `published: false` posts under `source/_posts/历史归档/` are legacy archived notes — do not re-publish off-topic legacy notes onto the homepage unless explicitly asked.

## Placement

Read [references/taxonomy.md](references/taxonomy.md) when choosing one of the 5 AI Infra categories, title, tags, or publication status.

Default target root:

```text
source/_posts/<Category>/
```

Because `hexo-auto-category` (`depth: 1`) derives `categories` from the top-level folder under `source/_posts/`, the folder name and front matter `categories` MUST match:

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
excerpt: 一句话说明本文界定的系统问题、核心约束指标与关键结论，控制在 40 到 80 个字。
mermaid: false
category_bar: false
published: false
---
```

Set `mermaid: true` whenever the post includes ` ```mermaid ` diagrams. When updating a post substantially, set `updated` to the current local time in `Asia/Shanghai` without changing `date`.

## Writing Shape

Prefer direct, quantitative Chinese systems-engineering prose without filler or forced audience-addressing. Useful structure:

- problem definition & system boundary
- quantitative physical bottleneck (Compute / HBM capacity & bandwidth / Interconnect / CPU control plane)
- core scheduling or execution mechanism
- runnable snippet, command, or diagram (for complex memory layouts, timelines, or quantitative trade-offs, embed dark-mode-adaptive `<div class="ai-svg-card">` SVG diagrams or `<div class="ai-widget">` interactive calculators wrapped in `{% raw %} ... {% endraw %}` using `--ai-*` CSS variables)
- engineering trade-offs & corner cases
