---
name: blog-note-curator
description: Co-author AI Infra, LLM inference scheduling, GPU/CUDA, and distributed systems blog posts through dialogue in rfvscj.github.io. Use whenever technical Q&A or architectural discussion may be distilled into source/_posts/. Enforces strict user-confirmation gating and section-by-section incremental landing so unreviewed AI text never enters the blog.
---

# Blog Note Curator

Turn technical dialogue into durable blog posts that reflect **only what the user has actually read, digested, and confirmed**.

## Core Rules

1. **No Unconfirmed Writes**: Never silently create or modify files under `source/_posts/` after answering a question. Only write content the user has explicitly confirmed (unless the user explicitly asks for a full one-shot draft).
2. **One Section at a Time**: Human attention per turn is limited. Do not dump a multi-thousand-word article for review at once; align and land **one digestible section (roughly 200–500 words, or one diagram/widget) per turn**.
3. **Draft Until Complete**: Keep in-progress posts `published: false`. Set `published: true` only after all sections are confirmed and the user asks to publish.

## Incremental Co-Authoring Loop

1. **Discuss Focusedly**: Answer or explore the current sub-question concisely. If starting a new article, align on a 3–5 section outline first and check duplicates:
   ```bash
   python3 .codex/skills/blog-note-curator/scripts/find_related_posts.py "topic or title"
   ```
   Prefer updating a matching active post over creating duplicates (do not re-publish archived off-topic notes under `历史归档/`).
2. **Propose Current Chunk**: Present a clean, self-contained draft of **just the current section** in chat so the user can verify every claim, formula, or code block quickly.
3. **Confirm → Land Chunk**: Once the user confirms (or adjusts) that chunk, write/append only that chunk to `source/_posts/<Category>/<File>.md` (`published: false`), then move to the next section.
4. **Finalize & Publish**: When the full post is assembled, fill a sharp 40–80 char `excerpt`, verify `npm run build`, and flip `published: true` upon user sign-off.

## Placement & Format

Read [references/taxonomy.md](references/taxonomy.md) for the 5 AI Infra categories (`推理调度与引擎`, `算子与GPU体系`, `分布式与集群系统`, `模型架构与演进`, `工程效能与思考`). Folder name under `source/_posts/<Category>/` MUST match `categories`.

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

- **Prose & Tone**: Direct, quantitative Chinese systems-engineering prose (Compute / HBM / Interconnect / CPU control-plane numbers first, zero filler).
- **Hybrid Diagrams & Widgets**: Set `mermaid: true` for ` ```mermaid ` flowcharts; for richer memory layouts, timelines, or calculators, embed dark-mode-adaptive `.ai-svg-card` / `.ai-widget` blocks wrapped in `{% raw %} ... {% endraw %}` using `--ai-*` CSS tokens from `source/css/custom-theme.css`.
