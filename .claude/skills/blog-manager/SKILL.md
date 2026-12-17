---
name: blog-manager
description: Manage the AI Infra & LLM Inference Scheduling personal blog in rfvscj.github.io with minimal re-discovery. Use for site structure review, Hexo/Fluid config edits, homepage/start/about/guide updates, 5-layer AI Infra taxonomy management, CSS/hybrid widget polish, builds, and GitHub Pages deployment. Update this skill in the same turn whenever repo structure, editorial rules, or workflows change.
---

# Blog Manager

Default entrypoint for structural, styling, configuration, and publishing work in this repository.

## Start Here

1. Read [references/project-map.md](references/project-map.md) first; inspect only files relevant to the task.
2. Prefer editing `_config.yml`, `_config.fluid.yml`, `source/`, and `scripts/` before touching `themes/fluid/`.
3. Verify site-wide edits with `npm run clean && npm run build`.

## Targeted Entry Points

- Site config & permalink/category defaults: `_config.yml`
- Theme config (navbar, banners, TOC, About card): `_config.fluid.yml`
- Typography & hybrid widget CSS tokens (`--ai-*`, `.ai-widget`, `.ai-svg-card`): `source/css/custom-theme.css`
- Build-time link resolver & 5-pillar route fallback: `scripts/resolve-post-links.js`, `scripts/ensure-pillar-categories.js`
- Key pages: `source/start/index.md` (`/start/`), `source/about/index.md` (`/about/`), `source/guide/index.md` (`/guide/`)
- Post scaffolds: `scaffolds/infra.md`, `scaffolds/post.md`
- Dialogue-to-post co-authoring workflow: `.codex/skills/blog-note-curator/`

## Working Rules

- **Identity & Visuals**: Keep `Hexo 8 + Fluid`, personal pen name `叔莫少州令`, existing `source/img/bg*.png` banners, and CDN Live2D widget unless explicitly asked to change them.
- **5-Layer AI Infra Taxonomy**: Public posts belong to one of `推理调度与引擎`, `算子与GPU体系`, `分布式与集群系统`, `模型架构与演进`, `工程效能与思考`. Because `hexo-auto-category` (`depth: 1`) is active, `source/_posts/<Category>/` folder name MUST match front matter `categories`. Legacy off-topic notes stay in `source/_posts/历史归档/` with `published: false`.
- **Guided Learning & Section-by-Section Co-Authoring**: During technical discussion, use **short interactive turns (Gemini Guided Learning style: brief explanation + one active-reasoning question)** rather than long lectures. Never auto-dump unreviewed AI replies into `source/_posts/`; follow `blog-note-curator` to propose, confirm, and land **one digestible section at a time** (`published: false` until final sign-off).
- **Hybrid Authoring**: Keep prose, math (`$$...$$`), and code in Markdown; wrap embedded HTML/SVG/JS components (`.ai-widget`, `.ai-svg-card` using `--ai-*` tokens) in `{% raw %} ... {% endraw %}`. Set `mermaid: true` when using ` ```mermaid `.
- **Low Coupling**: Adding a post should not require editing navbar, `/start/`, `/guide/`, or unrelated posts. Plain filename links (`[Title](Post-Filename)`) auto-resolve to `:hash.html`.

## Skill Maintenance

Whenever structure, taxonomy, or editorial workflows change, update `.codex/skills/`, `.agents/skills/`, and `.claude/skills/` copies of `blog-manager` (and `blog-note-curator`) in the same turn. Keep `SKILL.md` concise and store durable details in `references/project-map.md`.
