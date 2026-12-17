---
name: blog-manager
description: Manage the AI Infra & LLM Inference Scheduling personal blog in this repository with minimal re-discovery. Use when working on rfvscj.github.io for blog operations such as site structure review, Hexo or Fluid configuration changes, homepage/start/about edits, 5-layer AI Infra article organization, publishing workflow changes, visual/typography refreshes, content planning, or ongoing maintenance. Prefer this skill before re-reading the whole repository. Update this skill and its references in the same turn whenever the repo structure, editorial rules, page entrypoints, or maintenance workflow materially change.
---

# Blog Manager

Use this skill as the default entrypoint for work in this repository.

## Start Here

1. Read [references/project-map.md](references/project-map.md) first.
2. Read only the files needed for the current task instead of re-scanning the entire repo.

## Default Workflow

1. Confirm the task type: structure review, AI Infra content authoring/editing, typography/CSS polish, config change, build, or deploy.
2. Read the smallest relevant surface area.
3. Prefer changing root config, `source/`, and `scripts/` before touching `themes/fluid/`.
4. Run a targeted verification step after edits when feasible, usually `npm run clean && npm run build` for site-wide changes.

## Targeted Entry Points

- Site identity, URL, deploy, permalink, default category, writing settings:
  Read `_config.yml`.
- Theme behavior, navbar, banners, about card config, TOC, colors, plugins:
  Read `_config.fluid.yml`.
- Custom typography & diagram visual layer:
  Read `source/css/custom-theme.css`.
- Build-time post link resolver & 5-pillar category route guarantee:
  Read `scripts/resolve-post-links.js` and `scripts/ensure-pillar-categories.js`.
- AI Infra 5-layer reading map:
  Read `source/start/index.md`.
- About page body:
  Read `source/about/index.md`.
- In-repo maintenance contract & front matter rules:
  Read `source/guide/index.md` and `scaffolds/infra.md` / `scaffolds/post.md`.
- Posts and 5-layer taxonomy:
  Read `source/_posts/` selectively.
- Technical Q&A note curation:
  Use `.codex/skills/blog-note-curator/` after answering durable technical questions.
- Theme source:
  Read `themes/fluid/` only if root config, `scripts/`, and custom CSS cannot achieve the requested result.

## Working Rules

- Preserve the current stack (`Hexo 8 + Fluid`) and personal brand elements (`叔莫少州令`, existing `source/img/bg*.png` banners, and CDN Live2D widget in `themes/fluid/layout/layout.ejs`) unless explicitly asked to change them.
- Keep editorial focus sharp on **AI Infra System Architecture (centered on LLM Inference Engines & Scheduling)** across the 5 top-level categories: `推理调度与引擎`, `算子与GPU体系`, `分布式与集群系统`, `模型架构与演进`, `工程效能与思考`.
- Because `hexo-auto-category` (`depth: 1`) rewrites post front matter from directory names, a post's top-level folder under `source/_posts/<Category>/` MUST match its single `categories` entry.
- Non-core legacy posts live in `source/_posts/历史归档/` with `published: false`. Never delete historical drafts unless asked; hide with `published: false`.
- Treat the blog as an incremental, low-coupling knowledge system: adding a normal post should require only adding that post, not editing navbar, `/start/`, `/guide/`, or unrelated posts.
- Keep cross-post coupling low: only link posts directly when they form a series or direct prerequisite chain (plain relative filename links like `[Title](Other-Post-Filename)` are resolved automatically by `scripts/resolve-post-links.js`).
- **Hybrid Authoring Mode (Markdown + Embedded HTML/SVG/JS)**: Keep prose, math (`$$...$$`), and code listings in Markdown, and embed rich custom `<svg>` diagrams (`.ai-svg-card`) or interactive systems/scheduling simulators (`.ai-widget`) directly inside `.md` posts wrapped in `{% raw %} ... {% endraw %}`. Always style embedded components with the dark-mode-adaptive `--ai-*` CSS tokens from `source/css/custom-theme.css` instead of hardcoded light-only colors.
- Set `mermaid: true` in front matter when a post uses ` ```mermaid ` blocks (`hexo-filter-mermaid-diagrams` is disabled in `_config.yml` so Fluid's native Mermaid renderer runs cleanly).
- Do not create `agents/openai.yaml` for this skill unless explicitly requested.

## Skill Maintenance

Update `.codex/skills/blog-manager/`, `.agents/skills/blog-manager/`, and `.claude/skills/blog-manager/` (plus `.codex/skills/blog-note-curator/` if taxonomy changes) in the same turn whenever key file locations, taxonomy pillars, editorial rules, or workflows change. Keep `SKILL.md` concise and put durable facts in `references/project-map.md`.
