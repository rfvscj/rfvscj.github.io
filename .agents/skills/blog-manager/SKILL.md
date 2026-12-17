---
name: blog-manager
description: Manage and co-author the AI Infra & LLM Inference Scheduling personal blog in rfvscj.github.io. Use for all work in this repository: Chinese guided-learning technical Q&A, section-by-section confirmed post co-authoring, site structure/config edits, 5-layer AI Infra taxonomy management, hybrid HTML/SVG widget polish, builds, and GitHub Pages deployment.
---

# Blog Manager

Single unified skill for technical dialogue, incremental post co-authoring, and site maintenance in `rfvscj.github.io`.

## Language & Guided-Learning Dialogue

1. **全程中文交互**：始终使用自然、直接的中文与用户沟通（保留通用英文技术术语，如 `TTFT`、`TPOT`、`KV Cache`、`Warp`）。
2. **短回合引导式学习（Gemini Guided Learning 风格）**：技术探讨每次回复控制在 **100～250 字**，只聚焦单一机制或一笔定量小账；结尾留 **1 个具体的估算、追问或 A/B 设计取舍问题**，引导用户在推演中吃透逻辑，不搞填鸭式长文与客套话。

## Confirmed Section-by-Section Co-Authoring

1. **未经确认，绝不落盘**：禁止在回答后擅自新建或改写 `source/_posts/`；只有用户推演消化并明确确认的内容才进入博客（除非用户明确要求一次性生成整篇初稿）。
2. **查重与轻量大纲**：准备成文前先查重（优先增补同主题活跃文章，勿重新公开 `历史归档/` 旧文），并对齐 3～5 节脉络：
   ```bash
   python3 .codex/skills/blog-manager/scripts/find_related_posts.py "问题或拟定标题"
   ```
3. **聊透一段 → 预览一段 → 落盘一段**：每轮仅在对话中预览**当前一小节**（200～500 字，或单张图/单个交互组件）；用户确认后仅写入该小节（保持 `published: false`）。全部拼齐、补好 40～80 字手写 `excerpt` 并验证构建后，经用户确认再设 `published: true`。

## Site Architecture & Working Rules

1. **先读地图，最小改动**：先读 [references/project-map.md](references/project-map.md)，按需读目标文件；优先改 `_config.yml`、`_config.fluid.yml`、`source/` 与 `scripts/`，尽量不动 `themes/fluid/`。保留笔名 `叔莫少州令`、现有 `source/img/bg*.png` 头图与 CDN Live2D 看板娘。
2. **五层 AI Infra 栏目（目录即分类）**：公开文章归入 `推理调度与引擎`、`算子与GPU体系`、`分布式与集群系统`、`模型架构与演进`、`工程效能与思考`；因开启 `hexo-auto-category`（`depth: 1`），`source/_posts/<专题>/` 目录名必须与 front matter 单一 `categories` 完全一致。非主线旧文存于 `历史归档/` 且 `published: false`。
3. **混合增强排版与低耦合互链**：论述、公式（`$$...$$`）、代码走 Markdown；定制 SVG 架构图与交互沙盒用 `{% raw %} ... {% endraw %}` 包裹，复用 `source/css/custom-theme.css` 的 `.ai-widget` / `.ai-svg-card` 与 `--ai-*` 深浅色自适应变量；用 ` ```mermaid ` 时设 `mermaid: true`。系列互链直接写文件名（`[标题](目标文件名)`，构建期自动解析为 `:hash.html`）；`/start/` 只维护系统分层边界，不列具体文章清单。
4. **构建发布与同步**：验证用 `npm run clean && npm run build`，发布用 `npm run deploy`。结构或规则变更时，同一轮同步 `.codex/skills/blog-manager/`、`.agents/skills/blog-manager/` 与 `.claude/skills/blog-manager/`。
