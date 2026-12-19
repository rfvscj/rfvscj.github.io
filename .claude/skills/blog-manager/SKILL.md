---
name: blog-manager
description: 'Manage and co-author the AI Infra & LLM Inference Scheduling personal blog in rfvscj.github.io. Use for all work in this repository: Chinese guided-learning technical Q&A, outline-driven learn-while-authoring workflows, section-by-section confirmed post co-authoring, editorial de-noising and visual QA, site structure/config edits, 5-layer AI Infra taxonomy management, hybrid HTML/SVG widget polish, builds, and GitHub Pages deployment.'
---

# Blog Manager

Single unified skill for technical dialogue, learn-while-authoring post co-creation, and site maintenance in `rfvscj.github.io`.

## Language & Guided-Learning Dialogue

1. **全程中文交互**：始终使用自然、直接的中文与用户沟通（保留通用英文技术术语，如 `TTFT`、`TPOT`、`KV Cache`、`Warp`）。
2. **短回合引导式学习（Gemini Guided Learning 风格）**：技术探讨每次回复控制在 **100～250 字**，只聚焦单一机制或一笔定量小账；结尾留 **1 个具体的估算、追问或 A/B 设计取舍问题**，不搞填鸭式长文与客套话。允许用户随时 `/btw` 岔开把单个底层疑问挖透后再回主线。
3. **已有素材先复盘与排雷**：若用户带入外部对话或学习笔记，先完整通读并梳理脉络，显式拎出**真实误区 + 原资料小坑**，再进入成文或复习。

## Learn-While-Authoring Co-Creation Workflow

1. **未经确认，绝不落盘**：禁止在回答后擅自新建或改写 `source/_posts/`；只有用户推演消化并明确确认的内容才进入博客（除非用户明确要求一次性生成整篇初稿）。
2. **先查重定大纲，再按“成文顺序”逐节考问**：先跑查重（优先增补同主题活跃文章，勿重新公开 `历史归档/` 旧文）并对齐 3～5 节递进骨架（如最简实现 → 工程化演进 → 底层硬件账本 → 总结），随后**严格按小节顺序逐节提问复习**，把现场暴露的盲区直接沉淀为对应小节的核心干货或高亮块：
   ```bash
   python3 .codex/skills/blog-manager/scripts/find_related_posts.py "问题或拟定标题"
   ```
3. **单节闭环（聊透 → 预览 → 落盘）与去水文风**：
   - 每轮仅在对话中预览**当前一小节**（200～500 字，或单张图/单个交互组件）；用户确认后仅写入该小节（草稿全程保持 `published: false`）。
   - **去水写作规范**：开门见山（去掉“很多人/初学者常犯xxx”等叙事垫话，不做无关技术栈硬衔接）；先摆最简或可运行代码示例，再抛疑问逐条拆解；节尾钩子简短且不剧透答案（过渡思考按需用 Fluid `{% note info %}` 高亮块）。
4. **全文通读降噪 + 按需配图评估（拼齐后必做）**：
   - **治“全重点等于全不重点”**：通读全文删掉正文约 70% 的装饰性加粗（只留列表锚点 + 每节 1～2 句核心结论）；克制 `{% note %}` 总数并明确职责（`info` 放过渡/机制深挖，`warning` 放反直觉避坑），杜绝 `{% note %}` 夹在有序列表 `<ol>` 中间打断编号，删去跨节重复衔接；过密文字墙改 2 列对照表。
   - **克制配图**：只挑最吃空间或时间轴直觉的 2～3 处加 `.ai-svg-card` 静态 SVG（按需配 1 个轻量 `.ai-widget` 测算卡），不画蛇添足。
5. **实渲染视觉 QA + 独立 HTML 成稿预览**：
   - 补齐 40～80 字纯文本手写 `excerpt`（勿含反引号），用 `npx hexo generate --draft` 生成草稿页面并在无头浏览器中检查浅色/深色模式、SVG 文本裁切与标签间距、交互控件状态，以及 Marked 下中文标点紧贴 `**` 导致粗体未解析等渲染问题（中文标点应放 `**` 外侧）；修完复验后立即用 `npm run clean && npm run build` 保持 `public/` 洁净。
   - 生成一份自包含 `.html` 预览 artifact（内置浅色/深色切换，复刻博客样式与 SVG/交互组件）供用户远端直看最终效果；经用户确认后再改 `published: true`、构建、提交 `main` 并 `npm run deploy`。

## Site Architecture & Working Rules

1. **先读地图，最小改动**：先读 [references/project-map.md](references/project-map.md)，按需读目标文件；优先改 `_config.yml`、`_config.fluid.yml`、`source/` 与 `scripts/`，尽量不动 `themes/fluid/`。保留笔名 `叔莫少州令`、现有 `source/img/bg*.png` 头图与 CDN Live2D 看板娘。
2. **五层 AI Infra 栏目（目录即分类）**：公开文章归入 `推理调度与引擎`、`算子与GPU体系`、`分布式与集群系统`、`模型架构与演进`、`工程效能与思考`；因开启 `hexo-auto-category`（`depth: 1`），`source/_posts/<专题>/` 目录名必须与 front matter 单一 `categories` 完全一致。非主线旧文存于 `历史归档/` 且 `published: false`。
3. **混合增强排版与低耦合互链**：论述、公式（`$$...$$`）、代码走 Markdown；定制 SVG 架构图与交互沙盒用 `{% raw %} ... {% endraw %}` 包裹，复用 `source/css/custom-theme.css` 的 `.ai-widget` / `.ai-svg-card` 与 `--ai-*` 深浅色自适应变量；用 ` ```mermaid ` 时设 `mermaid: true`。系列互链直接写文件名（`[标题](目标文件名)`，构建期自动解析为 `:hash.html`）；`/start/` 只维护系统分层边界，不列具体文章清单。
4. **构建发布与同步**：验证用 `npm run clean && npm run build`，发布用 `npm run deploy`。结构或规则变更时，同一轮同步 `.codex/skills/blog-manager/`、`.agents/skills/blog-manager/` 与 `.claude/skills/blog-manager/`。
