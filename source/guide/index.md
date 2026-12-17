---
title: 站点维护
layout: page
date: 2026-12-16 10:00:00
---

# 站点维护入口

这个页面是博客的站内维护说明，目标不是解释主题本身，而是约束如何长期演进和维护这个 **AI Infra 系统架构（侧重推理框架调度）** 博客仓库。

## 核心维护原则

- **定位聚焦**：全站围绕 **AI Infra 系统架构** 展开，以 **LLM 推理引擎与请求调度** 为主轴，严控与主线无关的杂散笔记直接公开上首页
- **配置优先**：优先修改根配置（`_config.yml` / `_config.fluid.yml`）、`source/` 与 `scripts/`，尽量不直接侵入 `themes/fluid/`
- **增量低耦合**：新增普通文章只需在 `source/_posts/<专题目录>/` 下新增 Markdown 文件，不要求同步修改导航栏、导读页或其他无关文章
- **导读只管边界**：导读页（`/start/`）只维护五层系统边界与问题域导航，不手工维护具体文章清单；强依赖系列文章在正文顶部做互链（`scripts/resolve-post-links.js` 已自动把 Obsidian 文件名链接解析为 Hexo `:hash.html` 永久链接）
- **目录即分类**：仓库开启了 `hexo-auto-category`（`depth: 1`），`source/_posts/<一级目录>/` 的文件夹名必须与 front matter 中的 `categories` 完全一致
- **隐藏优于删除**：未完稿或已退出主线的历史旧文统一放 `source/_posts/历史归档/` 并设 `published: false`，既不污染公开站点，也完整保留原始素材
- **契约同步**：如果长期栏目边界或维护约定发生变化，必须在同一轮同步更新 `.codex/skills/`、`.agents/skills/` 与 `.claude/skills/` 下的博客管理 Skill

## 五层 AI Infra 栏目策略

当前公开站点固定围绕以下五个一级专题演进（`scripts/ensure-pillar-categories.js` 已保证五个专题路由始终有效、无 404）：

| 一级目录 / `categories` | 系统分层 | 收录边界 |
| :--- | :--- | :--- |
| `推理调度与引擎` | 控制面与运行时（核心主线） | Continuous Batching、Chunked Prefill、Paged/Radix KV Cache、PD 分离、KV-Aware / SLO 路由、投机解码调度、vLLM / SGLang / TRT-LLM / Mooncake / Dynamo 架构拆解 |
| `算子与GPU体系` | 单卡硬件与执行底座 | GPU/DCU 微架构、内存层级、CUDA / Triton / CuTe 算子开发、FlashAttention / FlashInfer、FP8/INT4 量化算子、CUDA Graph 与 CPU Launch 开销优化 |
| `分布式与集群系统` | 跨卡跨机通信与编排 | TP / PP / EP（MoE 专家并行）/ DP-Attention、NVLink / PCIe / RDMA（IB / RoCE）、NCCL / NVSHMEM、跨节点 KV 传输引擎、K8s / Ray 异构集群调度与容错 |
| `模型架构与演进` | Infra 视角的工作负载层 | 从计算访存比（Arithmetic Intensity）与状态显存占用视角拆解 GQA / MLA / 线性注意力、MoE 路由负载、长上下文、多模态与 Agent 负载特征 |
| `工程效能与思考` | 方法论、算力账与长期判断 | Nsight 全链路 Profiling 方法论、Roofline / Goodput 压测建模、单位 Token TCO 成本核算、架构选型复盘与个人长期思考 |

非公开归档目录：

- `历史归档`：存放已设为 `published: false` 的早期非主线旧文（CV/智驾、早期刷题、通用工具备忘等），不在公开分类页、归档页或搜索索引中展示。

## 新建文章与脚手架

仓库提供两套脚手架：

```bash
# 1. AI Infra 系统拆解模板（自带问题边界、定量瓶颈建模表、Mermaid 图与权衡 Checklist，默认 published: false）
npx hexo new infra "vLLM-V1-Chunked-Prefill调度循环拆解"

# 2. 轻量通用文章模板
npx hexo new post "文章标题"
```

由于 `_config.yml` 配置了 `new_post_name: :category/:title` 且 `default_category: 推理调度与引擎`，新建文件默认落入 `source/_posts/推理调度与引擎/`；若属于其他四个专题，将文件移入对应目录并把 front matter 的 `categories` 改为该目录名即可。

## 文章顶部格式规范

新文章标准 front matter：

```yml
---
title: 文章标题
date: 2026-12-16 12:00:00
updated:
categories:
  - 推理调度与引擎
tags:
  - LLM推理
  - KV Cache
index_img: /img/bg4.png
excerpt: 一句话说明本文界定的系统问题、核心约束指标（如 TTFT/TPOT/Goodput）与机制结论，控制在 40 到 80 字。
mermaid: true
category_bar: true
published: true
---
```

### 字段规则

- `title`：必填。直指具体系统机制或工程问题，避免含糊缩写。
- `date`：必填。首次公开时间。
- `updated`：可选。仅在实质性补充、数据重测或结论修正时更新。
- `categories`：必填，且**只放一个一级专题名**，必须与所在 `source/_posts/<专题>/` 文件夹名一致。
- `tags`：可选（建议 2～5 个），用于细粒度技术检索（如 `KV Cache`、`PD分离`、`CUDA`、`RDMA`、`MoE`）。
- `index_img`：可选。首页卡片封面图，优先复用 `source/img/` 资源；留空时走 `_config.fluid.yml` 的 `post.default_index_img`。
- `excerpt`：**强烈建议手写**。文章开头往往是定量公式、架构图或代码，手写摘要能直接决定首页与专题卡片的信息密度。
- `mermaid`：正文包含 ` ```mermaid ` 架构图或时序图时设为 `true`（已关闭旧版冲突插件 `hexo-filter-mermaid-diagrams`，统一走 Fluid 原生 Mermaid 渲染与暗色兼容画布）。
- `category_bar`：系列文章或核心专题文章建议设为 `true`，文章页左侧会自动展开同专题文章导航树。
- `sticky`：可选整数（如 `sticky: 10`），仅用于全站总纲或核心基石文章首页置顶。
- `published`：必填。公开写 `true`，草稿、问答随手记或归档旧文一律写 `false`（不再使用 `notshow` 或 `hide`）。

### 站内文章互链写法（Obsidian & Hexo 双端兼容）

`scripts/resolve-post-links.js` 会在构建期自动将相对文件名链接解析为真实 `:year/:month/:hash.html` 路径。因此在系列文章互链时，直接写文件名即可同时在 Obsidian 与线上网页正常跳转：

```markdown
> **系列导航**：[1. GPU架构与编程模型](CUDA教程-1-GPU架构与编程模型) | [2. 内存模型与优化](CUDA教程-2-内存模型与优化)
```

### 混合增强写作规范（Markdown 正文 + 内嵌 HTML / SVG / 交互组件）

在与 AI 对话共创文章时，推荐采用**混合增强模式**：

- **Markdown 负责正文骨架**：普通论述、LaTeX 公式（`$$...$$`）、Python / CUDA 代码块、标题层级（自动生成右侧 TOC）。
- **内嵌 HTML / SVG / JS 负责高光架构图与交互模拟**：遇到复杂的时序流水线、页表内存映射或定量权衡计算器时，直接在 `.md` 正文中用 `{% raw %} ... {% endraw %}` 包裹原生 HTML / `<svg>` / `<script>`，并复用 `source/css/custom-theme.css` 内置的自适应深浅色容器类（`.ai-widget`、`.ai-svg-card`）与 CSS 变量（`--ai-card-bg`、`--ai-card-surface`、`--ai-card-border`、`--ai-text-primary`、`--ai-text-secondary`、`--ai-accent`），即可自动跟随 Fluid 主题亮/暗色模式无缝切换（参考《现代 LLM 推理系统与调度架构全景》中的 Roofline 交互沙盒）。
- **独立全屏实验沙盒**：若需要完全脱离 Fluid 布局的单页工具，可在 `source/labs/*.html` 顶部设置 `layout: false`。

## 当前关键文件入口

- 站点基础配置：`_config.yml`
- Fluid 主题配置（导航、Banner、配色、TOC、About 卡片）：`_config.fluid.yml`
- 自定义排版与架构图样式：`source/css/custom-theme.css`
- 站内互链与五层专题路由脚本：`scripts/resolve-post-links.js`、`scripts/ensure-pillar-categories.js`
- AI Infra 导读地图：`source/start/index.md`
- About 页面正文：`source/about/index.md`
- 文章脚手架：`scaffolds/infra.md`、`scaffolds/post.md`
- 博客管理与笔记沉淀 Skill：`.codex/skills/blog-manager/`（同步镜像于 `.agents/skills/`、`.claude/skills/`）、`.codex/skills/blog-note-curator/`

## 视觉、Banner 与看板娘维护

站点保留个人笔名 `叔莫少州令`、现有 `source/img/bg0.png`～`bg6.png` 头图体系与 Live2D 看板娘：

- **更换各页面 Banner**：将新图片放入 `source/img/`，在 `_config.fluid.yml` 中修改 `index.banner_img`、`post.banner_img`、`about.banner_img`、`category.banner_img`、`archive.banner_img` 或 `tag.banner_img`。
- **调整代码、表格、架构图与暗色排版**：编辑 `source/css/custom-theme.css`（统一覆盖 `.post-content`、`.page-content` 与 `.about-content`）。
- **Live2D 看板娘开关**：通过 CDN 脚本注入于 `themes/fluid/layout/layout.ejs`（`https://fastly.jsdelivr.net/npm/live2d-widgets@1.0.0/dist/autoload.js`），如需关闭或锁版本直接编辑该行即可，不使用本地 git submodule。

## 引导式学习与逐段落盘工作流

技术对话默认采用**短步引导式学习（Guided Learning）**，且博客只收录**本人推演消化并明确确认**的内容，禁止 AI 一次性倾倒长文或擅自改写 `source/_posts/`：

1. **短回合启发对聊**：每次对话聚焦单一机制或定量小账（100～250 字量级），通过追问、估算或方案二选一在交互中把底层逻辑推演透；准备成文前先查重并对齐 3～5 节脉络：
   ```bash
   python3 .codex/skills/blog-note-curator/scripts/find_related_posts.py "问题或拟定标题"
   ```
2. **逐段预览、确认才落盘**：聊透一小节后，AI 仅提炼展示**当前这一小节**（约 200～500 字，或单张图/单个交互组件）；经明确确认后才写入草稿文件（保持 `published: false`），再进入下一小节引导。
3. **完稿显式发布**：全部小节确认拼齐、补好 `excerpt` 并验证构建后，再确认改为 `published: true` 上线。

## 构建与发布

```bash
npm run clean
npm run build
# 本地预览
npm run server
# 部署至 GitHub Pages (gh-pages 分支)
npm run deploy
```
