# 叔莫少州令 · AI Infra 系统架构博客

基于 `Hexo 8 + Fluid` 构建的个人技术博客，聚焦 **AI Infra 系统架构**，以 **LLM 推理引擎与调度系统** 为核心主线，覆盖五大长期专题：

- `推理调度与引擎`（Continuous Batching、Chunked Prefill、Paged/Radix KV Cache、PD 分离、SLO 路由）
- `算子与GPU体系`（GPU/DCU 微架构、CUDA/Triton 算子、FlashAttention/FlashInfer、量化与 CUDA Graph）
- `分布式与集群系统`（TP/PP/EP 并行、NVLink/RDMA 通信、KV 传输引擎、K8s/Ray 编排）
- `模型架构与演进`（Infra 视角下的 GQA/MLA、MoE、长上下文与 Agent 负载特征）
- `工程效能与思考`（Nsight 全链路 Profiling、Roofline/Goodput 建模、TCO 算力账与长期判断）

完整架构导读见 `/start/`，站内维护规范见 `/guide/`。

## 本地开发

- Node.js `>= 20.19`
- npm `>= 10`

```bash
npm install
npm run clean
npm run build
npm run server
npm run deploy
```

新建 AI Infra 系统拆解文章：

```bash
npx hexo new infra "文章标题"
```

## 主要入口

- 站点与分类配置：`_config.yml`
- 主题配置：`_config.fluid.yml`
- 技术阅读与架构图样式：`source/css/custom-theme.css`
- 互链解析与专题兜底脚本：`scripts/resolve-post-links.js`、`scripts/ensure-pillar-categories.js`
- 全栈导读地图：`source/start/index.md`
- 站内维护规范：`source/guide/index.md`
- 关于页：`source/about/index.md`
