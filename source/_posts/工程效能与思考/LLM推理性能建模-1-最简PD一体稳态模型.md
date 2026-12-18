---
title: LLM 推理性能建模（一）：最简 PD 一体稳态 QPS 上界模型
date: 2026-12-18 12:16:00
updated: 2026-12-18 12:16:00
categories:
  - 工程效能与思考
tags:
  - LLM推理
  - 性能建模
  - Goodput
  - SLO
index_img: /img/bg5.png
excerpt: 在固定输入输出长度与 PD 一体串行假设下，仅用独立 Prefill 吞吐与 Decode 步长曲线建立稳态时间预算约束，定量求解 TPOT SLO 下的最大 QPS 上界。
mermaid: false
category_bar: true
published: true
---

## 1. 问题定义与最简假设边界

在线 LLM 推理的容量规划与性能优化中，最核心的一个定量问题是：**给定业务输入/输出长度和延迟 SLO，一套部署配置（硬件 + 并行策略 + 推理引擎）极限能承载多少 QPS？优化某个算子，最终能换来多少端到端 QPS 收益？**

直接靠全量端到端压测去扫参，成本高且难以归因；而一开始就把请求到达抖动、排队论、KV 换出和复杂调度全部塞进模型，又会掩盖最主干的资源守恒关系。本文先从**最简化的稳态基线模型**出发，用最少的两组实测性能数据，把 PD 一体场景下 SLO 约束的最大 QPS 上界算清楚。

### 1.1 变量定义

模型只依赖业务负载参数与两组可实测（或可由 Roofline MFU/MBU 估算）的基础性能特征：

| 变量 | 单位 | 含义 |
| :--- | :--- | :--- |
| $L_i$ | tokens/req | 平均（固定）输入 Token 数 |
| $L_o$ | tokens/req | 平均（固定）输出 Token 数 |
| $Q$ | req/s | 目标请求吞吐（QPS） |
| $T$ | s/token | 目标 TPOT SLO（每输出 Token 的时间预算） |
| $P$ | tokens/s | 独立 Prefill 吞吐速率 |
| $t_d(B)$ | s/step | 独立 Decode 在批大小 $\text{BS}=B$ 时的单 Step 耗时 |

### 1.2 核心假设与边界

为了把问题收敛到最简解析形式，本模型明确基于以下 5 条边界假设：

1. **PD 一体、串行执行**：Prefill 与 Decode 部署在同一组共享 GPU 上，同一时刻只执行 P 或 D，不考虑 P/D 计算重叠，也不计阶段切换与框架调度开销。
2. **固定长度、稳态无排队**：请求输入输出长度固定为 $(L_i, L_o)$，流量平稳均匀到达，系统处于稳态，不考虑突发流量导致的排队堆积与尾延迟波动。
3. **Prefill 吞吐线性恒定**：默认 Prefill 处于计算密集（Compute-Bound）区间，速率 $P$ 不随单次处理的 Token 数变化，因此单个请求的 Prefill 耗时严格等于 $L_i / P$。
4. **Decode 单步耗时仅取决于 BS（固定 KV 口径且不撞显存墙）**：在固定 $(L_i, L_o)$ 的稳态下，同时处于 Decode 阶段的 $B$ 条请求生成进度均匀分布，单请求平均 KV 长度恒为 $L_i + L_o/2$。只要实测 $t_d(B)$ 时将 KV 长度固定在这一均值口径，且 $B$ 未触碰显存 KV Cache 上限，Decode 性能就可以唯一表示为 $t_d(B)$。
5. **为什么暂不单独建模 TTFT？** 在均匀到达、串行无排队的稳态假设下，新请求的 TTFT 近似等于单次 Prefill 执行耗时 $L_i / P$（至多额外等待一个正在进行的 Decode Step）。这属于前置准入门槛：如果单请求独立 Prefill 耗时本身就无法满足 TTFT SLO，系统在任意正 QPS 下都不可行，无需进入后续吞吐求解。

## 2. 核心公式推导

在 1.2 节的稳态串行假设下，只需 4 步即可把业务负载 $(L_i, L_o, T)$ 与实测性能 $(P, t_d(B))$ 联立成一条封闭约束。

**① Prefill 占用的 GPU 时间比例**

系统每秒到达 $Q$ 个请求，共需处理 $Q L_i$ 个输入 Token。在恒定 Prefill 速率 $P$ 下，Prefill 占用的 GPU 时间比例为：

$$u_p = \frac{Q L_i}{P}$$

**② 目标 TPOT 边界下的平均 Decode BS**

按利特尔法则（Little's Law），每秒有 $Q$ 个请求进入 Decode 阶段；当实际 TPOT 恰好卡在目标上限 $T$ 时，单个请求在 Decode 阶段停留约 $L_o T$ 秒（首 Token 由 Prefill 产出，Decode 严格执行 $L_o - 1$ 步，常规输出长度下直接记作 $L_o$）。因此系统在 SLO 边界处的稳态平均批大小为：

$$B = Q L_o T$$

**③ 串行抢占下的有效 TPOT**

由于 P/D 串行共享同一组 GPU，每秒中有 $u_p$ 的时间被 Prefill 抢占，Decode 只能分到剩余的 $1 - u_p$ 时间片。因此 Decode 每推进一个 Step，对应的墙钟间隔（有效 TPOT）被拉长为：

$$\text{TPOT}_{\text{actual}} = \frac{t_d(B)}{1 - u_p}$$

**④ 联立得到时间预算约束**

要求有效 TPOT 不超过目标上限 $\text{TPOT}_{\text{actual}} \le T$，将 ①② 代入 ③：

$$\frac{t_d(Q L_o T)}{1 - \frac{Q L_i}{P}} \le T$$

移项整理，即得到整个最简模型最核心的时间预算不等式：

$$\underbrace{\frac{Q L_i}{P}}_{\text{Prefill 时间占比 } u_p} + \underbrace{\frac{t_d(Q L_o T)}{T}}_{\text{Decode 时间占比 } u_d} \le 1$$

> <small>**补充口径说明**：① **等价吞吐视角**：记 $\text{BS}=B$ 时的独立 Decode 吞吐为 $D(B) = B / t_d(B)$，代入 $B = Q L_o T$ 可得等价形式 $\frac{Q L_i}{P} + \frac{Q L_o}{D(Q L_o T)} \le 1$，本质是每秒输入/输出 Token 所需 GPU 时间之和不超过 1 秒。② **边界 vs 欠载**：在 $Q = Q_{\max}$ 处 $T_{\text{act}} = T$、$B = Q L_o T$ 严格成立；欠载（$Q < Q_{\max}$）时真实引擎不会空等，实际 $T_{\text{act}} < T$、$B_{\text{act}} < Q L_o T$，只要 $D(B)$ 随 $B$ 非递减，代入 $B = Q L_o T$ 检验该不等式依然是“存在满足 SLO 稳态解”的充要条件。③ **唯一解保证**：只要 $t_d(B)$ 随 $B$ 非递减，左侧关于 $Q$ 严格递增；满足前置条件 $t_d(1) \le T$ 时，在 $(0, P/L_i)$ 内存在唯一最大解 $Q_{\max}$，一维二分搜索保证收敛。</small>

## 3. 工程用法：从两组实测曲线到端到端 QPS 收益

实际工程中，不需要先搭起全量压测链路，只需要采集两组独立微基准数据——**独立 Prefill 吞吐 $P$** 与 **独立 Decode 步长曲线 $t_d(B)$**（KV 长度取 $L_i + L_o/2$），就能完成端到端容量估算与优化归因。

### 3.1 三个典型工程用法

给定业务负载 $(L_i, L_o, T)$ 后，模型对应三类高频工程动作：

1. **给定目标 $Q$：快速准入判定与优化缺口拆解**（无需扫全曲线）
   - 先算目标边界并发 $B = Q L_o T$、Prefill 占比 $u_p = Q L_i / P$，得到留给 Decode 的步长预算：
     $$t_d^{\text{target}} = T(1 - u_p)$$
   - 随后**只需在单一批大小 $B$ 处实测 $t_d(B)$** 并与 $t_d^{\text{target}}$ 对比：
     - 若 $t_d(B) \le t_d^{\text{target}}$：该配置满足目标 $Q$，可直接用于多方案（硬件/并行/量化）快速筛查；
     - 若 $t_d(B) > t_d^{\text{target}}$：差值 $\Delta t = t_d(B) - t_d^{\text{target}}$ 即为达标所需的精确优化缺口——可以分配给 Decode 压降 $\Delta t$，也可以折算为 Prefill 需腾出的时间占比 $\Delta u_p = \Delta t / T$（若 $u_p \ge 1$ 或 $t_d^{\text{target}} < t_d(1)$，则直接判定单靠优化 Decode 无法达标）。

2. **摸底容量上限：求最大吞吐 $Q_{\max}$**
   - 测出完整曲线 $t_d(B)$ 后，用一维二分搜索求解核心约束下的最大 QPS：
     $$Q_{\max} = \max\left\{Q : \frac{Q L_i}{P} + \frac{t_d(Q L_o T)}{T} \le 1\right\}$$

3. **评估 P / D 各自优化收益**
   - 提高 $P$（Prefill 优化）或下移 $t_d(B)$（Decode 优化），重新求解 $Q_{\max}$，即可定量比较两类优化的端到端 QPS 收益。

### 3.2 直观理解：两条线如何定出最大 $Q_{\max}$？

把 3.1 中用来对比的两个量画在同一张图上（横轴为流量 $Q$，同步对应稳态批大小 $B = Q L_o T$；纵轴为 Decode 单步耗时）：

1. **实际耗时线 $t_d(B)$（往上走）**：流量 $Q$（以及并发 $B$）越大，Decode 单步实际耗时越高。
2. **允许预算线 $t_d^{\text{target}} = T(1 - u_p)$（往下走）**：流量 $Q$（以及并发 $B$）越大，Prefill 抢占的时间比例 $u_p = Q L_i / P$ 越高，留给 Decode 的单步预算越少。

一条往上走（机器实际需要的时间），一条往下走（SLO 最多允许的时间），两者必然相交：

- **交点左边**：实际耗时 $<$ 允许预算，满足 TPOT SLO，还能继续加流量；
- **交点处**：实际耗时正好撞上允许预算，交点对应的横坐标就是最大吞吐 **$Q_{\max}$**；
- **交点右边**：实际耗时超过预算，两线之间的竖向差距就是 3.1 中要补齐的优化缺口 $\Delta t$。

在这个视角下，两类优化怎么生效也一目了然：

- **优化 Prefill（提高 $P$）**：让「允许预算线」掉得更慢（往上抬），交点右移，$Q_{\max}$ 提高；
- **优化 Decode（压低 $t_d$）**：让「实际耗时线」整体下移，交点同样右移，$Q_{\max}$ 提高。

{% raw %}
<div class="ai-widget" id="pd-budget-widget">
  <div class="ai-widget-header">
    <span class="ai-widget-badge">INTERACTIVE DIAGRAM</span>
    <span class="ai-widget-title">PD 一体时间预算交点：实际耗时线 vs 允许预算线</span>
  </div>
  <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.5rem;margin-bottom:0.75rem;">
    <div style="display:flex;flex-wrap:wrap;gap:0.4rem;" role="group" aria-label="视图切换">
      <button type="button" class="pd-mode-btn" data-mode="base" style="font-size:0.8rem;padding:0.3rem 0.65rem;border-radius:6px;border:1px solid var(--ai-accent);background:var(--ai-accent);color:#fff;cursor:pointer;font-weight:600;">基线交点</button>
      <button type="button" class="pd-mode-btn" data-mode="prefill" style="font-size:0.8rem;padding:0.3rem 0.65rem;border-radius:6px;border:1px solid var(--ai-card-border);background:var(--ai-card-surface);color:var(--ai-text-secondary);cursor:pointer;font-weight:500;">优化 Prefill (P +50%)</button>
      <button type="button" class="pd-mode-btn" data-mode="decode" style="font-size:0.8rem;padding:0.3rem 0.65rem;border-radius:6px;border:1px solid var(--ai-card-border);background:var(--ai-card-surface);color:var(--ai-text-secondary);cursor:pointer;font-weight:500;">优化 Decode (t_d -25%)</button>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:0.85rem;font-size:0.78rem;color:var(--ai-text-secondary);">
      <span style="display:inline-flex;align-items:center;gap:0.35rem;"><i style="display:inline-block;width:12px;height:2.5px;border-radius:2px;background:var(--ai-accent);"></i>实际耗时 t_d(B)</span>
      <span style="display:inline-flex;align-items:center;gap:0.35rem;"><i style="display:inline-block;width:12px;height:2.5px;border-radius:2px;background:var(--ai-warn);"></i>允许预算 T(1 − u_p)</span>
    </div>
  </div>
  <div style="width:100%;overflow-x:auto;background:var(--ai-card-surface);border:1px solid var(--ai-card-border);border-radius:8px;padding:0.5rem 0.5rem 0.25rem;margin-bottom:0.85rem;">
    <svg id="pd-budget-svg" viewBox="0 0 680 296" style="width:100%;min-width:520px;height:auto;display:block;user-select:none;" role="img" aria-label="PD 一体实际耗时线与允许预算线交点示意图"></svg>
  </div>
  <div class="ai-widget-metrics" style="margin-bottom:0;">
    <div class="ai-metric-box">
      <div class="ai-metric-label">最大吞吐 Q_max</div>
      <div class="ai-metric-value" id="pd-m-q">1.98 req/s</div>
      <div class="ai-metric-sub" id="pd-m-qsub">示例：L_i=2000, L_o=500, T=50ms</div>
    </div>
    <div class="ai-metric-box">
      <div class="ai-metric-label">边界稳态批大小 B*</div>
      <div class="ai-metric-value" id="pd-m-b">49.4</div>
      <div class="ai-metric-sub" id="pd-m-bsub">对应单步耗时 t_d* = 25.3 ms</div>
    </div>
    <div class="ai-metric-box">
      <div class="ai-metric-label">GPU 时间分配 u_p / u_d</div>
      <div class="ai-metric-value" id="pd-m-u">49% / 51%</div>
      <div class="ai-metric-sub" id="pd-m-usub">左侧绿色区域满足 TPOT ≤ T</div>
    </div>
  </div>
</div>
<script>
(function() {
  var root = document.getElementById("pd-budget-widget");
  if (!root) return;

  var Li = 2000, Lo = 500, T = 50, baseP = 8000;
  function tdAtQ(Q, scale) {
    var B = Q * Lo * (T / 1000);
    return scale * (14 + 0.12 * B + 0.0022 * B * B);
  }
  function budgetAtQ(Q, P) {
    return T * (1 - (Q * Li) / P);
  }
  function solve(P, scale) {
    var lo = 0, hi = P / Li;
    for (var i = 0; i < 60; i++) {
      var mid = (lo + hi) / 2;
      if (tdAtQ(mid, scale) <= budgetAtQ(mid, P)) lo = mid;
      else hi = mid;
    }
    var Q = (lo + hi) / 2;
    var B = Q * Lo * (T / 1000);
    var td = tdAtQ(Q, scale);
    var up = (Q * Li) / P;
    var ud = td / T;
    return { Q: Q, B: B, td: td, up: up, ud: ud };
  }

  var baseSol = solve(baseP, 1.0);
  var MODES = {
    base:    { P: baseP,       scale: 1.0,  note: "左侧绿色区域满足 TPOT ≤ T" },
    prefill: { P: baseP * 1.5, scale: 1.0,  note: "允许预算线向上抬升 → 交点右移" },
    decode:  { P: baseP,       scale: 0.75, note: "实际耗时线整体下移 → 交点右移" }
  };

  var W = 680, H = 296, padL = 56, padR = 24, padT = 28, padB = 54;
  var plotW = W - padL - padR, plotH = H - padT - padB;
  var maxQ = 4.4, maxY = 56;
  var sx = function(q) { return padL + (q / maxQ) * plotW; };
  var sy = function(y) { return padT + plotH - (y / maxY) * plotH; };

  function buildPath(fn, qEnd) {
    var d = "", steps = 60;
    for (var i = 0; i <= steps; i++) {
      var q = (qEnd * i) / steps;
      var y = fn(q);
      if (y < 0 || y > maxY) continue;
      d += (d ? " L " : "M ") + sx(q).toFixed(1) + " " + sy(y).toFixed(1);
    }
    return d;
  }

  function buildFeasible(P, scale, qStar) {
    var pts = [], steps = 40;
    for (var i = 0; i <= steps; i++) {
      var q = (qStar * i) / steps;
      pts.push(sx(q).toFixed(1) + "," + sy(budgetAtQ(q, P)).toFixed(1));
    }
    for (var j = steps; j >= 0; j--) {
      var q2 = (qStar * j) / steps;
      pts.push(sx(q2).toFixed(1) + "," + sy(tdAtQ(q2, scale)).toFixed(1));
    }
    return "M " + pts.join(" L ") + " Z";
  }

  function render(key) {
    var cfg = MODES[key];
    var sol = solve(cfg.P, cfg.scale);
    var svg = document.getElementById("pd-budget-svg");
    var xAxisY = sy(0), yT = sy(T);
    var qZero = Math.min(maxQ, cfg.P / Li);
    var baseQZero = Math.min(maxQ, baseP / Li);

    var grid = "";
    [0, 10, 20, 30, 40, 50].forEach(function(yt) {
      var yy = sy(yt);
      grid += '<line x1="' + padL + '" y1="' + yy + '" x2="' + (W - padR) + '" y2="' + yy + '" stroke="var(--ai-card-border)" stroke-width="1" ' + (yt === 0 ? "" : 'stroke-dasharray="3 4" opacity="0.7"') + '/>' +
              '<text x="' + (padL - 8) + '" y="' + (yy + 4) + '" text-anchor="end" fill="var(--ai-text-secondary)" font-size="12" font-family="var(--ak-mono)">' + yt + '</text>';
    });
    [0, 1, 2, 3, 4].forEach(function(qt) {
      var xx = sx(qt);
      var bt = Math.round(qt * Lo * (T / 1000));
      grid += '<line x1="' + xx + '" y1="' + padT + '" x2="' + xx + '" y2="' + xAxisY + '" stroke="var(--ai-card-border)" stroke-width="1" ' + (qt === 0 ? "" : 'stroke-dasharray="3 4" opacity="0.5"') + '/>' +
              '<text x="' + xx + '" y="' + (xAxisY + 16) + '" text-anchor="middle" fill="var(--ai-text-primary)" font-size="12" font-family="var(--ak-mono)">' + qt + '</text>' +
              '<text x="' + xx + '" y="' + (xAxisY + 31) + '" text-anchor="middle" fill="var(--ai-text-secondary)" font-size="11" font-family="var(--ak-mono)">BS=' + bt + '</text>';
    });

    var ghost = "";
    if (key === "prefill") {
      ghost = '<line x1="' + sx(0) + '" y1="' + yT + '" x2="' + sx(baseQZero) + '" y2="' + sy(budgetAtQ(baseQZero, baseP)) + '" stroke="var(--ai-warn)" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.45"/>' +
              '<circle cx="' + sx(baseSol.Q) + '" cy="' + sy(baseSol.td) + '" r="4" fill="var(--ai-text-secondary)" opacity="0.55"/>';
    } else if (key === "decode") {
      ghost = '<path d="' + buildPath(function(q) { return tdAtQ(q, 1.0); }, 3.85) + '" fill="none" stroke="var(--ai-accent)" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.45"/>' +
              '<circle cx="' + sx(baseSol.Q) + '" cy="' + sy(baseSol.td) + '" r="4" fill="var(--ai-text-secondary)" opacity="0.55"/>';
    }

    var qx = sx(sol.Q), qy = sy(sol.td);
    var arrow = "";
    if (key !== "base") {
      var x1 = sx(baseSol.Q), x2 = sx(sol.Q), ay = xAxisY - 12;
      arrow = '<line x1="' + (x1 + 2) + '" y1="' + ay + '" x2="' + (x2 - 4) + '" y2="' + ay + '" stroke="var(--ai-ok)" stroke-width="2" marker-end="url(#pd-arrow-ok)"/>' +
              '<text x="' + ((x1 + x2) / 2) + '" y="' + (ay - 6) + '" text-anchor="middle" fill="var(--ai-ok)" font-size="12" font-weight="600">Q_max 右移</text>';
    }

    svg.innerHTML =
      '<defs><marker id="pd-arrow-ok" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ai-ok)"/></marker></defs>' +
      grid +
      '<text x="' + (padL + plotW / 2) + '" y="' + (H - 5) + '" text-anchor="middle" fill="var(--ai-text-primary)" font-size="12" font-weight="600">目标流量 Q (req/s)（下方为对应稳态批大小 BS = Q·L_o·T）</text>' +
      '<text x="15" y="' + (padT + plotH / 2) + '" text-anchor="middle" fill="var(--ai-text-primary)" font-size="12" font-weight="600" transform="rotate(-90 15 ' + (padT + plotH / 2) + ')">Decode 单步耗时 (ms)</text>' +
      '<path d="' + buildFeasible(cfg.P, cfg.scale, sol.Q) + '" fill="var(--ai-ok)" opacity="0.14"/>' +
      '<text x="' + sx(sol.Q * 0.30) + '" y="' + (sy((T + tdAtQ(sol.Q * 0.30, cfg.scale)) / 2) + 4) + '" text-anchor="middle" fill="var(--ai-ok)" font-size="12" font-weight="600">可行区</text>' +
      '<line x1="' + padL + '" y1="' + yT + '" x2="' + qx + '" y2="' + yT + '" stroke="var(--ai-text-secondary)" stroke-width="1" stroke-dasharray="2 3" opacity="0.65"/>' +
      '<text x="' + (padL + 6) + '" y="' + (yT - 8) + '" fill="var(--ai-warn)" font-size="12" font-weight="600">T = 50 ms</text>' +
      ghost +
      '<line x1="' + sx(0) + '" y1="' + yT + '" x2="' + sx(qZero) + '" y2="' + sy(budgetAtQ(qZero, cfg.P)) + '" stroke="var(--ai-warn)" stroke-width="2.4" stroke-linecap="round"/>' +
      '<path d="' + buildPath(function(q) { return tdAtQ(q, cfg.scale); }, 4.1) + '" fill="none" stroke="var(--ai-accent)" stroke-width="2.6" stroke-linecap="round"/>' +
      '<line x1="' + qx + '" y1="' + yT + '" x2="' + qx + '" y2="' + qy + '" stroke="var(--ai-warn)" stroke-width="2" stroke-dasharray="4 3"/>' +
      '<line x1="' + qx + '" y1="' + qy + '" x2="' + qx + '" y2="' + xAxisY + '" stroke="var(--ai-accent)" stroke-width="2" stroke-dasharray="4 3"/>' +
      '<line x1="' + padL + '" y1="' + qy + '" x2="' + qx + '" y2="' + qy + '" stroke="var(--ai-text-secondary)" stroke-width="1" stroke-dasharray="3 3" opacity="0.65"/>' +
      '<text x="' + qx + '" y="' + (yT - 8) + '" text-anchor="middle" fill="var(--ai-text-primary)" font-size="12" font-weight="700">交点 Q_max=' + sol.Q.toFixed(2) + ' (BS=' + sol.B.toFixed(1) + ')</text>' +
      '<text x="' + (qx + 8) + '" y="' + ((yT + qy) / 2 + 4) + '" fill="var(--ai-warn)" font-size="12" font-weight="600">Prefill 抢占 u_p=' + Math.round(sol.up * 100) + '%</text>' +
      '<text x="' + (padL + 8) + '" y="' + (xAxisY - 10) + '" text-anchor="start" fill="var(--ai-accent)" font-size="12" font-weight="600">Decode 预算 t_d*=' + sol.td.toFixed(1) + 'ms</text>' +
      arrow +
      '<circle cx="' + qx + '" cy="' + qy + '" r="5.5" fill="var(--ai-accent)" stroke="var(--ai-card-surface)" stroke-width="2"/>';

    var pct = key === "base" ? "" : " (+" + (((sol.Q / baseSol.Q) - 1) * 100).toFixed(1) + "%)";
    document.getElementById("pd-m-q").innerHTML = sol.Q.toFixed(2) + ' req/s' + (pct ? '<span style="color:var(--ai-ok);font-size:0.85rem;margin-left:0.25rem;">' + pct + '</span>' : '');
    document.getElementById("pd-m-b").textContent = sol.B.toFixed(1);
    document.getElementById("pd-m-bsub").textContent = "对应单步耗时 t_d* = " + sol.td.toFixed(1) + " ms";
    document.getElementById("pd-m-u").textContent = Math.round(sol.up * 100) + "% / " + Math.round(sol.ud * 100) + "%";
    document.getElementById("pd-m-usub").textContent = cfg.note;
  }

  var btns = root.querySelectorAll(".pd-mode-btn");
  btns.forEach(function(b) {
    b.addEventListener("click", function() {
      btns.forEach(function(x) {
        x.style.background = "var(--ai-card-surface)";
        x.style.color = "var(--ai-text-secondary)";
        x.style.borderColor = "var(--ai-card-border)";
        x.style.fontWeight = "500";
      });
      b.style.background = "var(--ai-accent)";
      b.style.color = "#fff";
      b.style.borderColor = "var(--ai-accent)";
      b.style.fontWeight = "600";
      render(b.getAttribute("data-mode"));
    });
  });

  render("base");
})();
</script>
{% endraw %}

### 3.3 结合 Trace 评估算子优化空间

模型建好之后，配合单步 GPU Trace（拆出 Prefill 与 Decode 里 GEMM、Attention、通信、Elementwise 以及框架调度的耗时占比），就能很直接地评估每个算子的优化空间：把某个算子能省下的时间折算回 Prefill 吞吐 $P$ 或 Decode 步长曲线 $t_d(B)$，重新算一遍最大 QPS，就能看出优化哪一块对端到端吞吐的撬动最大，避免把精力耗在“局部加速好看、但对整体 QPS 贡献很小”的地方。

> **核心洞见：从最简模型直接看懂 PD 分离的吞吐优势**
>
> 在 PD 混合部署下，由于 Prefill 会抢占 $u_p$ 的 GPU 时间，留给 Decode 的单步耗时预算被迫压缩到 $t_d^{\text{target}} = T(1 - u_p) < T$，Decode 只能跑在偏小的批大小上；而在 **PD 分离架构**下，Decode 节点不再受 Prefill 抢占，**单步耗时可以直接顶满目标 TPOT（$t_d(B) \le T$）**，从而容忍更大的并发 BS、显著抬升计算强度——这正是 PD 分离性能优于 PD 混合的一大核心原因。

## 4. 模型局限与后续扩展方向

需要明确的是，本文给出的仍是**稳态平均性能模型**，不保证 P99 TPOT、TTFT 等尾延迟 SLO；实际线上验证仍需考虑请求到达波动、调度策略与 Prefill 阻塞。

以此为基线，后续计划围绕 4 个方向逐步补齐这套建模体系：

1. **基于硬件 Spec 与模型特征估算目标性能曲线**：在没有实测数据前，直接从 GPU 算力/显存带宽和模型计算、访存特征出发，推导出粗略的 Prefill 目标速率与 Decode 随 BS 变化的耗时曲线，用于新模型或新硬件的初步评估（这块细节较多，后续会拆解开来写）。
2. **PD 分离架构建模**：单从稳态吞吐公式看，PD 分离其实比 PD 一体更简单；但要贴近实际部署，还需补上 KV Cache 传输、Decode 显存预留等更复杂的约束。
3. **非固定输入/输出长度的影响边界**：放宽固定长度假设，分析真实业务中变长分布对模型预测结果的影响范围（这一块适合作为较早落地的下一步扩展）。
4. **真实系统中难以避免的损耗修正**：分析各类工程现实对建模结果的偏移——包括实际 Prefill 出现“小尾”导致算力吃不满、Prefill 与 Decode 之间的执行空泡、Decode CUDA Graph padding 带来的额外开销，以及其他难以避免的系统性能损失。
