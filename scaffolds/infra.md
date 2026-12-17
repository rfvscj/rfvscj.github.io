---
title: {{ title }}
date: {{ date }}
updated:
categories:
  - 推理调度与引擎
tags:
  - LLM推理
  - 调度架构
index_img: /img/bg4.png
excerpt: 一句话界定本文解决的系统问题、核心约束指标（如 TTFT/TPOT/Goodput）与关键机制结论（40~80 字）。
mermaid: true
category_bar: true
published: false
---

## 问题定义与系统边界

说明该机制所处的系统层级（调度控制面 / KV 显存池 / 单卡 Kernel / 跨机传输）、上游输入与需要满足的 SLO 约束。

## 定量瓶颈建模

优先先算清楚物理账（算力 FLOPs、HBM 容量与带宽、NVLink/RDMA 带宽、CPU 控制面延迟）：

| 维度 | 物理上限 / 负载特征 | 瓶颈表现 |
| :--- | :--- | :--- |
| 计算 (Compute) | | |
| 访存 (Memory / KV) | | |
| 通信 / 控制面 | | |

## 核心机制与状态流转

```mermaid
flowchart LR
    Req["Request Arrival"] --> Sched["Scheduler"]
    Sched --> Exec["Engine Worker"]
```

## 工程权衡与 Corner Cases

- **收益边界**：在什么负载（Batch Size、序列长度分布、前缀命中率）下有效，什么负载下退化？
- **代价与副作用**：引入了哪些额外开销（碎片、抢占重算、通信抖动、CPU 调度耗时）？

## 关键结论 Checklist

- 
