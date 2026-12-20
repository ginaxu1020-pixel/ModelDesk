---
document_id: product-model-selection
title: 模型选择指南
category: product
version: 1.0.0
tags: [latency, model]
source: ModelDesk 模拟产品规范（原创）
---

# 模型选择指南

简单 FAQ、意图分类和标准格式输出优先使用 `md-chat-small`；需要综合多篇资料、排查复杂 API 问题时选择 `md-chat-pro`。检索向量使用 `md-embed-v1`，不能把它用于聊天接口。

| 场景 | 建议模型 | 原因 |
|---|---|---|
| 高频客服问答 | md-chat-small | 成本较低 |
| 多步骤分析 | md-chat-pro | 上下文窗口较大 |
| 文档检索索引 | md-embed-v1 | 专用于向量 |

