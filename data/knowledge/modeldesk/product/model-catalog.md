---
document_id: product-model-catalog
title: 模型目录
category: product
version: 1.0.0
tags: [模型选择, 型号]
source: ModelDesk 模拟产品规范（原创）
---

# 模型目录

ModelDesk 提供三个模拟模型：`md-chat-small` 适合日常问答，`md-chat-pro` 适合复杂推理，`md-embed-v1` 仅生成检索向量。模型 ID 是请求参数 `model` 的精确值，大小写不可变。聊天模型只处理文本；本版不提供图像、语音和训练接口。

| 模型 | 用途 | 上下文窗口 | 单次最大输出 |
|---|---|---:|---:|
| md-chat-small | 快速客服与分类 | 32,000 tokens | 4,096 tokens |
| md-chat-pro | 复杂技术分析 | 128,000 tokens | 8,192 tokens |
| md-embed-v1 | 文本向量化 | 不适用 | 不适用 |

