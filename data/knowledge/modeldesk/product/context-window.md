---
document_id: product-context-window
title: 上下文窗口与输出上限
category: product
version: 1.0.0
tags: [context, max_tokens]
source: ModelDesk 模拟产品规范（原创）
---

# 上下文窗口与输出上限

上下文窗口统计输入、历史消息、工具结果和输出的总 token 预算。`md-chat-small` 为 32,000，`md-chat-pro` 为 128,000。`max_tokens` 只限制本次输出，不能让超长输入自动被接受。

处理上下文超限时，先删去无关历史和重复工具结果，再保留问题、必要证据和工具调用配对。不要把字符数当作精确 token 数；实际值以接口返回的 usage 为准。

