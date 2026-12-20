---
document_id: api-chat-completions
title: Chat Completion 请求
category: api
version: 1.0.0
tags: [messages, model, max_tokens]
source: ModelDesk 模拟产品规范（原创）
---

# Chat Completion 请求

模拟聊天端点为 `POST /v1/chat/completions`。请求至少包含精确模型 ID 与 `messages` 数组；每条消息含 `role` 和 `content`。`max_tokens` 为输出上限。

```json
{"model":"md-chat-small","messages":[{"role":"user","content":"如何查看额度？"}],"max_tokens":512}
```

返回 `usage.input_tokens` 与 `usage.output_tokens` 时可用于成本估算，缺失时不得编造用量。

