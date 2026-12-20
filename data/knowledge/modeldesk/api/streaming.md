---
document_id: api-streaming
title: 流式输出
category: api
version: 1.0.0
tags: [stream, SSE]
source: ModelDesk 模拟产品规范（原创）
---

# 流式输出

请求参数 `stream=true` 可要求服务按事件逐段返回内容。客户端应持续读取直到结束事件，处理中断时不能把已收到的片段当作完整答复。流式接口仍受同一模型、额度和权限规则约束。

```json
{"model":"md-chat-small","messages":[{"role":"user","content":"你好"}],"stream":true}
```

