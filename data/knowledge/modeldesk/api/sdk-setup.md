---
document_id: api-sdk-setup
title: SDK 接入示例
category: api
version: 1.0.0
tags: [SDK, timeout, retry]
source: ModelDesk 模拟产品规范（原创）
---

# SDK 接入示例

客户端应配置模拟平台 base URL、密钥、超时和有限重试。对 `429` 读取 `Retry-After` 后退避；对鉴权 `401` 不盲目重试。请求中若包含有副作用的外部操作，必须有幂等键。

```python
client = Client(base_url="https://api.modeldesk.example/v1", api_key=key, timeout=15)
response = client.chat(model="md-chat-small", messages=messages)
```

`Client` 是说明性伪代码，非本仓库已发布 SDK。

