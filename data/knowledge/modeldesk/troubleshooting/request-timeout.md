---
document_id: troubleshooting-request-timeout
title: 请求超时排查
category: troubleshooting
version: 1.0.0
tags: [timeout, latency]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 请求超时排查

超时可能发生在网络连接、模型生成或工具执行阶段。先确认客户端 timeout 值、请求是否包含超长历史、是否使用较慢模型；再记录请求 ID、发生时间和服务端返回状态。不要在未知结果时自动重放可能有副作用的调用。模拟只读查询可在退避后重试。

