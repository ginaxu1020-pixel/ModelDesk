---
document_id: troubleshooting-error-503
title: 503 服务暂不可用
category: troubleshooting
version: 1.0.0
tags: [503, Retry-After]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 503 服务暂不可用

`503 Service Unavailable` 表示当前服务无法处理请求，可能伴随 `Retry-After`。客户端可有限重试并增加退避时间；连续失败时提交请求 ID 与时间。该错误不证明账户被停用，也不构成模拟平台的 SLA 赔付依据。

