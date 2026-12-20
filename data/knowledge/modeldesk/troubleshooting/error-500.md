---
document_id: troubleshooting-error-500
title: 500 服务端异常
category: troubleshooting
version: 1.0.0
tags: [500, request_id]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 500 服务端异常

`500 Internal Server Error` 表示服务器处理失败。记录 `request_id`、时间、端点和模型，先检查响应是否明确失败，再按幂等性决定是否重试。不要在工单附带完整密钥。若同一操作可能产生副作用，应先查询结果，避免重复执行。

