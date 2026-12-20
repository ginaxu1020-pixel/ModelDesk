---
document_id: api-response-usage
title: 响应 usage 与请求 ID
category: api
version: 1.0.0
tags: [usage, request_id]
source: ModelDesk 模拟产品规范（原创）
---

# 响应 usage 与请求 ID

成功响应可包含 `usage.input_tokens`、`usage.output_tokens` 和 `request_id`。账单估算使用实际 usage；失败或缺失 usage 时标记“未报告”，不能按字符数假装精确结算。保留请求 ID 便于客服定位模拟记录，但不要在工单贴完整 API Key 或敏感消息。

