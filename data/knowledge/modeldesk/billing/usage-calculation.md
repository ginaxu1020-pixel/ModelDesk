---
document_id: billing-usage-calculation
title: Token 用量计算
category: billing
version: 1.0.0
tags: [input_tokens, output_tokens]
source: ModelDesk 模拟产品规范（原创）
---

# Token 用量计算

一次请求的用量以返回的 `usage.input_tokens + usage.output_tokens` 为基础。输入包括系统说明、用户消息、历史和工具结果；输出包括模型生成文本及可能的工具调用内容。`get_usage_statistics` 返回模拟累计值，不会访问真实供应商账单。缺少供应商 usage 的请求在本演示中标记未统计。

