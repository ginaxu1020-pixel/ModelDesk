---
document_id: billing-quota-and-limits
title: 模拟额度与限流
category: billing
version: 1.0.0
tags: [quota, RPM, TPM]
source: ModelDesk 模拟产品规范（原创）
---

# 模拟额度与限流

账户用量通过 `get_usage_statistics` 查询，方案限制通过 `get_rate_limit` 查询。Free 月度额度 100,000 tokens，30 RPM、30,000 TPM；Pro 月度额度 2,000,000 tokens，120 RPM、120,000 TPM。RPM 是一分钟请求次数，TPM 是一分钟 token 数，月度额度跨自然月重置。三者任一触顶都可能拒绝新请求。

