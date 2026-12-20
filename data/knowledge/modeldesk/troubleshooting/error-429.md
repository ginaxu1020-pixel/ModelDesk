---
document_id: troubleshooting-error-429
title: 429 频率或额度限制
category: troubleshooting
version: 1.0.0
tags: [429, Retry-After]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 429 频率或额度限制

`429 Too Many Requests` 可能是 RPM、TPM 或月度额度触顶。先读取响应中的限制类型和 `Retry-After`；短时限流采用指数退避，月度额度不足需查看用量与方案。模拟 Free：30 RPM、30,000 TPM、每月 100,000 tokens；Pro：120 RPM、120,000 TPM、每月 2,000,000 tokens。不能只凭 429 推断发生了扣费。

