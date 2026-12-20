---
document_id: faq-technical-faq
title: API 常见问题
category: faq
version: 1.0.0
tags: [API, SDK, 401, 429]
source: ModelDesk 模拟产品规范（原创）
---

# API 常见问题

问：接口返回 401？答：检查 Bearer 请求头与密钥，不要发送密钥给客服。问：返回 429？答：先分辨 RPM、TPM 和月度额度，再按 `Retry-After` 退避。问：模型回复慢？答：记录请求 ID、模型与超时设置，检查历史和工具结果长度。

