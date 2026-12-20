---
document_id: product-availability
title: 服务可用性与边界
category: product
version: 1.0.0
tags: [503, status]
source: ModelDesk 模拟产品规范（原创）
---

# 服务可用性与边界

状态页与接口错误码用于判断当前请求是否成功。`503` 表示服务暂不可用，`500` 表示处理异常；不能从一次失败推断全平台故障。模拟平台没有真实 SLA 或赔付承诺。遇到多次 `503`，记录请求 ID、时间、区域和调用模型并提交人工核验。

