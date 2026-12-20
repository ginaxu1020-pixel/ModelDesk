---
document_id: product-api-versioning
title: API 版本与兼容
category: product
version: 1.0.0
tags: [v1, endpoint]
source: ModelDesk 模拟产品规范（原创）
---

# API 版本与兼容

本项目示例接口统一使用 `/v1` 前缀。客户端应固定 API 版本，不要依赖未说明字段。新增可选响应字段一般不影响已有客户端；删除字段或改变字段含义需要版本迁移。示例代码仅说明模拟平台协议，不代表已部署公网服务。

