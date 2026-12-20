---
document_id: api-authentication
title: API 鉴权
category: api
version: 1.0.0
tags: [Authorization, 401]
source: ModelDesk 模拟产品规范（原创）
---

# API 鉴权

模拟接口使用 `Authorization: Bearer <API_KEY>` 请求头。密钥应放在服务端环境变量，不能写进前端代码、日志或工单。缺失或无效密钥返回 `401`；有效密钥没有资源权限返回 `403`。

```bash
curl -H 'Authorization: Bearer $MODELDESK_API_KEY' https://api.modeldesk.example/v1/models
```

`api.modeldesk.example` 为文档占位域名，不能视为真实服务地址。

