---
document_id: troubleshooting-error-401
title: 401 鉴权失败
category: troubleshooting
version: 1.0.0
tags: [401, Unauthorized]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 401 鉴权失败

`401 Unauthorized` 表示请求没有通过身份认证。排查顺序：确认请求头为 `Authorization: Bearer ...`；确认密钥未为空、未过期；检查代理是否删除请求头。不要把密钥发给客服。若已轮换密钥，更新服务端配置后重试。401 与额度不足不同，增加额度不能修复无效密钥。

