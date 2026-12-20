---
document_id: troubleshooting-error-403
title: 403 权限不足
category: troubleshooting
version: 1.0.0
tags: [403, Forbidden]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 403 权限不足

`403 Forbidden` 表示请求已识别身份，但没有访问目标资源的权限。检查模型是否在模拟订阅方案范围内、账户是否被冻结、组织角色是否允许调用。不要通过重复请求或更换模型 ID 猜测权限；使用只读账户状态工具核实后说明下一步。

