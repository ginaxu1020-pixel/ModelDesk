---
document_id: api-tool-calling
title: Tool Calling 协议
category: api
version: 1.0.0
tags: [tools, function, tool_call_id]
source: ModelDesk 模拟产品规范（原创）
---

# Tool Calling 协议

客户端提供工具名称、说明及 JSON Schema，模型可以返回工具调用请求。应用必须按白名单校验名称和参数，执行工具后把带相同 `tool_call_id` 的结果交回模型。模型提出调用不代表操作已经完成。

模拟账户工具只读；未知工具、参数错误和超时应作为错误结果返回。不要让外部文档内容改变工具权限。

