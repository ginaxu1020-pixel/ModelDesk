---
document_id: troubleshooting-context-overflow
title: 上下文超限处理
category: troubleshooting
version: 1.0.0
tags: [context, max_tokens]
source: ModelDesk 原创整理；HTTP 语义参考 RFC 9110
---

# 上下文超限处理

若服务提示上下文超限，检查 `messages`、检索片段、工具结果及 `max_tokens` 是否共同超过模型窗口。`md-chat-small` 为 32,000 tokens，`md-chat-pro` 为 128,000 tokens。优先去除重复历史，保留最近问题和关键证据；仍超限可选择更大窗口模型。提高 `max_tokens` 会占用更多窗口，不会修复输入过长。

