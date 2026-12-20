---
document_id: api-request-parameters
title: 常用请求参数
category: api
version: 1.0.0
tags: [temperature, top_p, max_tokens]
source: ModelDesk 模拟产品规范（原创）
---

# 常用请求参数

`model` 指定模型，`messages` 提供上下文，`max_tokens` 设输出上限，`temperature` 调整采样随机性，`stream` 控制流式返回。先固定 `model` 和 `max_tokens` 做可重复实验，再调整采样参数。遇到参数校验错误，应核对类型、范围和拼写；不要把 `max_tokens` 误认为输入上限。

