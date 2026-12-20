---
name: OpenRouter API与SDK排查规范
description: OpenRouter API与SDK排查规范的场景补充规范
keywords: API,SDK,Authorization,Bearer,认证,鉴权,请求,参数,流式,工具调用,函数调用,报错,错误,超时,限流,RPM,TPM,base_url,401,402,403,429,500,503,streaming,tool calling,function calling,error,timeout,parameter,rate limit,integration
agents: technical
enabled: true
---

# OpenRouter API与SDK排查规范

- 认证问题区分请求头格式、运行环境配置与服务响应；使用脱敏请求核对，避免直接断定单一根因。
- 认证兼容方式保留SDK与凭据类型限定：官方x-api-key说明针对Anthropic SDK客户端的API key，不能泛化为所有凭据和客户端。
- provider_code等可选字段缺失不能独立证明平台侧根因；保留when available与路由开关条件。不替费用角色拒绝可由其完成的模拟查询。
- SDK接入核对SDK名称和版本、base_url、模型ID及最小请求；区分SDK接口与服务端参数。
- 参数错误对照接口参数名、类型、模型支持和响应体，保留精确错误码、request_id和请求时间。
- Streaming区分连接建立、增量解析和中途错误；核对结束事件和错误事件处理。
- Function/Tool Calling区分工具Schema、模型返回调用、应用执行和结果回传，核对调用ID；返回调用不等于实际执行成功。
- 错误排查依据官方说明与响应metadata；429侧重频率及重试条件，不能仅凭该码认定余额不足；Credits及预算依据交费用领域核对。
- 重试前确认幂等性及是否已产生结果，避免无限重试；每步说明预期观察及下一步，不机械重复已做检查。
- 需平台日志或持续生产故障时整理模型、时间、脱敏响应与已做检查用于交接。
