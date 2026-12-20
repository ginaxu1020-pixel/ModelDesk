---
name: OpenRouter Credits与用量核验规范
description: OpenRouter Credits与用量核验规范的场景补充规范
keywords: Credits,credit,余额,预算,计费,费用,价格,成本,用量,Token,账单,balance,budget,billing,pricing,cost,usage
agents: billing
enabled: true
---

# OpenRouter Credits与用量核验规范

- 先区分账户余额、Key预算、Token用量和模型价格；这些量不能互相替代，限流现象不代表余额耗尽。
- 官方账户余额接口为GET /api/v1/credits（需相应账户权限）；GET /api/v1/key是Key支出、限额与预算，不返回账户总余额。模拟工具与这些真实接口不是一回事。
- 不能用模拟账户余额证明用户真实请求的资金状态；限流字段缺失或余额充足均不能独立确认具体限流根因。
- 余额或Key预算用账户状态工具，周期和输入输出Token用用量工具；保留币种、单位、统计周期和观测时间。
- 费用解释依据对应模型及官方计量说明；缺模型价格或使用量时列出计算所需字段，不给确定金额。
- 有余额但请求失败时分别核对余额和Key预算，再结合错误响应区分技术限制；无观测数据时不声称已核实真实限流。
- 比较Token、金额及预算时明确统计口径，不把Token数量称为货币余额，不把估算当实际账单。
- 只回答费用领域能核实的部分；资金争议或真实账户操作说明官方处理路径，并整理已知事实与未确认项。
