# LLM Client Design

## 1. LLMClient 在 H-MARS 中的位置

LLMClient 位于大模型多智能体协作博弈层，为后续 DispatcherAgent、TrafficSafetyAgent、RuleRAGAgent、JudgeAgent 和 ReportAgent 提供统一模型调用入口。

## 2. 为什么不能让每个 Agent 自己写 API 请求

分散 API 请求会造成 Prompt 散落、日志不统一、错误处理不一致和密钥泄露风险。统一 LLMClient 可以集中处理 schema、fallback、trace 和结构化解析。

## 3. LLMMessage

`LLMMessage` 是 chat-style 消息，包含 role、content、name 和 metadata。

## 4. LLMRequest

`LLMRequest` 包含 request_id、model、messages、temperature、max_tokens、response_format 和 metadata。

## 5. LLMResponse

`LLMResponse` 包含 request_id、provider、model、content、success、error、usage、raw_response、metadata 和 timestamp。

## 6. MockLLMClient

`MockLLMClient` 离线、确定性生成输出。JudgeAgent 返回合法 JSON，ReportAgent 返回 markdown 摘要，RuleRAGAgent 返回规则合规解释。

## 7. OpenAICompatibleLLMClient

`OpenAICompatibleLLMClient` 使用 `requests` 调用 `{base_url}/chat/completions`。缺少 API key 或 base URL 时不发请求，返回结构化失败响应。

## 8. LLMClientFactory

`LLMClientFactory` 根据 provider 创建 mock 或 openai_compatible client。默认 provider 是 mock，未知 provider fallback 到 mock。

## 9. PromptTemplate

`PromptTemplate` 管理 system_prompt、user_template、required_variables 和 output_format，使用简单 `{variable}` 渲染。

## 10. PromptManager

`PromptManager.create_default()` 注册 dispatcher、order_priority、robot_resource、traffic_safety、charging_resource、rule_rag、judge 和 report prompts。

## 11. 各 Agent Prompt

每个 prompt 都描述 Agent 角色、输入证据、输出要求，并要求不要编造未提供数据。Judge prompt 要求输出合法 JSON。

## 12. Structured output parsing

`parse_json_response` 支持纯 JSON、markdown JSON 代码块和文本中的 JSON 对象。解析失败返回 `StructuredLLMResult(success=False)`。

## 13. LLMTraceLogger

`LLMTraceLogger` 记录 request_id、provider、model、prompt_summary、response_summary、success、error 和 duration，不保存完整超长 prompt，也不保存 API Key。

## 14. AgentLLMService

`AgentLLMService` 用 prompts、client、structured parser 和 trace logger 生成 Judge decision、Report summary 和 RuleRAG explanation。

## 15. 接入 A2A opinions

Judge prompt 接收 A2A opinions 摘要，用于解释支持、反对、建议和裁决证据。

## 16. 接入 RuleRAG result

Rule summary 和 violations 会进入 RuleRAG prompt 和 Judge prompt，帮助说明合规风险。

## 17. 接入 GameScoring result

Game scoring summary 提供 best_score、best_strategy、Pareto 和 balance 证据，JudgeAgent 基于这些字段输出决策解释。

## 18. 接入后续 LangGraph

LangGraph 节点可复用 `AgentLLMService.run_prompt()`，每个 Agent 节点只关心 prompt_name、variables 和 response_format。

## 19. 为什么没有 API Key 也可以跑通系统

默认配置使用 `MockLLMClient`。即使选择 openai_compatible 且缺少配置，AgentLLMService 也会 fallback 到 MockLLM，保证离线验收可运行。
