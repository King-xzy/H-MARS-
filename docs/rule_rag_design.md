# Rule RAG Design

## 1. Rule RAG 在 H-MARS 中的位置

Rule RAG 位于仓储业务规则层和大模型多智能体协作博弈层之间。它把 `rules.md` 中的人类规则转为可检索、可检查、可保存的结构化证据。

## 2. 为什么调度系统需要规则检索

路径最短或评分最高的方案不一定符合仓储规则。规则检索让系统在最终裁决前检查低电量、故障机器人、载重、易碎品、窄通道、充电优先级、拥堵惩罚和重规划触发条件。

## 3. rules.md 如何加载

`RuleLoader` 从本地 `data/sample/rules.md` 读取 UTF-8 文本，生成 `RuleDocument`，并记录 file_size 和 line_count。

## 4. RuleDocument

`RuleDocument` 保存 document_id、source_path、title、raw_text 和 metadata，是规则切分的输入。

## 5. RuleChunk

`RuleChunker` 按 markdown bullet 切分规则，生成 rule_id、text、keywords、rule_type、severity 和 metadata。rule_type 包括 battery、robot_status、payload、fragile、priority、fairness、traffic、charging、congestion、replanning 和 general。

## 6. RuleRetriever

`RuleRetriever` 使用关键词和 token overlap 做轻量本地检索，不依赖 FAISS、向量数据库或网络 API。它支持自由文本检索、按 rule_type 检索，以及从 SchedulePlan metrics 构造查询。

## 7. RuleChecker

`RuleChecker` 根据真实 `SchedulePlan`、`WarehouseState`、`Task` 和检索规则执行规则违反检测。

## 8. RuleViolation

`RuleViolation` 记录 rule_id、rule_type、severity、plan_id、robot_id、task_id、description、evidence、recommended_action 和 confidence。

## 9. RuleCheckResult

`RuleCheckResult` 汇总 retrieved_rules、violations、compliance_score、violation_count、critical_violation_count、warning_count、summary 和 explanation。

## 10. RuleRAGService

`RuleRAGService` 是统一入口，负责加载规则、构造查询、检索规则、检查方案、写回 plan.metrics/violations/explanation，并汇总多方案结果。

## 11. rule_rag_tool

`rule_rag_tool` 是 MCP 风格工具，输入 plans、state、tasks、rules_path 和 top_k，输出 checked_plans、rule_check_results、summary 和 saved_path。

## 12. rule_rag_tool 为什么要在 game_scoring_tool 之前

GameScoring 需要读取 `rule_compliance_score`、`rule_violation_count` 和 `rule_critical_violation_count`，因此规则检查必须在综合评分之前完成。

## 13. RuleRAGAgent 如何给出 opinion

`OpinionBuilder.build_rule_rag_opinion` 读取规则合规指标：critical violation 存在时 oppose，有普通 violation 时 suggest，高合规时 support，并生成 `source_type=rule_retrieval` 的证据。

## 14. 接入后续 LLMClient

后续 LLMClient 可以读取 RuleCheckResult 和 EvidenceReference 做自然语言解释，但规则检索和违规判定本身保持确定性。

## 15. 接入后续 LangGraph

LangGraph 可以把 `rule_rag_tool` 作为 ToolNode，把 RuleRAGAgent opinion 作为图状态里的结构化消息，供 JudgeAgent 聚合。

## 16. 服务 JudgeAgent 和 ReportAgent

JudgeAgent 使用规则合规分数参与裁决，ReportAgent 使用 RuleViolation 和 RuleCheckResult 输出审计报告。
