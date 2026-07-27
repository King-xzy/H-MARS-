# Judge Prompt Contract

JudgeAgent 使用 `JudgeContextBuilder` 构造经过压缩的裁决上下文。正式输入合同包含：

- `best_plan`
- `game_summary`
- `rule_summary`
- `candidate_plans`
- `agent_votes`
- `debate_arguments`
- `optimization_history`

其中 `candidate_plans` 仅包含候选摘要和关键指标；`agent_votes`、`debate_arguments`
与 `optimization_history` 分别提供结构化投票、辩论证据和既有优化历史。完整路径、地图、
仿真帧和其他大型对象不进入 Judge Prompt。

该合同替代旧版仅传递 `a2a_opinions` 的调用方式。任何调用方缺少上述必需字段时，
`PromptTemplate.render()` 必须抛出 `ValueError`，不得静默补造裁决证据。
