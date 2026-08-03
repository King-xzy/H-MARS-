# 第三章可信对比与消融控制

本文件描述用于论文第三章的执行约束。它们不修改 `GameScoring` 公式，也不允许通过更换评价权重制造优化增益。

## 候选策略与真实溯源

研究候选集包括：

- `nearest_greedy`
- `auction_based`
- `ortools_cp_sat`
- `game_balanced`
- `deadline_aware`
- `energy_reserve`
- `minmax_load`
- `local_search_repair`

每个候选必须记录 `requested_strategy`、`actual_strategy`、求解器状态、fallback状态、求解耗时和 `assignment_fingerprint`。若OR-Tools不可用，普通运行可明确回退为拍卖方案；研究运行默认启用strict solver并立即失败，禁止把回退结果统计为CP-SAT。

当候选数超过深度评价预算时，系统先保留零未分配候选，再使用MRTA阶段的Pareto非支配关系和实际策略多样性预选。研究处理默认评价所有结构唯一的候选，不按MRTA内部总分简单截断。

## M0--M4处理

| 处理 | 含义 |
|---|---|
| M0 | 传统候选与固定评价器；Dispatcher只执行算法工具链，不执行Agent/LLM决策 |
| M1 | 仅Dispatcher决策角色；允许参数指令和确定性重算 |
| M2 | 多Agent候选评价与博弈，但禁止执行指令和重生成 |
| M3 | 多Agent参数指令、白名单校验和确定性重生成 |
| M4 | M3加结构化动作与完整算法验证 |

`ExperimentTreatment`会写入运行metadata。`strict_role_ablation=true`时，禁用角色在Graph节点执行前替换为no-op参与者，不调用LLM、不发布意见；Dispatcher在M0仍需执行传统算法，以保证基线有调度结果。运行证据同时记录配置角色、实际LLM调用Agent和实际意见角色。

## 结构化动作边界

允许的结构化动作只有：

- `REASSIGN_TASK`
- `SWAP_TASK_ORDER`
- `INSERT_CHARGE`
- `SET_MAPF_PRIORITY`

LLM输出只作为动作提案。`OptimizationActionValidator`校验计划版本、任务、机器人、载重、电量、充电位置和取值范围；`OptimizationActionExecutor`只修改计划副本。动作在MRTA候选生成后、MAPF之前应用，随后必须重新执行MAPF、Traffic、Charging、RuleRAG、HardConstraint和GameScoring。最终方案未改善或出现硬违规时，OptimizationLoop恢复上一份stage cache。

## 固定评价器

研究处理强制 `freeze_evaluation_weights=true`：

- 拒绝所有 `game_scoring.*` 优化指令；
- 禁止LLM adjusted score参与候选选择；
- 优化前后使用同一 `GameScoringConfig`；
- 主结果首先比较硬可行率、完成率、碰撞、能源失败和截止期，再报告canonical score。

评分权重变化只能作为独立敏感性分析，不能作为M0--M4主对比。

## 独立数据集

RuleRAG默认读取当前数据集的 `<data_dir>/rules.md`。如需冻结规则版本，可通过 `optimization_profile.rules_path`显式覆盖。不得让独立地图实验静默读取 `data/sample/rules.md`。

