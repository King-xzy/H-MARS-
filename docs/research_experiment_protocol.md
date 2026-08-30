# H-MARS 硕士论文研究实验预注册协议

## 1. 研究目的与边界

本协议用于检验两项递进研究问题：

1. 在多约束智能仓储中，异构智能体的可执行协作是否优于传统候选选择、单智能体以及“只评价不执行”的多智能体方案。
2. 在多目标冲突和动态事件中，多轮博弈与带跨边界安全验证的自适应重规划，是否能在不降低安全性的前提下提高恢复质量。

项目是实验平台。输入为确定性生成、经过可达性验证的仓储场景，不声明为物理仓库实测数据。所有结果必须由当前 Git 提交真实执行得到。

## 2. 禁止的数据处理方式

- 不得修改 GameScoring 权重或评价阈值来提高处理组得分。
- 不得把 CP-SAT 的拍卖 fallback 记为 CP-SAT。
- 不得把 mock、local 或 fallback 结果记为真实 LLM。
- 不得删除失败、超时、负结果或异常值；排除必须依据预先规定的完整性条件并报告数量。
- 不得根据最终测试集结果继续调参。若测试后修改方法，必须创建新版本、新 campaign，并将原结果保留为失败实验。
- 不得只报告最优随机种子。

## 3. 数据划分

布局：

- `sparse_wide`
- `parallel_standard`
- `dense_narrow`
- `multi_resource`
- `asymmetric_bottleneck`

负载：

- `balanced`
- `deadline_pressure`
- `energy_pressure`
- `congestion_pressure`
- `mixed_risk`

规模：

- 8 台机器人、40 个订单；
- 12 台机器人、60 个订单；
- 16 台机器人、80 个订单。

种子与用途：

- 开发集：11、23，仅使用中等规模，用于定位实现缺陷；
- 验证集：37，使用全部规模，用于决定方法是否达到冻结条件；
- 最终测试集：41、53、67，使用全部规模，在算法冻结后一次性运行。

开发集与验证集的任何结果不能替代最终测试结果。正式论文主结论使用最终测试集；开发和验证过程作为方法形成过程及失败分析保存。

## 4. 第三章处理组

### 4.1 传统算法基线

- A0：最近邻；
- A1：拍卖分配；
- A2：真实 CP-SAT；
- A3：game-balanced；
- A4：deadline-aware；
- A5：energy-reserve；
- A6：minmax-load；
- A7：local-search-repair。

所有候选必须经过相同的 MAPF、Traffic、Charging、RuleRAG、HardConstraint 和固定 GameScoring 评价。不得在统一评价前按内部 MRTA 分数淘汰安全候选。

### 4.2 协作消融

- M0：传统候选生成与固定评价，无 Agent；
- M1：纯 DispatcherAgent，可执行经过验证的结构化动作；必须关闭
  OptimizationAdvisor，实际启用组件与跳过组件写入 case 证据；
- M2：全部专业 Agent 评价，但禁止执行指令；
- M3：全部专业 Agent、OptimizationAdvisor、参数指令与重算；
- M4：完整协作，允许参数指令和结构化动作，并执行验证、重算与回滚。

逐角色消融从 M4 分别移除：

- DispatcherAgent；
- OrderPriorityAgent；
- RobotResourceAgent；
- TrafficSafetyAgent；
- ChargingResourceAgent；
- RuleRAGAgent；
- OptimizationAdvisor；
- ParameterValidator。

Judge 负责融合与裁决，Report 负责证据汇总，不把二者伪装成与专业评价 Agent 同质的优化贡献。

角色与组件消融使用独立 `ablation` phase。每个处理采用唯一
`analysis_treatment_id`（例如 `M4@traffic_safety`），不得以 `M4`
覆盖不同消融。该 phase 使用独立场景块并同时注册未消融 M4 参考。

## 5. 第四章处理组

### 5.1 博弈消融

- G0：各专业 Agent 独立完成 Round 0 候选评价，随后由一个中央 Judge 在硬可行性保护下完成一次候选选择；
- G1：独立评价后的多数投票；
- G2：单轮效用聚合；
- G3：定向质疑与回应；
- G4：折中指令集生成；
- G5：完整多轮博弈、Judge、可执行优化与安全验证。

G0 的“无博弈”不等于“无 Agent”。各专业 Agent 的独立意见作为可见证据进入
中央 Judge 上下文，但 Agent 之间不得发生 Round 1 质疑与回应，不得进行效用聚合
或多数投票强制选择，不得生成 Round 2 折中提案，也不得向 OptimizationLoop 传递
可执行 Debate guidance。中央 Judge 仅执行一次带硬可行性保护的候选裁决；其裁决
消息属于中央选择结果，不构成 Agent 间 Round 3 博弈。纯算法、没有专业 Agent
评价的对照组是 M0，禁止将 G0 与 M0 合并或互换标签。

完整 M4 已包含 G5 的全部生产链路，因此二者不是独立处理。实验只执行
一次 M4；G5 作为带来源 case、输入哈希和输出哈希的只读证据别名进入
博弈统计。验证集、最终测试集和 LLM 矩阵不得把 M4/G5 重复执行后当成
两个独立样本。

Round 2 只有在确定性执行器生成并验证新计划后，才能称为“折中方案”；只生成新字符串 ID 不计作新方案。

### 5.2 动态重规划消融

- D0：无事件静态参考；
- D1：有事件、不重规划；
- D2：全局重规划；
- D3：历史局部重规划，仅用于故障基线；
- D4：带保留计划后缀预约和合并安全守卫的局部重规划；
- D5：D4 自适应扩展影响域，仍失败时回退全局重规划。

任何被应用的新计划都必须重新验证任务唯一性、机器人时间区间、路径连续性、顶点冲突、边交换、持久障碍、共享资源容量、电量与规则约束。

## 6. LLM 分层实验

从最终测试集预先固定 25 个中等规模场景：5 种布局 × 5 种负载，每个场景使用同一个未参与开发的种子。分别运行：

- `mock`
- `fast_real`
- `full_real`

每种模式重复 3 次。算法输入、候选预算、温度配置与固定评价器一致。真实 LLM 运行必须保存 provider、model、prompt hash、上下文 hash、finish reason、token、重试、fallback 和耗时，不保存 API Key。

若 `full_real` 预实验显示时间或费用超出可执行预算，只能在论文中缩小并明确说明样本范围，不能用 `fast_real` 或 mock 补写为 full_real。

## 7. 主要评价指标

指标优先级：

1. 硬可行率；
2. 任务完成率与未分配任务数；
3. 真实运行时碰撞、边交换与能源失败；
4. 截止期满足率及迟到量；
5. 固定权重下 canonical score；
6. 路径效率、负载标准差与峰值负载；
7. 结构变化量：任务迁移、序列变化、充电插入、路径优先级变化；
8. 重规划成功率、恢复时间和计算耗时；
9. LLM 调用、Token 与运行成本。

低电量预警机器人数量与能源执行失败数量必须分开统计。拥堵暴露样本不得命名为碰撞。

### 7.1 证据有效性与方案可行性不得混用

从 campaign schema 2.4 起，每个 completed case 必须同时保存以下四个确定性字段：

- `evidence_valid`：artifact 哈希、必需指标和 treatment 身份合同完整；
- `planning_hard_feasible`：仿真前的权威硬约束验证通过；
- `execution_valid`：任务完整执行，且真实碰撞、边交换、窄巷容量事件、能源失败和失败任务均为零；
- `solution_feasible`：上述三个条件同时为真。

历史字段 `valid_completed_case` 仅与 `evidence_valid` 同义，用于兼容旧分析代码。它不表示方案硬可行，也不表示仿真成功。一个 planning-rejected 方案可以被诊断性仿真并形成完整、哈希有效的负结果，但不得进入“可行方案数量”或被表述为方法成功。正式分析必须同时报告证据有效率、规划硬可行率、执行有效率和端到端方案可行率；不得用仿真偶然完成覆盖规划硬违约，也不得因规划失败而删除其失败证据。

## 8. 统计方法

- 同一场景的处理组采用配对比较。
- 连续或有序指标优先使用配对置换检验或 Wilcoxon 符号秩检验。
- 二元成功/失败指标使用精确 McNemar 检验。
- 多组总体比较使用 Friedman 检验。
- 多重比较采用 Holm 校正。
- 同时报告中位差/均值差、95% Bootstrap 置信区间和效应量。
- 显著性不是唯一判据；硬安全指标必须满足非劣或改进条件。
- 所有注册 case（含失败与超时）进入流程图和失败率分母；连续指标只对
  完整有效配对计算，同时报告注册块、完整块及失败/缺失块数量，不插补。
- 碰撞事件、边交换事件和能源失败的非劣界预注册为右处理相对左处理
  “事件数不增加”（差值界 0）。仅当配对差值的一侧 95% 置信上界不大于
  0 时声称非劣；不得以 `p>0.05` 声称非劣。
- Holm 校正在预注册的统计 family 内分别实施，探索性全配对结果单独标记。

## 9. 方法冻结条件

第三章方法进入最终测试前，验证集必须满足：

- M4 的硬可行率不低于所有弱基线；
- M4 相比 M2 存在可验证的计划结构变化；
- 结构变化来源能追溯到被采纳的 Agent 动作；
- 固定评价器下完成率、截止期或安全指标至少一项改善，且不存在明显安全退化；
- 真 CP-SAT 运行状态和 fallback 均可审计。

第四章方法进入最终测试前，验证集必须满足：

- D4/D5 不产生同机器人重叠任务；
- D4/D5 的新计划在应用前通过跨边界安全验证；
- D5 的真实碰撞和边交换不劣于 D1；
- D5 的恢复质量优于 D1，且典型计算耗时低于 D2；
- G5 的裁决或可执行折中在一部分冲突场景中真实改变最终方案。

若未达到条件，保留该 campaign，回到开发集修改实现；不得修改或挑选验证数据。

## 10. Campaign 与证据冻结

每个 case 必须按以下状态写入可恢复账本：

```text
PLANNED
DATASET_GENERATED
DATASET_VALIDATED
BASELINE_DONE
AGENT_EVALUATION_DONE
DEBATE_DONE
JUDGE_DONE
OPTIMIZATION_DONE
SIMULATION_DONE
ANALYSIS_INCLUDED
COMPLETED / FAILED
```

每阶段记录 Git 提交、数据哈希、配置哈希、输入/输出哈希和耗时。中断恢复只能跳过哈希验证通过的阶段；失败重试必须创建新的 attempt。

最终论文的数值、表格、图形和结论只能从冻结的 `evidence_snapshot.json` 派生。
冻结要求所有注册 case 达到哈希有效的终态，而不是要求全部成功；失败和
超时终态直接冻结，不能通过无限重试把失败率“清零”。正式分析以只读方式
载入冻结快照，并绑定分析计划哈希、快照哈希和全部分析产物哈希。

动态重规划 D0/D1/D2/D4/D5 在同一场景块必须共享相同初始计划指纹、
事件输入哈希和重复编号。分析前执行配对污染审计；任一不一致块必须报告并
拒绝进入 D 组推断。D 组主要报告实际应用重规划数/尝试数、应用成功率、
重规划耗时、总迟到量与未分配任务数，不能用“生成了 ReplanResult”替代
“新计划已应用”。

D 组的共同调度基线固定为 `frozen_M4_mock`：同一数据集、事件脚本和重复
编号只运行一次确定性 M4 协作优化，D0/D1/D2/D4/D5 只改变仿真重规划策略。
证据必须同时保存共同计划 ID、可执行结构指纹、M4 调度链哈希和标准事件
脚本哈希。事件未注入、未生效、未影响任务、触发但未尝试以及尝试但未应用
均作为不同的事件暴露分类保留，不得伪装成成功，也不得笼统改写为系统失败。

LLM 运行标签是证据合同的一部分：`fast_real` 和 `full_real` 必须原样传入
运行时及 trace，禁止将 `full_real` 改写为 `full` 后再据此声称完成正式组。

## 11. 动态事件的信息边界与预注册

- `events.json` 是外生仿真脚本，不是规划先验。`WarehouseStateTool`
  在调度链中使用 `include_events=false`，`ToolChainRunner` 还会进行第二次
  planning projection；因此 WES、MRTA、MAPF、规划期专业 Agent、Judge
  和优化器都不能读取未来事件载荷。
- 事件只由 `SimulationService.EventInjector` 在 `trigger_time` 注入。仿真
  horizon 必须覆盖最后一个已注册事件，并且存在待触发事件时不得提前结束。
- 动态场景使用 `workload_proxy_fraction_v1`：触发时刻仅由拓扑尺寸、机器人
  数、订单数、事件制度和预注册种子推导，不读取候选计划或仿真结果。
- `aisle_blocked` 只能从拓扑的 `bottleneck_cells` 或 `narrow_aisles` 候选集
  按固定 seed 选择。`events.json` 保存候选集、候选 hash、选择算法、
  namespace、seed、索引和最终位置。若该位置不影响任何未来路径，事件仍
  记录为 `injected=true, effective=false`，不得伪造重规划。
- 普通和紧急 AMR 任务默认均为“货架取货→工作站交接”；最终交付由固定自动化
  完成。只有 `event_subtype=direct_delivery` 且显式给出合法交付点时，
  才能构造 AMR 直接交付任务，证据中必须保留该 subtype。
