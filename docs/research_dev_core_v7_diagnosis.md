# H-MARS `dev_core_v7` 开发实验诊断

> 状态：已冻结的开发机制证据，不是论文最终性能实验。
> 代码提交：`bbef99fdd7953eb574613a68c3c70891e3554925`
> 实验根目录：`outputs/research/dev_core_v7`
> 冻结快照：`outputs/research/dev_core_v7/evidence_snapshot.json`
> 独立分析目录：`outputs/research_analysis/dev_core_v7`

## 1. 证据完整性

本轮在隔离的 `.venv-research` 环境中执行，运行时合同指纹为
`b22088437d1b3de628a3ba999f911420ddafc03f6d781c568f6459cad04d1086`。
实验包含 2 种拓扑、2 种负载画像和 4 个实际处理，共 16 个独立运行记录；
G5 仅作为 M4 的只读证据别名，不是额外独立样本。

冻结后的完整性检查结果为：

- 16/16 个实际 case 有效完成；
- failed、timeout、abandoned 和 invalid-completed 均为 0；
- ledger hash chain 有效；
- failure manifest 有效；
- evidence snapshot 有效；
- 代码、配置、数据、case、attempt 和 artifact hash 均可追溯。

统计程序显示 4 个独立 scenario cluster、16 个独立运行记录和 4 个只读 alias
记录。任何推断都必须以 scenario cluster 为统计单位，不能把 alias 当作重复样本。

## 2. 四个场景块的真实结果

| 拓扑/画像 | M0 | M2 | M4 最终结果 | G0 | M4 机制结论 |
|---|---:|---:|---:|---:|---|
| parallel/balanced | 0.8324 | 0.8324 | 0.8324 | 0.8324 | 提案候选降至 0.7945 并产生 2 个硬违规，守卫拒绝 |
| parallel/mixed-risk | 0.7423 | 0.7423 | 0.7423 | 0.7423 | 提案候选降至 0.7361，守卫拒绝 |
| asymmetric/balanced | 0.7688 | 0.7688 | 0.7688 | 0.7688 | 提案候选仍能源不可行，守卫拒绝 |
| asymmetric/mixed-risk | 0.7197 | 0.7116 | 0.7106 | 0.7116 | 硬违规由 1 降至 0，方案被采纳，但得分和迟延变差 |

四个 M4 case 均真实执行了 Round2 动作到候选再生成和验证；只有最后一个
case 形成 `delivery_with_plan_change=true`。因此本轮只能陈述“动作交付链已
接通，且质量守卫拒绝了 3 个恶化候选”，不能陈述 M4 普遍提高得分。

最后一个场景块的执行结果如下：

| 处理 | 最终方案 | 规划得分 | 硬违规 | 规划最低电量 | 仿真完成 | 仿真最低电量 | 总迟延 | 总耗时/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | nearest-greedy | 0.7197 | 2 | 2.2886 | 60/60 | 10.6 | 20820 | 1170.2729 |
| M2 | auction-based | 0.7116 | 1 | 11.2936 | 60/60 | 25.4 | 17683 | 1220.0126 |
| M4 | optimized auction | 0.7106 | 0 | 11.2936 | 60/60 | 25.4 | 18638 | 2163.1662 |
| G0 | auction-based | 0.7116 | 1 | 11.2936 | 60/60 | 25.4 | 17683 | 1214.8636 |

所有四个处理的仿真失败任务、真实碰撞和 edge-swap 均为 0。M2/G0 将方案从
nearest 切换到 auction，解决了能源不可行，但只剩 `terminal_egress_missing`；
M4 又通过一次 MAPF 再生成补齐了停车后缀，因此质量等级由 rejected 变为
acceptable。该采纳是多目标硬约束优先的真实结果，而不是得分提升。

## 3. 充电动作锚点缺陷

三个未采纳 M4 case 和一个已采纳 M4 case 都出现相同语义缺陷：Agent 的
`INSERT_CHARGE` 只保存旧时间估计，没有保存“应在何任务之前充电”的稳定锚点。
MAPF 重算任务时间后按时间边界把动作绑定到其他任务。

已冻结证据包括：

- case 3：声明 `task_order_0053`，实际绑定 `task_order_0049`；
- case 7：声明 `task_order_0059`，实际绑定 `task_order_0018`；
- case 11：声明 `task_order_0046`，实际绑定 `task_order_0054`；
- case 15：声明 `task_order_0029`（执行 46--201），实际充电 325--354，
  落入后续 `task_order_0024` 的执行区间。

case 15 的 `agent_validated_charge` 电量点还停留在旧时间 `t=74`，没有随实际
充电动作移动到 `t=354`。该 case 的规划最低电量与 M2 完全相同，说明不能把
硬违规消除解释成 ChargingResourceAgent 已改善能源质量。trace 也明确记录
`individual_quality_gain_proven=false`。

下一版必须给 `ChargingAction` 增加可选的任务锚点；Agent 插入动作必须绑定
显式任务，MAPF 不得在锚点无效时回退到时间邻近任务，并同步移动 Agent 充电
电量点。旧式无锚点算法充电仍需兼容。

## 4. 另外两个证据语义问题

### 4.1 Judge 原始理由被错误用于最终方案

case 14--16 的 authoritative 候选已由可行性守卫从 nearest 调整为 auction，
case 15 又采纳了 auction 的优化子计划；但 `final_plan_explanation.why_selected`
仍引用 Mock Judge 对 nearest 的原始理由。后续应同时保留：

- 模型请求候选；
- 可行性守卫裁定候选；
- OptimizationLoop 最终采纳计划。

面向最终候选的解释应优先使用 `selection_reason`，原始模型理由只能作为独立
审计字段，不能冒充最终选择依据。

### 4.2 零轮处理的停止原因命名错误

M2/G0 的 QualityGate 实际为 `should_optimize=true`，但实验处理将优化轮数设为
0；trace 却记录 `quality_gate_not_triggered`。正确语义应为
`optimization_disabled_by_treatment`。该修复只改变证据标签，不改变计划、
得分、采纳规则或算法输出。

## 5. 可用结论与禁止事项

可以陈述：

- A2A Debate 的动作已经真实进入结构动作执行与算法再生成；
- 质量守卫能拒绝恶化或新增硬违规的候选；
- 在一个开发场景中，动作触发的再规划形成并采纳了不同执行计划；
- 当前 trace 足以定位动作锚点漂移和采纳原因。

不得陈述：

- M4/G5 已普遍提高总分或截止期表现；
- case 15 的能源质量改善由充电动作直接造成；
- G5 alias 是独立重复实验；
- 4 个开发场景足以支持统计显著性或总体优越性；
- 仿真 60/60 完成可以替代规划硬约束和语义正确性验证。

后续必须先在独立提交中修复锚点、充电生效时序和最近可达充电站，再使用新的
development campaign 做同场景配对复现。只有技术门槛和效果门槛均通过后，
才能使用未参与开发的 held-out seeds 开展论文正式比较与消融实验。
