# H-MARS `dev_core_v3` 开发实验诊断报告

> 本报告记录开发阶段的真实失败证据。它不是论文效果结论，也不得被改写为“方法有效”的正向证据。

## 1. 证据边界

- 冻结 campaign：`outputs/research/dev_core_v3`
- 冻结分析：`outputs/research_analysis/dev_core_v3_fc7ea7a`
- 绑定提交：`fc7ea7af158b6b10335799dca77a9c898e44e52c`
- 注册并实际执行：26 个 case
- 只读别名：2 条 G5 alias（来源为同场景 M4，不是独立样本）
- 终态：26 completed，0 failed，0 invalid
- 统计单位：同一场景与随机种子构成配对块；开发集仅有 2 个块，不能用于论文显著性结论。

所有结果均由项目实际执行产生，没有补写、插值、挑选或手工修改。原始 campaign 和冻结快照必须永久保留。

## 2. 真实观察结果

### 2.1 协作处理 M0/M2/M4

| seed | 初始/最终候选 | M0 | M2 | M4 | 结论 |
|---:|---|---:|---:|---:|---|
| 11 | `global_ortools_cp_sat` | 0.8324 | 0.8324 | 0.8324 | 三者计划指纹相同 |
| 23 | `global_energy_reserve` | 0.7548 | 0.7548 | 0.7548 | 三者计划指纹相同 |

M2 确实执行了多候选评价、8 Agent 工作流、3 轮 Debate 和 Judge，但处理协议禁止指令执行与再生成。两个场景中 Judge 均选择了算法层已选择的候选，所以 M0 与 M2 相同属于真实零选择差异。

M4 则不是单纯的零效应。它实际进入了增量重规划，但所有再生成候选被错误判为不可行并回滚：

- seed 11：每个候选出现 79–88 项硬违规；
- seed 23：每个候选出现 81–88 项硬违规；
- 共同伪违规包括 `validation_context_incomplete`、60 项 `unknown_robot_assignment` 和 15–20 项 `charging_resource_missing`；
- 初始对应候选具有完整状态，且上述违规不存在。

因此，M4 的零提升不能解释为“完整协作无效”，而应解释为“处理实现完整性失败”。

### 2.2 博弈处理 G0/G2/G4/G5

| seed | 处理 | Debate 轮次 | 折中指令 | 优化轮次 | 最终得分 |
|---:|---|---:|---:|---:|---:|
| 11 | G0 | 0 | 0 | 0 | 0.8324 |
| 11 | G2 | 1 | 0 | 0 | 0.8324 |
| 11 | G4 | 3 | 8 | 0 | 0.8324 |
| 23 | G0 | 0 | 0 | 0 | 0.7548 |
| 23 | G2 | 1 | 0 | 0 | 0.7548 |
| 23 | G4 | 3 | 8 | 0 | 0.7548 |

G4 的 Round 2 已生成折中参数指令，但 `A2ADebateCoordinator` 聚合意见没有可识别角色，被 OptimizationLoop 的 treatment 角色过滤器静默移除。真实 trace 因而记录：

- `executable_agent_guidance_present=false`；
- `completed_optimization_rounds=0`；
- `stopped_reason=quality_gate_not_triggered`。

G5 是 M4 的只读别名，不得作为额外执行或独立样本。

### 2.3 动态重规划 D1/D2/D4/D5

两个场景均注入了 `aisle_blocked` 和 `battery_drop`：

- D1：不尝试重规划；
- D2、D4、D5：每场景均尝试 2 次；
- D2、D4、D5：应用成功均为 0 次；
- 所有处理的完成率、延迟、安全和能源终态相同。

该结果只能证明当前 fail-closed 边界没有执行不安全计划，不能证明局部、全局或混合重规划有效。

冻结 CAS 中的真实拒绝码显示，D2/D4/D5 全部为 `merged_plan_unsafe`。seed 11 的典型违规包括：

- D2 `aisle_blocked`：11 项任务间位置不连续、11 项终端撤离交接错误、2 项充电路径未保留、10 项充电前电量不匹配，以及 1277 项共享资源容量派生冲突；
- D2 `battery_drop`：9 项任务间位置不连续、9 项终端撤离交接错误、10 项充电前电量不匹配，以及 345 项共享资源容量派生冲突；
- D4 两个事件主要产生任务间位置不连续、终端撤离交接错误和 15–16 项充电前电量不匹配；
- D5 按 `local → expanded_local → global_fallback` 依次尝试，累计同类拒绝，仍无可应用方案。

`battery_drop` 确实改变了运行时状态：相对于 M4 基线，seed 11 的最低电量由 44.6 降至 43.8，seed 23 由 43.6 降至 35.0，只是没有跨越任务完成边界。`aisle_blocked` 目前只计算受影响路径并写 metadata，没有将阻塞单元持久化到执行引擎；冻结帧显示重规划失败后机器人仍进入被封锁单元。因此四种处理执行结果相同还包含一个独立缺陷：事件被记录，但物理执行约束没有持续生效。

## 3. 已确认根因

### 3.1 增量 GameScoring 丢失权威 WarehouseState

全量工具链向 `game_scoring_tool` 传递 `state` 和能源上下文；增量链只传 `plans`、`tasks` 与空 `context`。HardConstraintValidator 按设计 fail-closed，于是将机器人、地图和充电资源视为缺失。

因果链为：

```text
Agent/Advisor 指令通过参数白名单
→ MRTA/MAPF/Traffic/Charging/RuleRAG 增量重算
→ GameScoring 未收到权威 WarehouseState
→ 再生成候选出现伪硬约束违规
→ OptimizationLoop 拒绝提案并恢复 cache
→ 最终计划恢复为初始候选
```

### 3.2 Debate 折中意见被角色消融过滤器误删

Round 2 产生的折中指令被封装为 `agent_name=A2ADebateCoordinator`、`objective=multi_agent_compromise`。当前角色映射既不认识该 agent，也不认识该 objective，因此聚合意见无法进入 OptimizationLoop。

修复必须逐条验证折中指令的原始 Agent/角色，不能简单允许所有未知来源，否则会让被消融角色绕过实验处理。

### 3.3 “accepted directive” 不等于产生算法效应

当前 ParameterValidator 的 accepted 仅表示参数在白名单和安全范围内。冻结 trace 中至少有两条明确 no-op：

- `mrta.global_load_penalty`: 0.015 → 0.015；
- `mrta.max_tasks_per_robot`: 1 → 1。

此外，`mapf.max_time` 只扩大搜索上限；已经找到同一路径时不会改变计划。Traffic 阈值改变风险判定而非路径本身。论文不能把 accepted 数量写成 Agent 贡献。

### 3.4 结构动作契约未贯通到 Agent 输出

底层已有 `OptimizationAction`、验证器和执行器，但候选评价与 Judge 输出仍将 `optimization_actions` 当作参数指令列表使用。冻结 Debate 中 `compromise_actions=[]`，因此请求、接受和应用的结构动作均为 0。

### 3.5 证据 provenance 名称存在误导

OptimizationCoordinator 即使没有任何优化轮被采纳，也会把当前 best plan 写入 `adopted_optimized_plan_id`。这会把“最终保留的原候选”误写成“采纳的优化计划”。后续必须只在至少一轮 `adopted=true` 时填写该字段。

### 3.6 运行时重规划破坏任务序列、终端撤离和能量连续性

重规划服务把局部方案 assignment 的计划起止时间清零；MAPF 随后用一套顺序构造每台机器人的任务边界，却用另一套按优先级/截止期排序的顺序执行规划。两者不一致会把 terminal egress 插在真正的末任务之前，造成任务间位置跳跃和撤离交接错误。

局部重规划还保留未受影响机器人的旧 terminal egress，并从停车尾部开始追加任务；合并阶段却只保留 assignment 和一个最终 egress，中间移动段被丢失。充电前电量则从 action 声明值推导，而验证器从真实 runtime battery 重放，形成系统性不匹配。大量共享资源容量违规主要是前述路径缺段后占用补齐逻辑产生的派生结果，不应误诊为仓库真的发生上千次容量冲突。

修复原则是：

1. 以唯一、显式的 per-robot runtime task sequence 驱动边界、MAPF 与合并；
2. 局部 append 时取消旧 terminal egress 后从最后保留任务端点续接，或把旧 egress 作为完整前缀保留，二者不能混用；
3. 从 runtime battery 沿最终时间序列重算充电 action 和 battery curve；
4. 在 RuntimeStateStore 持久化 blocked cells，并让 ExecutionEngine 在每一步拒绝进入；
5. 重规划失败后机器人必须安全等待/停止，不能继续穿越已封锁通道。

## 4. 开发门槛判定

`dev_core_v3` **不通过**进入压力集、验证集和最终集的开发门槛，理由如下：

1. M4 再生成评分上下文不完整；
2. G4 折中建议未进入可执行链；
3. M4/G4 没有可验证的计划结构变化或采纳；
4. D2/D4/D5 重规划应用成功率为 0；
5. 仅有两个开发场景块，不具备论文推断效力。

## 5. 修复与复验顺序

### P0：处理完整性

1. 恢复全量与增量评分上下文等价；
2. 让可信的 Debate compromise 进入 OptimizationLoop，同时严格保留角色消融；
3. 将上下文缺失、G4 有折中提议却零执行等情况标记为 `treatment_integrity_valid=false`；
4. 查明并修复 D2/D4/D5 的重规划拒绝机理。

### P1：真实可执行建议

1. no-op 参数指令以 `no_effect` 拒绝，不计入 accepted；
2. 防止 no-op Judge 指令屏蔽同参数的有效 advisor/Agent 指令；
3. 分离 `OptimizationDirective` 与 `OptimizationAction` 输出合同；
4. 候选选择显式优先硬约束可行方案；
5. 修正 `adopted_optimized_plan_id` 的真实含义。

### P2：新开发实验

修复必须形成新提交，并创建新的 `dev_core_v4`，不得覆盖 `dev_core_v3`。首轮仍使用相同的 seed 11、23 配对场景，以区分代码修复和数据集变化的作用。必须同时记录：

- 完整 validation context；
- 指令 accepted/rejected/no-effect 明细；
- 算法输入变化；
- 计划指纹、任务分配、序列、充电和优先级变化；
- 重生成、采纳与回滚原因；
- 重规划尝试、验证、合并和应用结果。

只有同时满足以下条件才进入 `dev_stress`：

1. M4/G4 的处理链完整；
2. 至少一条建议真实改变算法输入；
3. 至少一个预注册场景产生经验证的计划变化；
4. 变化后没有安全或能源退化；
5. D 组至少能区分“不尝试”“尝试未采纳”“验证后应用”；
6. 全量测试通过。

## 6. 论文使用规则

- `dev_core_v3` 只能在方法开发或威胁分析中作为诊断记录；
- 不得据此声称多智能体协作、博弈或动态重规划提高了分数；
- 不得把 G5 alias 当成独立样本；
- 不得把 accepted 参数条数当作计划贡献；
- 第三、四章最终表格只能来自后续冻结的 validation/final campaign；
- 若修复后正式实验仍无优势，论文必须如实报告零效应或适用边界，而不是继续调整评分权重制造提升。

## 7. 诊断后的修复状态（尚未形成新实验结论）

在不改写 `dev_core_v3` 的前提下，后续代码批次已完成以下修复：

1. 增量 GameScoring 传递与全量链一致的权威 WarehouseState 和能源参数；
2. Round 2 compromise 按真实来源 Agent/role/opinion 逐条校验，允许的建议可触发 OptimizationLoop，被消融、身份伪造或 provenance 缺失的建议失败关闭；
3. ParameterValidator 将参数 no-op 记为 `no_effect`，且 no-op 不再屏蔽同参数的有效建议；
4. 优化候选选择显式优先完整硬约束可行性；
5. 参数型 `OptimizationDirective` 与结构型 `OptimizationAction` 已在 Agent、A2A、Judge 和 Coordinator 之间分离并兼容旧载荷；
6. 只有非初始优化轮真实 `adopted=true` 时才填写 `adopted_optimized_plan_id`，同时单独保存 `final_selected_plan_id`；
7. 研究 runner 会把再生成上下文缺失、G4/M4 有 compromise 却未执行等情况标记为 treatment integrity failure；
8. MAPF 重规划任务顺序、terminal egress、局部 reservation 合并和运行时电量回放已修复；
9. 动态封闭单元被持久化并约束 ExecutionEngine，失败重规划后机器人安全等待；
10. 只有成功应用的重规划才将真实受影响任务标记为 `replanned=true`。

修复后的全量测试共收集 **609** 项，**609 项全部通过**，耗时 **526.5 秒**；仅保留原有的 Pytest 测试类收集警告和 Starlette/httpx 弃用警告。该结果只证明代码回归通过，不证明实验方法优越。下一证据节点必须是绑定新完整 Git commit 的 `dev_core_v4`。
