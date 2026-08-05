# dev_charger_selection_v8c 物理充电资源选择技术审计

## 1. 审计边界

本 campaign 只验证 P0c：Agent 生成的充电动作是否从权威物理资源注册表中选择当前可用、地图已注册、静态 A* 可达且距离最近的充电桩，并将物理 `charger_id` 贯通到动作验证、计划指纹、硬约束和仿真执行。

本批不是论文正式实验，也不是 Real LLM 实验。运行模式为 `mock`，`real_api_call_count=0`，不能据此评价真实大模型的效果。

- campaign：`outputs/research/dev_charger_selection_v8c`
- immutable analysis：`outputs/research_analysis/dev_charger_selection_v8c`
- code commit：`9ee8b44e5c274f8d4a9c6300ba3cd3b319f86fbd`
- config hash：`63d7c9d4a84af4c964a61857c18f999849d31fd6f1707bb1235843cc7b1eb270`
- data hash：`cba509b15643343bedfbf7e383e1d36bcd3edf7a39525d339c3412e5ed949234`
- dataset hash：`5da5797a9bf03ba4bd12ca96b4bcb7c1c017c378c8afdc6ef764f051c094c096`
- matrix hash：`a8b1e1cb198e5a6ab03a5b587aad444f91c5e9fe0852014180489baebda2da77`
- frozen at：`2026-08-05T01:23:59.867774+00:00`
- freeze ledger head：`a28151aecb8e2b8b69446878b3046eb9e4487d98b2ec3139c5b9565d8d3c8e5e`
- frozen summary hash：`31909f9f956bdf1d3d91714d3c577d8279bf85e534dc500633590decdfdc532b`
- evidence verification：`ledger_valid=true`、`failure_manifest_valid=true`、`snapshot_valid=true`
- case flow：2 completed、0 failed、0 invalid、0 excluded

场景固定为 `asymmetric_bottleneck / balanced / medium / seed=11 / event_regime=none`，仅运行 M0 与 M4。v8c 与 v8b 的 config hash、data hash 和 dataset hash完全相同；matrix hash 因 campaign 身份和代码提交不同而按设计变化。

## 2. 修复前的真实缺陷

冻结 v8a/v8b 的 `global_game_balanced` 候选包含以下关系：

| 字段 | 冻结证据值 |
|---|---|
| 风险机器人 | `robot_011` |
| 风险任务 | `task_order_0046` |
| 充电选择起点 | `(35,26)` |
| 旧选择 | `charger_001@(2,1)` |
| 旧静态 A* 距离 | 58 |
| 正确最近物理桩 | `charger_004@(36,1)` |
| 正确静态 A* 距离 | 26 |

旧实现按充电坐标的字典序选取第一个逻辑充电区，没有使用任务前的真实位置、物理 `Charger` 注册表、资源状态或障碍感知距离。Validator 也只验证逻辑 `warehouse_map.charging_zones`，因此一个坐标存在于地图即可通过，无法证明动作绑定了真实可用资源。

## 3. P0c 资源选择合同

新计划使用统一确定性策略 `available_registered_reachable_static_astar_v1`：

1. 候选必须存在于 `WarehouseState.chargers`；
2. `status` 必须为 `AVAILABLE`；
3. 物理坐标必须精确存在于 `warehouse_map.charging_zones`；
4. 从充电锚点任务前位置到充电桩必须存在静态 A* 路径；
5. 按 `(path_distance, charger_id, x, y)` 稳定排序；
6. Agent 证据、OptimizationAction、ChargingAction、计划指纹、运行时动作 ID 和 replan merge key 均保留 `charger_id`；
7. 显式物理 ID 缺失、不可用、不可达或与坐标不一致时 fail closed，不得偷换为同位置其他充电桩；
8. 旧 artifact 的 `charger_id=None` 保持可读和原位置兼容语义，但不得伪装成现代物理资源证据；
9. 新 ChargingService 明确写入 `energy_action_candidate`。值为 `null` 时代表没有合格物理资源，Agent 不得从历史充电动作猜测坐标。

HardConstraint 新增：

- `charging_resource_id_missing`；
- `charging_resource_identity_mismatch`。

本次代码门禁覆盖了 v8a 缩减布局、不可达、地图 phantom zone、空/全不可用注册表、稳定决胜、损坏候选 fail closed、Judge 重绑定、ToolChain 严格执行、指纹兼容、运行时资源不偷换及硬约束身份校验。

使用锁定研究环境 `.venv-research` 执行全量测试，结果为 `884 passed, 2 warnings`。两条 warning 均为既有 pytest 收集提示和 Starlette 依赖弃用提示。一次误用系统 Anaconda Python 的诊断运行得到 `869 passed, 15 failed`；15 项全部由研究运行时防伪门禁拒绝错误解释器和缺失 OR-Tools 产生，随后已在正确隔离环境完整重跑，不将错误环境结果冒充通过。

## 4. v8c 单场景配对结果

| 指标 | M0 | M4 | M4-M0 |
|---|---:|---:|---:|
| canonical score | 0.7688 | 0.7724 | +0.0036 |
| 规划硬约束可行 | 否 | 是 | 改善 |
| 规划硬违约数 | 1 | 0 | -1 |
| 规划能源不可行任务数 | 1 | 0 | -1 |
| 规划最低电量 | 3.2238 | 10.4512 | +7.2274 |
| 仿真完成率 | 1.0 | 1.0 | 0 |
| 完成/失败任务 | 60/0 | 60/0 | 0/0 |
| 仿真最低电量 | 41.0 | 41.0 | 0 |
| 能源执行失败 | 0 | 0 | 0 |
| 按时任务数 | 19 | 18 | -1 |
| 总迟到 | 13450 | 13498 | +48 |
| 运行时碰撞事件 | 0 | 0 | 0 |
| 边交换冲突 | 0 | 0 | 0 |
| 共享资源等待 | 0 | 0 | 0 |
| case duration (s) | 677.968735 | 1420.866246 | +742.897511 |

这里只有一个独立场景簇，不能进行总体效果推断。M4 消除了规划能源硬违约并提高了软评分，但没有改善仿真完成率、仿真最低电量或能源失败数，同时按时任务少 1 个、总迟到仍比 M0 多 48。系统运行代价也明显增加。

## 5. 真实动作与计划变化证据

M4 初始计划为 `global_game_balanced`，最终采纳计划为：

```text
global_game_balanced__opt_r1_ac9e44b3ecd0
```

优化回合真实记录：

- 初始质量：`rejected`；
- 最终质量：`good`；
- 完成优化轮数：1；
- `accepted_structural_action_count=1`；
- `applied_structural_action_count=1`；
- `changed_by_agent_guidance=true`；
- 停止原因：`target_quality_reached`；
- 采纳动作：`ChargingResourceAgent / INSERT_CHARGE`；
- 锚点：`robot_011 / task_order_0046`；
- 物理资源：`charger_004@(36,1)`；
- 选择起点：`(35,26)`；
- 静态 A* 距离：26；
- 最终动作区间：`[107,142)`；
- 最终任务服务起点：142；
- 动作电量：`69.2 -> 90.0`。

该动作在 Judge 候选重绑定后被 Validator 接受、写入最终计划、重新运行 MAPF/Traffic/Charging/RuleRAG/Scoring，并进入最终仿真。M4 的 schedule、path、execution 三层指纹相对于 v8b 均发生变化；M0 三层指纹则与 v8b 完全相同，说明本批变化没有污染对照处理。

## 6. 与 v8b 的隔离对照

| treatment | 指标 | v8b | v8c | 变化 |
|---|---|---:|---:|---:|
| M0 | canonical score | 0.7688 | 0.7688 | 0 |
| M0 | 总迟到 | 13450 | 13450 | 0 |
| M0 | schedule/path/execution fingerprint | 基准 | 完全相同 | 无变化 |
| M4 | canonical score | 0.7704 | 0.7724 | +0.0020 |
| M4 | 总迟到 | 14123 | 13498 | -625 |
| M4 | schedule/path/execution fingerprint | 旧物理选择 | 三层均改变 | 真实计划改变 |

在相同数据和配置的这个单一开发场景中，P0c 将 Agent 充电站接近距离从 58 降至 26，并伴随 M4 总迟到相对 v8b 减少 625。由于只有一个独立场景，且完整调度链是非线性的，这一结果只能作为机制修复的单例证据，不能外推为平均处理效应或普遍性能提升。

## 7. 尚未关闭的 P0d 缺陷

P0c 只关闭“选哪个物理充电桩”的问题。冻结 v8c 仍不能作为论文正式结果，原因是 `Charger.charging_rate` 尚未进入统一物理闭环：

1. 传统 MRTA 充电动作仍可能只有位置、没有物理 ID；
2. MRTA 和 Agent 生成时长仍隐含使用 1 电量百分点/时间步；
3. MAPF 会根据接近路径修正到桩电量，却保留旧充电持续时间；
4. EnergyRisk 会在时序合法时直接采信声明的 `battery_after`；
5. HardConstraint 尚未核验 `duration * charging_rate` 是否能提供声明增益；
6. Simulation 使用 `(battery_after-battery_before)/duration` 合成速率，而不是读取物理桩速率；
7. runtime replan 安全验证同样使用合成速率；
8. 同一机器人重叠充电动作仍可能导致逐步重复加能。

冻结 v8b M4 的 23 个动作经确定性审计：声明充电区间合计 1291 步，按数据集中真实 1.3/1.5 电量百分点/步计算只需 494 步，动作区间合计多占 797 步；23/23 均为保守过长。该 797 是动作区间求和，不能直接解释为 makespan 或总迟到会下降 797。

## 8. 可以与不可以声称的结论

可以声称：

1. Agent 的充电资源选择已从坐标字典序改为权威物理注册、当前可用、静态 A* 可达且最近的确定性策略；
2. v8a/v8b 的真实缺陷样本已从 `charger_001 / distance=58` 修正为 `charger_004 / distance=26`；
3. `charger_id` 已进入 Agent 指令、Validator、计划、指纹、硬约束和仿真资源占用；
4. 在该开发场景中，M0 未变化，M4 的三层执行语义真实变化，规划能源硬违约被消除；
5. v8c M4 相对 v8b M4 的总迟到减少 625，但相对同批 M0 仍多 48。

不可以声称：

1. M4 总体优于 M0；本 campaign 只有一个独立场景簇；
2. P0c 已改善完成率、仿真最低电量或能源失败；这些指标在本批没有改善；
3. 本结果证明真实 LLM 优势；本 campaign 使用 MockLLMClient；
4. 整个系统所有传统充电动作都已绑定物理 ID；传统 MRTA 链仍待 P0d 贯通；
5. 充电持续时间和仿真增益已物理正确；P0d 尚未完成。

## 9. 后续门禁

进入正式验证集前必须独立完成 P0d，并重新运行新 campaign，不能改写 v8c：

1. 建立唯一 Decimal 充电物理公式；
2. 将物理 chargers 贯通 MRTA、Agent executor、MAPF、CBS/RHCR fallback 和 runtime replan；
3. 对每个现代动作验证 `duration >= ceil((battery_after-battery_before)/charging_rate)`，新生产动作应等于所需时长；
4. EnergyRisk 最多记入物理可交付能量；
5. HardConstraint 拒绝不足时长、无效速率、重叠动作和不可用资源；
6. Simulation 每步直接使用被占用物理桩的 `charging_rate`；
7. 运行 P0a-P0d 多数据哈希集成开发门禁；
8. 通过后再进入多场景验证、held-out final test 和独立 Real API gate。

