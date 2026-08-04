# dev_charge_timing_v8b 充电收益时序技术审计

## 1. 审计边界

本 campaign 只验证 P0b：计划中的充电收益是否仅在充电动作于权威任务服务起点之前完成时，才允许计入该任务的可用电量。它不是论文正式实验，不用于估计多智能体方法的总体处理效应。

- campaign：`outputs/research/dev_charge_timing_v8b`
- analysis：`outputs/research_analysis/dev_charge_timing_v8b`
- code commit：`05680bf6cec9500caa10837a4f78b0bfe09fecfc`
- dataset hash：`5da5797a9bf03ba4bd12ca96b4bcb7c1c017c378c8afdc6ef764f051c094c096`
- config hash：`63d7c9d4a84af4c964a61857c18f999849d31fd6f1707bb1235843cc7b1eb270`
- matrix hash：`c651dcf1fcf111c706ea766bb07ab9862e7ad0458bb49c20e00c26189f535712`
- data hash：`cba509b15643343bedfbf7e383e1d36bcd3edf7a39525d339c3412e5ed949234`
- frozen at：`2026-08-04T23:44:44.730124+00:00`
- ledger chain head：`0d51d92f39577ed43cf81465f46d5c607c03554d05f78013f284bd0b5de9220d`
- evidence verification：ledger、failure manifest、snapshot 均为 `true`
- run mode：`mock`；不得称为真实 LLM 实验

场景固定为 `asymmetric_bottleneck / balanced / medium / seed=11`，只运行 M0 与 M4。两例均完成，失败 0、无效完成 0。该数据集哈希与 v8a 完全相同，因而可用于隔离 P0b 代码语义的影响。

## 2. 修复前的真实缺陷

冻结的 `dev_core_v7` 中，`case_000015_M4_r01` 留下了以下真实中间候选关系：

| 字段 | 真实值 |
|---|---:|
| robot | `robot_004` |
| task | `task_order_0029` |
| assignment interval | `[46,201]` |
| authoritative service start | `46` |
| temporary charge interval | `[45,74]` |
| battery before | `61.504` |
| target battery | `90.0` |

旧实现以 assignment end `201` 作为充电收益边界。因为 `74 <= 201`，它会错误地把任务服务开始后才完成的充电视为该任务可用能源，并把任务前电量写成 `90.0`。

P0b 将唯一现代权威边界改为：

```text
plan.metrics.task_service_start_times[task_id]
```

充电仅在满足下式时生效：

```text
charge.planned_end_time <= task_service_start_time
```

因此，上述 v7 缩减回归现在得到：

- `applied_planned_charging_actions = 0`
- `battery_before = 61.504`
- `task_service_start_time = 46`
- `74 > 46`，不得追溯供能

该关系由自动化测试 `test_v7_late_paper_charge_cannot_retroactively_power_task` 固定。测试数据来自冻结 v7 证据的最小化重放，不是新造的实验结果。

## 3. fail-closed 与兼容边界

本次实现同时固定以下语义：

1. 现代 `task_service_start_times` 键一旦存在，其 payload 必须为字典，必须包含当前任务，且值必须为非负整数并落在 assignment 起止区间内；任一条件不满足均 fail-closed，不得借用旧字段。
2. 只有整个现代键不存在的旧计划，才允许依次使用 assignment start 和最早路径时刻；assignment end 永远不能作为充电生效边界。
3. 显式 `anchor_task_id` 的充电只能服务该任务。若错过锚点任务服务起点，动作被隔离并告警，不得顺延记入后续任务。
4. 无锚点 legacy 动作仍可保留为 pending，并在后续合法任务边界前完成时生效。
5. 任务引用缺失时，不得提前消费充电动作。
6. 边界缺失或损坏产生 warning，并由现有 HardConstraint 证据链转化为 `energy_context_reference_missing`。

新增或扩展的能源时序测试共 22 项；全量测试共 854 项，全部通过。

## 4. v8b 配对结果

| 指标 | M0 | M4 | M4-M0 |
|---|---:|---:|---:|
| canonical score | 0.7688 | 0.7704 | +0.0016 |
| 规划硬约束可行 | 否 | 是 | 改善 |
| 规划硬违规数 | 1 | 0 | -1 |
| 规划能源不可行任务数 | 1 | 0 | -1 |
| 规划最低电量 | 3.2238 | 10.4512 | +7.2274 |
| 仿真完成率 | 1.0 | 1.0 | 0 |
| 完成/失败任务 | 60/0 | 60/0 | 0/0 |
| 仿真最低电量 | 41.0 | 41.0 | 0 |
| 按时任务数 | 19 | 18 | -1 |
| 总迟到 | 13450 | 14123 | +673 |
| 运行时碰撞事件 | 0 | 0 | 0 |
| 边交换冲突 | 0 | 0 | 0 |
| case duration (s) | 698.100205 | 1779.817821 | +1081.717616 |

这里只有一个独立场景块，不能进行总体效果推断。M4 的规划能源可行性改善仍伴随执行迟到退化，因而不能据此宣称总体性能优势。

## 5. 正式链的权威时序证据

v8b M4 最终采纳计划为 `global_game_balanced__opt_r1_58eb623de20b`。其中 Agent 插入动作的权威证据为：

| 字段 | 值 |
|---|---|
| robot | `robot_011` |
| anchor task | `task_order_0046` |
| charging interval | `[384,419)` |
| task service start | `419` |
| battery before/after | `62.4 / 90.0` |
| energy analysis battery before | `90.0` |
| applied planned charging actions | `1` |
| blocked anchored charging actions | `0` |
| service-start source | `authoritative_mapf_metric` |
| charging credit blocked | `false` |

因为 `charge.end_time == task_service_start_time == 419`，该动作符合半开区间语义并被合法计入。最终计划的能源分析不再依赖 assignment end。

## 6. 与 v8a 的语义对照

尽管 v8a 与 v8b 的运行 ID 和派生 plan ID 不同，两批的可执行语义完全一致：

| treatment | schedule fingerprint | path fingerprint | execution fingerprint | score | lateness |
|---|---|---|---|---|---|
| M0 | 相同 | 相同 | 相同 | 相同 | 相同 |
| M4 | 相同 | 相同 | 相同 | 相同 | 相同 |

这说明 P0b 没有改变 P0a 已经正确重排的合法充电计划；它只消除了损坏计划和旧中间候选中“任务进行期间完成的充电可追溯供能”的错误解释。

## 7. 可以与不可以声称的结论

可以声称：

1. 充电收益的权威时间边界已从任务结束时刻改为任务服务起点。
2. 现代时序证据损坏、显式锚点错配和跨任务顺延均已 fail-closed。
3. P0a 形成的合法动作仍在同一锚点任务服务开始前完成，并保持相同调度、路径和执行指纹。
4. 本技术场景中 Agent 动作真实改变计划并被采纳，但执行迟到指标没有改善。

不可以声称：

1. M4 总体优于 M0；本 campaign 只有一个独立场景块。
2. P0b 提升了得分、完成率或执行最低电量；v8a 与 v8b 的这些结果相同。
3. 本结果证明真实 LLM 的优势；本 campaign 使用 MockLLMClient。
4. 当前充电站选择或充电持续时间已经物理正确；P0c、P0d 尚未完成。

## 8. 后续门禁

P0b 通过技术门禁。下一步必须分别完成并独立验证：

1. P0c：从已注册、可用、可达的物理充电站集合中，按实际路网距离选择最近站点；
2. P0d：使用真实充电桩速率计算持续时间，并统一规划与仿真的电量增量；
3. P0a–d 集成开发门禁：在多个数据哈希上验证动作语义、可行性、安全非退化和真实计划变化。

在这些门禁完成前，不进入论文正式验证集或最终 held-out campaign。
