# dev_charge_anchor_v8a 充电任务锚点技术审计

## 1. 审计边界

本 campaign 只验证 P0a：Agent 提出的 `INSERT_CHARGE` 是否在 MAPF 重建后仍服务于明确声明的任务。它不是论文正式实验，也不用于估计总体处理效应。

- campaign：`outputs/research/dev_charge_anchor_v8a`
- analysis：`outputs/research_analysis/dev_charge_anchor_v8a`
- code commit：`07e4a9a1011b2ae85fb0e86a2323b3d1b6cfd6e0`
- dataset hash：`5da5797a9bf03ba4bd12ca96b4bcb7c1c017c378c8afdc6ef764f051c094c096`
- config hash：`63d7c9d4a84af4c964a61857c18f999849d31fd6f1707bb1235843cc7b1eb270`
- matrix hash：`97c3d9d7f625dd50cd8612a4933a028ec1f8d0b66d002f7df8f8f3b309be0f00`
- frozen at：`2026-08-04T22:27:00.253221+00:00`
- ledger chain head：`bcf98613db6b6e072f173eb62e81127e8d7932ee3f19e09ed3efc178d6b463bc`
- evidence verification：ledger、failure manifest、snapshot 均为 `true`
- run mode：`mock`；不得称为真实 LLM 实验

场景固定为 `asymmetric_bottleneck / balanced / medium / seed=11`，仅运行 M0 与 M4。两例均完成，失败 0、无效完成 0。

## 2. 配对结果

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
| 运行时碰撞 | 0 | 0 | 0 |
| 边交换冲突 | 0 | 0 | 0 |
| case duration (s) | 674.276978 | 1576.839808 | +902.562830 |

M4 的得分提升来自能源安全改善，部分被截止期、路径效率和充电效率下降抵消。该单场景没有证明 M4 的普遍性能优势，且执行迟到指标退化。

## 3. P0a 机制证据

M4 产生 3 轮 Debate 和 3 个冲突。1 个原生 Round-2 `INSERT_CHARGE` 提案经过候选证据重绑定后：

- proposed = 1
- accepted = 1
- consumed = 1
- structurally changed = 1
- adopted = 1
- final plan changed = true

原始 Auction 候选意见针对 `robot_009 / task_order_0029`。Judge 最终选择 `global_game_balanced` 后，协调器依据该候选自身能源证据，将执行子动作重建为：

- robot：`robot_011`
- anchor task：`task_order_0046`
- charge position：`(2, 1)`
- target battery：`90.0`
- execution child proposal：`cmp_4f4b14cf01b1688a`

最终采纳计划为 `global_game_balanced__opt_r1_a1fd9ddf1ff0`。计划中的权威证据为：

| 字段 | 值 |
|---|---|
| `ChargingAction.anchor_task_id` | `task_order_0046` |
| binding source | `explicit_anchor_task_id` |
| actual charging interval | `[384, 419)` |
| task service start | `419` |
| task service end | `481` |
| assignment/path interval | `[80, 481]` |
| battery before/after | `62.4 / 90.0` |
| Agent battery evidence | `agent_validated_charge @ t=419` |

因此满足：

```text
declared anchor task
= MAPF binding task
= charging action task
= energy analysis credited task
```

且 `charge.end_time == task_service_start_time`，符合半开区间语义。v7 中“动作声明一个任务、实际按时间漂移到后续任务、电量点仍停留在旧时刻”的缺陷没有复现。

## 4. 可以与不可以声称的结论

可以声称：

1. 新增显式任务锚点已真实进入执行计划、MAPF 绑定、计划指纹和运行时合并语义。
2. 本技术场景中 Agent 动作真实改变并被采纳，规划能源不可行数从 1 降至 0。
3. 质量守卫采纳的是通过完整 MAPF、Traffic、Charging、RuleRAG、HardConstraint 和 GameScoring 重建后的计划，而非文字建议。

不可以声称：

1. M4 在总体上优于 M0；本 campaign 只有 1 个独立场景块。
2. P0a 改善了执行最低电量；本例 M0 与 M4 均约为 41.0。
3. P0a 改善了截止期表现；本例按时任务减少 1 个，总迟到增加 673。
4. 本结果证明真实 LLM 优势；本 campaign 使用 MockLLMClient。

## 5. 后续门禁

P0a 通过技术门禁。下一步必须分别处理并单独验证：

1. P0b：只有在权威任务服务起点前完成的充电才能为该任务供能；
2. P0c：充电站必须从已注册、可用、可达集合中按实际路网距离选择；
3. P0d：按真实充电桩速率计算持续时间，并统一规划与仿真能源增量。

在 P0b–P0d 和多场景开发门禁完成前，不进入论文正式验证或最终 held-out campaign。
