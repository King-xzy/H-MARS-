# dev_charging_physics_v8d 物理充电闭环与能源账本审计

## 1. 审计定位

`dev_charging_physics_v8d` 是 P0d 物理充电执行闭环的开发回归，不是论文正式实验，也不是真实大模型实验。该批次仅包含一个独立场景簇、一个随机种子和一次重复，运行模式为 `mock`。因此，本文件只记录机制是否按代码合同真实执行，不据此主张多智能体方法具有统计显著优势。

- campaign：`outputs/research/dev_charging_physics_v8d`
- analysis：`outputs/research_analysis/dev_charging_physics_v8d`
- dataset：`outputs/research_datasets/dev_charging_physics_v8d`
- 场景：`asymmetric_bottleneck / balanced / medium / seed=11 / event_regime=none`
- treatments：M0、M4
- 运行模式：`mock`
- 代码提交：`16bcf3edb3dad0bae1371e9ef368a977ae2436ec`
- dataset hash：`5da5797a9bf03ba4bd12ca96b4bcb7c1c017c378c8afdc6ef764f051c094c096`
- config hash：`cef03a4f...`
- data hash：`cba509b1...`
- matrix hash：`f011c054...`
- 冻结时间：`2026-08-05T06:16:38.279746+00:00`
- frozen snapshot SHA-256：`20ee3279...`
- ledger head：`7f2ab561...`
- frozen summary hash：`e1f3e04b...`
- analysis artifact manifest SHA-256：`1b48c73...`
- 冻结后校验：`failure_manifest_valid=true`、`ledger_valid=true`、`snapshot_valid=true`
- case flow：2 completed、0 failed、0 invalid、0 excluded

哈希在本文件中以短前缀便于人工阅读；完整值以冻结 manifest、checksum 文件和 analysis artifact manifest 为准。冻结目录不得修改或用后续回归结果覆盖。

## 2. P0d 已真实关闭的缺陷

v8d 证明了物理充电动作的资源身份、速率、时长、容量占用和运行时生命周期已经贯通。该结论适用于当前合成仓库和当前执行能耗合同，不代表真实仓库物理测量。

| 指标 | M0 | M4 |
|---|---:|---:|
| 计划充电动作 | 23 | 20 |
| 显式物理 `charger_id` | 23/23 | 20/20 |
| 运行时有效动作 | 23/23 | 20/20 |
| 运行时成功执行 | 23/23 | 20/20 |
| 未服务请求 | 0 | 0 |
| 充电能量短缺 | 0 | 0 |
| orphan outcome | 0 | 0 |
| 重复声明 | 0 | 0 |
| 生命周期守恒差值 | 0 | 0 |
| 计划步数 / 物理所需步数 | 490/490 | 474/474 |
| 实收充电能量 | 673.4 | 653.4 |
| 仿真最低电量 | 45.6 | 45.6 |
| 仿真能源失败 | 0 | 0 |

数据集中的四个物理充电桩为：`charger_001@(2,1), rate=1.5`、`charger_002@(12,1), rate=1.3`、`charger_003@(27,1), rate=1.3`、`charger_004@(36,1), rate=1.5`。全部现代动作均绑定唯一物理 ID，位置与注册位置一致，使用物理速率计算持续时间；同一充电桩的半开时间区间没有超出容量；运行时观察到的结束电量与声明目标一致。

运行时生命周期满足：

```text
initial + adopted = effective
effective = executed + cancelled + unserved
```

因此，v8c 中“声明约 1291 步、物理实际只需约 494 步”的充电持续时间失真已经关闭。

## 3. v8d 的真实结果

| 指标 | M0 | M4 | M4−M0 |
|---|---:|---:|---:|
| Canonical score | 0.6959 | 0.6905 | −0.0054 |
| 规划硬约束可行 | 否 | 否 | 未通过 |
| 硬违约数量 | 7 | 5 | −2 |
| 规划最低电量 | −234.1424 | −227.6470 | +6.4954 |
| 规划能源不可行任务 | 14 | 15 | +1 |
| 规划交通冲突 | 2 | 0 | −2 |
| 仿真任务完成 | 60/60 | 60/60 | 0 |
| 按时任务 | 21/60 | 21/60 | 0 |
| 总迟到 | 8336 | 8072 | −264 |
| 最大迟到 | 766 | 595 | −171 |
| 真实碰撞事件 | 0 | 0 | 0 |
| 边交换冲突 | 0 | 0 | 0 |
| 共享资源等待 | 2 | 0 | −2 |
| 拥堵暴露样本 | 23 | 28 | +5 |
| 接近告警 | 210 | 165 | −45 |
| 仿真最低电量 | 45.6 | 45.6 | 0 |
| 仿真能源失败 | 0 | 0 | 0 |
| 总运行时间（s） | 921.312948 | 1915.535491 | +994.222543 |

M4 改善了迟到、共享资源等待和接近告警，但得分下降，规划能源不可行任务增加，而且最终规划质量仍为 `rejected`。因此，该结果是混合结果，不能解释为 M4 整体优于 M0。

该批次只有一个独立场景簇。Bootstrap 区间退化为单点，permutation/Wilcoxon 的 `p=1`，无法估计场景间方差。分析中的非劣标志只是单样本下碰撞、边交换和能源失败均为零的机械结果，不能作为论文统计结论。

## 4. Judge、Agent 动作与最终计划的真实因果链

M4 的初始算法最佳候选为 `global_auction_based`，其 canonical score 为 0.6959。Mock Judge 请求选择的仍是 Auction 候选，但确定性 feasibility guard 发现七个候选全部硬不可行，最终选择硬违约最少的 `global_ortools_cp_sat`（5 项，而 Auction 为 7 项）。

ChargingResourceAgent 的 `INSERT_CHARGE` 动作确实进入了执行器，并生成临时候选 `global_ortools_cp_sat__opt_r1_3def99019e35`：

- 动作来源 proposal：`cmp_72b12c703c0c40f3`
- 目标：`robot_011 / task_order_0047 / charger_004`
- 物理速率：1.5 电量百分点/步
- 充电持续时间：39 步
- 临时候选得分：0.6905 → 0.6924
- 临时候选 energy risk：下降 9.5015
- 临时候选硬违约：5 → 9
- 临时候选 path failure：增加 1

安全门因此拒绝该临时候选，`adopted_optimized_plan_id=null`。最终仿真仍执行原始 `global_ortools_cp_sat`，其 schedule、path、execution 指纹与 Judge 选择时一致。

所以：

1. `plan_structurally_changed=true` 只证明算法初始 Auction 候选被 Judge guard 换成了 OR-Tools 候选；
2. 它不证明 ChargingResourceAgent 的优化动作进入最终计划；
3. `effective_agent_count=0`、`accepted_proposals=[]` 和三个 optimization changed flags 为 false 是保守且正确的最终贡献归因；
4. 本次所有 Agent 为 `mock_local`，OptimizationAdvisor 为 `mock_fallback`，`real_api_call_count=0`，不能声称真实 LLM 优化有效。

## 5. P0e 阻断一：建议锚点选在最晚负电风险

`ChargingService._build_energy_action_candidate()` 原排序依次使用风险等级、`remaining_battery` 升序和 `sequence_index`。这会选择“最负、最晚”的记录，而不是首个仍可干预的风险边界。

| treatment | 被选任务 | service time | battery before | remaining battery | 在候选中的时间位置 |
|---|---|---:|---:|---:|---|
| M0 | `robot_012 / task_order_0036` | 826 | −177.9304 | −214.0924 | 27/27，最晚 |
| M4 | `robot_011 / task_order_0047` | 692 | −160.3280 | −210.5970 | 31/31，最晚 |

M0 的首个不可行边界实际发生在 t=214，M4 的首个不可行边界发生在 t=86。已经负电的状态不可能作为可执行充电动作的出发点；该缺陷直接导致 M4 临时候选硬违约增加并被拒绝。

P0e 必须改为：按机器人定位第一个阈值越界任务，再按权威 task service start 排序；只有电量有限、尚未耗尽、静态空间可达且按权威移动能耗仍能到达充电器的候选才允许生成。证据必须分别记录 `spatially_reachable` 与 `energy_reachable`，不能仅用一个模糊的 `reachable`。

## 6. P0e 阻断二：规划与执行能源账本不一致

当前 HardConstraint/EnergyRisk 的保守规划估计为：

```text
E_conservative = 0.35 d + 0.03 d w + 0.05 n_turn + 0.10 d c
```

其中，`d` 为路径边数，`w` 为任务载荷，`n_turn` 为转弯数，`c` 为拥堵风险。MAPF 和 Simulation 的执行合同则为：

```text
E_execution = 0.20 d + 0.00 t_idle
```

审计确认 60 个 assignment 的 `path.distance` 均等于各自任务段的真实移动边数，不存在把整条累计路线重复算作单个任务的问题。差异来自两个能耗模型的语义不一致：

| 指标 | M0 | M4 |
|---|---:|---:|
| 规划保守估计总消耗 | 1811.2524 | 1888.6960 |
| 仿真实际模型移动边 | 4058 | 3954 |
| 仿真实际模型移动能耗 | 811.6 | 790.8 |
| 规划最低电量 | −234.1424 | −227.6470 |
| 仿真最低电量 | 45.6 | 45.6 |

MAPF 按 0.2/edge 计算到桩电量并据此确定物理充电时长；HardConstraint 却按保守模型重放同一动作。因此 M0 有 19/23 个动作、M4 有 13/20 个动作在 HardConstraint 中无法达到声明目标，且分别有 4 个、7 个动作被判到桩前已经耗尽。后续充电信用 fail-closed，负值沿任务序列级联。

两套模型可以共存，但不能同时被称为同一个物理硬约束。P0e 采用以下最小、可复现实验合同：

1. 以 `movement_edges × movement_energy_rate_per_edge + idle_steps × idle_energy_rate_per_step` 作为 MRTA、MAPF、HardConstraint 与 Simulation 共享的权威物理可行性账本；
2. 当前冻结研究参数为 0.2/edge 和 0.0/idle-step；
3. 物理充电增益继续读取数据集中的 charger rate；
4. 0.35+payload+turn+congestion 模型保留为保守鲁棒软风险，并保留独立 provenance；
5. 硬约束只由权威账本中的耗尽、到桩不可达、无效资源、容量冲突、充电窗口不足和明确硬保留量触发；
6. `energy_charging_approach_infeasible` 不再重复归入名不副实的 `energy_context_reference_missing`。

## 7. 证据合同待修项

v8d 还暴露两项 P1 因果证据问题：

1. proposal 因果行的 `proposed_plan_id` 被写成回合重排序赢家，但实际动作修改的是 Judge 当前 OR-Tools 候选；应拆分 `round_proposed_winner_id`、`proposal_target_plan_id` 和 `mutated_candidate_plan_id`；
2. 临时候选虽然保留 `source_opinion_id`，正式 registry 中缺少可验证的 `source_opinion_hash`、`source_candidate_evaluation_hash`、`triggered_by_agent_evidence` 和明确 authorship；不能据此严格证明 Agent 来源。

同时，`accepted/applied_structural_action_count` 只表示候选级动作进入执行器，不等于最终计划采纳。后续输出应显式区分 `candidate_action_applied` 与 `final_plan_adopted`，旧字段仅为兼容保留。

## 8. Go / No-Go 判定

- P0d 物理充电器身份、速率、时长、容量和运行时生命周期：**GO**，可作为技术诊断基线冻结。
- v8d 规划—执行统一能源可行性：**NO-GO**。
- 直接启动 `dev_integrated_mechanism_v9`：**NO-GO**。
- 将 v8d 结果写入论文正式效果表：**NO-GO**。

先完成 P0e，再使用相同 dataset/data/config 生成不可覆盖 v8d 的 `dev_charging_physics_alignment_v8e`，仅运行 M0/M4、mock、repeat=1。最低通过条件为：

1. 现代充电动作仍全部具有物理 ID 和精确时长；
2. 充电请求生命周期继续守恒，runtime shortfall 为 0；
3. HardConstraint、MAPF 与 Simulation 使用同一权威能源账本；
4. 不再出现由模型基准不一致造成的 target shortfall；
5. approach warning 不再重复归为 context reference missing；
6. 候选池至少存在一个硬可行方案；
7. M4 的最终规划质量不再为 rejected；
8. Agent 动作若被最终采纳，硬约束不得退化，最终执行指纹必须真实变化；
9. 60/60、0 真实碰撞、0 边交换和 0 能源失败继续保持。

v8e 通过后，才冻结多场景 v9 协议并启动带压力 profile、多随机种子和完整消融组的开发机制门禁。

## 9. 当前可声明与不可声明内容

可以声明：

1. 在当前合成环境和执行能耗合同下，物理充电资源身份、位置、速率、时长、容量占用和执行生命周期已经闭环；
2. v8d 的 43 个计划充电请求全部被运行时真实执行，没有 shortfall、orphan、duplicate 或 unserved；
3. 两个开发 case 均完成 60/60 任务，真实碰撞、边交换和能源执行失败均为 0；
4. Agent 充电动作真实进入临时候选执行器，但因硬约束退化被安全门拒绝，系统没有伪报贡献。

不可声明：

1. v8d 的 M0 或 M4 满足规划硬约束；
2. 规划与执行能量模型已经统一；
3. M4 的 Agent 动作进入最终计划；
4. M4 总体优于 M0；
5. 本次结果证明真实 LLM 优势；
6. 单场景、单种子、单重复支持统计显著性、非劣性或外部有效性；
7. 当前参数来源于真实仓库物理标定；
8. `valid_completed_case=true` 等价于可执行安全方案。

## 10. 测试基线

提交 `16bcf3e...` 在锁定研究环境中执行全量测试：

```text
.venv-research\Scripts\python.exe -m pytest \
  --basetemp=<workspace-unique-temp> \
  -p no:cacheprovider
```

结果为 `1033 passed, 2 warnings in 273.66s`。两条 warning 分别为既有 pytest collection warning 和 Starlette TestClient deprecation。另完成 396 个 Python 文件的 AST 解析，0 失败；`git diff --check` 通过。

Windows 默认系统临时目录存在外部 ACL/锁定问题，直接使用默认 `pytest-of-25330` 会产生 setup PermissionError。正式回归必须继续使用工作区内唯一 `--basetemp`，这不是把测试失败忽略掉，而是隔离已知系统临时目录锁定。
