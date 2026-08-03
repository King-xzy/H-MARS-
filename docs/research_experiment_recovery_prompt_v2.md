# H-MARS 研究优化、真实实验与论文重建恢复说明（v2）

> 本文件是 2026-08-03 当前研究任务的恢复入口。原文件
> `docs/research_experiment_recovery_prompt.md` 经字节检查为严格有效的 UTF-8，
> 但内容停留在较早检查点，因此保留为历史记录，不在其上覆盖。本文件按 UTF-8
> 无 BOM 保存。

## 1. 不可破坏的基线

- 仓库：`E:\Users\xzy\文档\H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台 2`
- 当前研究分支：`codex/research-experiment-completion`
- 稳定标签：`hmars_v4_real_llm_stable`
- 稳定标签：`hmars_v4_dashboard_light_stable`
- 两个稳定标签不得移动、覆盖或重打。
- 失败记录不得删除、重写或伪装为有效样本。
- 论文只能引用完成完整性校验、绑定 40 位 Git 提交哈希且被冻结的正式实验证据。

当前最近四个提交如下：

1. `83390577320e898c11c7e40f8217545e58fadc64`  
   `fix: persist terminal lifecycle evidence in campaigns`
2. `dbad13d72c9ff90ce0c5109c00684f8614b6777b`  
   `feat: model terminal robot egress explicitly`
3. `0171cfc74f76fb86a76705ef92b0c9cb5924b58e`  
   `feat: add deterministic research artifact CAS`
4. `2fc68848d014e25bd86c5c15ab2f1da0dffc58d8`  
   `feat: harden research scheduling and runtime semantics`

恢复后第一步必须重新执行：

```powershell
git status --porcelain=v1
git branch --show-current
git log -4 --format="%H %s"
git tag --list "hmars_v4_*"
```

正式 campaign 只能从干净工作树和当前实际 `git rev-parse HEAD` 注册；禁止手工抄写或缩短提交哈希。

## 2. 已完成的 TerminalEgressPlan 语义

已完成并进入实际规划、约束验证、能耗、仿真和研究证据链的终端离场模型，不是只增加字段：

- `RobotTaskSequence.terminal_egress` 显式表示机器人完成最后一项任务后的空载离场。
- 任务本体在工作站交付服务完成时结束；截止期只由任务服务完成时间判定。
- 终端离场从服务结束后的下一时间步开始，不得反向污染任务截止期。
- 离场路径、结束时刻和空载能耗进入机器人总执行计划、物理冲突检查、能源验证及仿真时域。
- 每台机器人绑定唯一、合法、容量为 1 的固定归位泊位；数据契约为：
  - `terminal_semantics_version = 1`
  - `terminal_parking.policy = fixed_home_bay`
  - 每个拓扑提供 16 个合法固定泊位。
- `HardConstraintValidator` 验证交付终点、离场起点与时序、路径连续性、目标泊位、驻留、顶点冲突、换边冲突、窄巷容量、泊位容量及终端能源可行性。
- 仿真中任务在交付点完成；离场阶段没有活动任务标识，机器人在离场时仍为忙碌态，到达后为驻泊态并继续占据物理位置。
- 故障机器人仍是物理障碍；局部重规划从真实观测位置重建离场，不改写已经完成任务的截止期证据。
- 仿真提前终止必须同时满足任务和强制终端离场均已完成。
- 研究指纹已包含离场结构；研究摘要已持久化离场完成、失败、移动边、版本、重规划、驻泊及旧版原地保持等指标。
- 旧计划保持兼容：无显式离场时标记为 `legacy_hold_in_place`，但这不是新研究协议的合格终端语义。

## 3. 当前测试基线

- 显式 TerminalEgressPlan 集成后执行全量测试：**523 collected，523 passed**，约 434.1 秒。
- 全量测试仅有既知警告：测试代理类因自定义 `__init__` 不收集，以及 Starlette/httpx 弃用提示；没有测试失败。
- 随后仅对 campaign summary 做了很小的终端生命周期证据补丁；补丁后相关测试：**40 passed**。
- CAS Batch A 独立测试：**15 passed**。
- 因全量 523 项测试发生在 summary 小修之前，完成后续 CAS 集成和实验基础设施改造后必须再跑一次全量测试，不能把“40 个相关测试通过”等同于新的全量回归。

## 4. 正确的 v3i 根烟测证据

正确、与 Git 提交绑定的开发诊断 campaign：

- campaign：`tmp/traffic_smoke_a3_v3i_root`
- dataset：`tmp/traffic_smoke_a3_v3i_root_datasets`
- 绑定提交：`83390577320e898c11c7e40f8217545e58fadc64`
- case：`case_000001_A3_r01`
- run：`traffic_smoke_a3_v3i_root__case_000001_A3_r01__attempt_0001`
- treatment：A3 / `game_balanced`
- 场景：`parallel_standard__balanced__medium__r12_o60__s0011__none`
- 规模：12 台机器人、60 项任务、seed 11
- 状态：1/1 完成，`valid_completed_case = true`
- 完整性失败：空数组 `[]`
- `strategy_fallback = false`

规划与可行性：

- 计划：`global_game_balanced`
- `hard_constraint_feasible = true`
- 硬约束违反数：0
- 路径规划失败任务数：0
- 规划任务数：60，已分配任务数：60，未分配任务数：0
- canonical/GameScore：0.8077
- 规划交通冲突：0
- 规划顶点冲突：0
- 规划换边冲突：0
- 规划最低电量：13.3458
- 规划低于预警阈值机器人：5
- 规划低于临界阈值机器人：0
- 规划充电决策：3
- 规划任务服务最晚结束时刻：560

真实仿真执行：

- 完成率：1.0
- 完成任务：60
- 失败任务：0
- 仿真任务数：60
- 真实碰撞事件：0
- 换边事件：0
- 窄巷容量事件：0
- 窄巷容量样本：0
- 共享资源等待：0
- 拥堵暴露样本：92
- 邻近告警：186
- 去重的重复帧样本：2
- 最低电量：约 38.0（原始浮点值 `37.9999999999995`）
- 能源执行失败：0
- 实际充电动作：17
- 未服务充电请求：0
- 总时间步：588
- 有效结束时刻：587
- 提前终止原因：`all_tasks_completed`

终端离场：

- `terminal_semantics_version = 1`
- `terminal_parking_policy = fixed_home_bay`
- 计划离场：12
- 完成离场：12
- 失败离场：0
- 离场完成率：1.0
- 离场计划版本数：12
- 离场重规划数：0
- 最终驻泊机器人：12
- 旧版原地保持机器人：0
- 任务路径总距离：2723
- 终端离场距离 / 移动边：329
- 总执行距离：3052
- 终端离场最晚结束时刻：587

时延与运行耗时：

- 按时完成任务：26
- 延迟任务：34
- 按时率：0.4333
- 总延迟：6689
- 延迟任务平均延迟：196.7353
- 全任务平均延迟：111.4833
- 最大延迟：425
- deadline satisfaction normalized：0.4333
- 规划 deadline utility：0.5013
- case 核心执行耗时：58.727594 秒
- campaign 外层记录耗时：59.027207 秒
- 调度耗时：29.404602 秒
- 仿真耗时：5.117384 秒

以上 v3i 结果证明终端离场链路可运行，但截止期表现仍弱。因此它只能作为**开发诊断**，不能作为论文最终实验样本，也不能据此宣称方法优于对照。

## 5. 明确禁止使用的实验记录

### 5.1 v3h：提交哈希手误注册，且从未执行

- 目录：`tmp/traffic_smoke_a3_v3h_root`
- 注册时手工写入的错误哈希：`833905750d340c5beca3ab61e1bc2a03262d27e0`
- 实际正确提交哈希：`83390577320e898c11c7e40f8217545e58fadc64`
- manifest 状态仍为 `created`；目录中只有注册文件和待执行 case，没有有效 attempt 输出。
- 该记录不得执行、续跑、复用、删除或当作证据；保留它用于证明注册阶段也需要 fail-closed 的提交哈希校验。

### 5.2 development_smoke_v1：完整性失败

- 目录：`output/thesis/experiment_evidence/development_smoke_v1`
- 使用短 Git 哈希导致完整性校验失败。
- 23 个 case 均未形成有效完成样本。
- 不得写入论文数据表或与新结果合并。

### 5.3 development_smoke_v2：全部失败

- 目录：`output/thesis/experiment_evidence/development_smoke_v2`
- 23/23 case 处于失败终态。
- 主要原因包括旧版 `average_delay` runner 合同错误，以及 A2/M0 的 OR-Tools 被禁用。
- 约 2.462 GiB 原始文件只能用于失败审计和存储诊断，不得作为论文证据。

## 6. CAS Batch A 当前状态

已提交确定性研究 Artifact 内容寻址存储基础：

- 实现：`src/hmars/monitoring/research_artifact_store.py`
- 测试：`tests/test_research_artifact_store.py`
- 规范化 JSON 序列化。
- gzip level 6、`mtime = 0`，保证压缩结果可复现。
- 同时记录内容 SHA-256 与存储 SHA-256。
- 以内容哈希寻址并支持并发原子去重。
- 引用文件严格、fail-closed 校验。
- 明确区分新引用读取和旧版直接 JSON 读取；引用损坏时禁止退回同名旧文件。
- Batch A 测试 15/15 通过。

CAS 仍只是底层能力。正式实验前必须完成 runner、reader、失败记录和账本集成；否则 campaign 仍会产生大量重复完整 JSON。

## 7. 接下来必须按顺序完成的工作

### Batch B：CAS 写入与读取集成

1. 将 `scripts/research/run_campaign.py` 的 attempt 大对象写入改为 CAS blob + 轻量引用。
2. 修改 `scripts/research/analyze_campaign.py` 和 `src/hmars/monitoring/research_campaign.py` 读取新引用。
3. 旧 campaign 继续从 legacy path 读取；新引用必须严格验证，损坏引用不能静默 fallback。
4. 增加 staging → CAS → reference 的原子提交测试、并发去重测试和压缩率/去重率证据。

### Batch C：失败证据与生命周期

1. 每个失败 attempt 保存结构化 `failure_manifest`，包括阶段、异常类型、消息、输入/配置/代码哈希、已完成 artifact 引用和可恢复性。
2. Windows 文件句柄必须正常关闭；失败记录不得依赖被锁定的临时目录。
3. campaign 恢复必须从账本判断终态，不能通过目录是否存在猜测。

### D 组持久化基线

1. 将 D0/D1/D2/D4/D5 共享的 `frozen_M4_mock` 初始调度结果持久化到 CAS。
2. 后续进程和恢复运行必须读取相同 hash-bound baseline，不得只依赖进程内缓存。
3. 记录 baseline run、来源、调度证据哈希和命中状态，保证动态重规划方法之间真正配对。

### 追加式哈希链账本

1. ledger 每条记录包含前序哈希、当前记录哈希、attempt 状态与 artifact 引用。
2. 禁止覆盖成功或失败终态；重试使用新的 attempt id。
3. 冻结分析前验证整条哈希链、manifest、matrix、数据集、配置、代码和 artifact 引用。

### 开发实验与方法迭代

1. 存储链集成并全量回归后，注册新的开发 campaign；不要复用 v1/v2/v3h。
2. 检查 A/M/G/D 各 treatment 的实际生产控制是否不同，而非只换标签。
3. 先用小规模代表性矩阵检查可行性、效果方向、失败率、运行成本和统计可辨识度。
4. 若多智能体协作或博弈没有稳定改善，应从真实失败证据改方法，再注册新版本，不得调评分权重制造优势。

### 验证、最终与真实 LLM 实验

1. 开发集只用于调试与选定方法，不进入最终显著性检验。
2. 验证集用于预注册方案确认；最终测试集在方法冻结后一次性运行。
3. 确定性/mock 方法层和 `fast_real` LLM 层分开报告；真实 API trace 必须验证 provider、model、token、finish reason、fallback 和 required agents。
4. 任何 fallback、trace 缺失、数据/代码/配置哈希不匹配的 real-LLM case 必须 fail-closed。

### 统计、证据冻结与论文

1. 冻结只读证据快照，报告所有失败和排除原因。
2. 对配对重复实验进行置信区间、效应量和预注册统计检验；动态方法另做安全非劣检验与恢复效率分析。
3. 第三章用真实 A/M 协作证据回答多约束全局调度问题；第四章用 G/D 博弈与动态重规划证据回答多目标冲突和动态恢复问题。
4. 所有旧图、旧表和旧结论只在新的冻结证据支持时才可保留。
5. 最终重建完整 DOCX，按学校模板逐页渲染核验，不得填造、外推或美化任何实验数值。

## 8. 正式大批量实验前的门禁

- 工作树干净，Git 为完整 40 位哈希，且注册哈希等于当前 HEAD。
- 数据集、matrix、配置、代码、评分证据 schema 和事件输入均有稳定哈希。
- 全量测试通过。
- CAS Batch B/C、持久化 D 基线和账本哈希链通过恢复/损坏测试。
- 代表性 smoke 没有无效完成样本或未解释失败。
- 完成磁盘占用和每 case 时间基准评估；当前旧协议估算为 7354 次真实执行加 529 个别名、约 126–155 小时和 0.8–1.0 TiB 未压缩数据，未经协议复核和 CAS 集成不得直接启动。
- 正式 campaign 的 treatment、重复数、主要指标、统计 family、排除规则和停止规则均已预注册。

## 9. 可直接复制的新会话恢复提示词

```text
继续 H-MARS 的“系统研究优化—真实实验—统计评价—论文完整重建”任务。仓库位于：
E:\Users\xzy\文档\H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台 2

先完整读取 docs/research_experiment_recovery_prompt_v2.md，再执行 git status、当前分支、最近四个提交和稳定标签检查。当前研究分支应为 codex/research-experiment-completion；稳定标签 hmars_v4_real_llm_stable 和 hmars_v4_dashboard_light_stable 不得移动。

当前正确检查点是 83390577320e898c11c7e40f8217545e58fadc64。TerminalEgressPlan 已显式进入规划、硬约束、能源、仿真和研究证据；全量测试曾为 523/523 通过，随后 summary 小修的 40 个相关测试通过。CAS Batch A 已完成并有 15 个测试通过。

先确认没有并发代理留下的未提交工作，再继续 CAS Batch B runner/reader 集成、Batch C failure_manifest、D 组持久化 frozen baseline、追加式哈希链 ledger 和对应测试；完成后重新跑全量测试。不要立刻启动正式大 campaign。

开发诊断只可参考 tmp/traffic_smoke_a3_v3i_root；它绑定正确提交并完成 60/60、0 碰撞、0 能源失败、12/12 终端离场，但 deadline 按时率只有 0.4333，绝不能作为最终论文证据。tmp/traffic_smoke_a3_v3h_root 是手抄 commit hash 错误且从未执行的注册，禁止执行或使用。development_smoke_v1 和 development_smoke_v2 都是失败批次，必须保留审计但不得用于论文。

存储与证据基础设施稳定后，注册全新的开发矩阵，逐项审计 A/M/G/D 实际 treatment 差异，依据真实结果迭代方法；随后才执行验证集、冻结后的最终集和真实 fast_real LLM 分层实验。任何数据、代码、配置、trace 或 artifact 完整性失败都必须 fail-closed，不得伪造、补写或挑选结果。最终基于冻结证据重写第三、四章和完整论文 DOCX，并按模板逐页渲染检查。
```

## 10. 恢复时的最小核验命令

```powershell
git status --porcelain=v1
git branch --show-current
git rev-parse HEAD
git log -4 --format="%H %s"
git tag --list "hmars_v4_*"

python -m pytest -q
```

如果全量测试成本暂时过高，允许先运行受影响测试，但在新开发 campaign 启动前仍必须完成一次全量回归并记录准确的 collected/passed/failed 数量。
