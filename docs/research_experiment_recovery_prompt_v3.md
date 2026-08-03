# H-MARS 研究优化与论文重建恢复说明（v3）

> 更新时间：2026-08-03。该文件是断电、断网、额度耗尽或更换账号后的唯一当前恢复入口。旧版 v1/v2 保留为历史记录，不覆盖。

## 1. 不可破坏的基线

- 仓库：`E:\Users\xzy\文档\H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台 2`
- 研究分支：`codex/research-experiment-completion`
- 稳定标签：`hmars_v4_real_llm_stable`
- 稳定标签：`hmars_v4_dashboard_light_stable`
- 两个稳定标签不得移动、覆盖或重打。
- 冻结开发证据：`outputs/research/dev_core_v3`
- 冻结分析：`outputs/research_analysis/dev_core_v3_fc7ea7a`
- `dev_core_v3` 只能作为失败机理诊断，不能用于论文证明协作、博弈或重规划有效。

## 2. 已完成的真实开发实验

`dev_core_v3` 绑定提交 `fc7ea7af158b6b10335799dca77a9c898e44e52c`，26/26 实际 case 完成，另有 2 条只读 G5 alias。没有删除、补写或挑选结果。

真实结果表明：

- M0/M2/M4 在两个 seed 的最终计划、得分和执行指标相同；
- G0/G2/G4 同样没有计划差异；
- D2/D4/D5 均触发重规划，但所有候选均被安全验证拒绝；
- 上述结果不能作为论文优势证据。

完整诊断见 `docs/research_dev_core_v3_diagnosis.md`。

## 3. 已定位并修复的根因

1. 增量 GameScoring 漏传 WarehouseState，造成 79–88 项伪硬约束违规；
2. `A2ADebateCoordinator` 折中意见被角色过滤器丢弃；
3. no-op 参数被错误计为 accepted，并可屏蔽有效建议；
4. 优化候选选择没有把显式硬约束可行性放在第一优先级；
5. Agent/Judge 混装参数指令与结构动作；
6. 未采纳优化轮也写入 `adopted_optimized_plan_id`；
7. 研究 runner 未把再生成上下文缺失和 G4/M4 有提议却未执行标为无效 case；
8. 重规划时任务时序、terminal egress 与 MAPF planning order 不一致；
9. 局部重规划丢失旧离场到新任务之间的物理连续性；
10. 充电电量没有从 runtime battery 沿最终路径回放；
11. `aisle_blocked` 只写元数据，没有约束执行；
12. 重规划失败仍把任务标为 `replanned=true`。

当前修复覆盖：权威状态透传、Debate provenance/角色消融、no-op 拒绝、硬约束优先、双指导 schema、计划 provenance、研究完整性门禁、重规划任务序列、terminal egress、能量回放、持久 blocked cells、安全等待与真实 replanned 标记。

## 4. 测试状态

- 修复后全量收集：609 项；
- 全量结果：609 passed，0 failed；
- 耗时：526.5 秒；
- 目标调度/博弈回归：92 项通过；
- 结构动作与核心合同回归：90 项通过；
- 动态重规划目标回归：31 项通过；
- 仅有两条既有警告：`TestAgent` 因自定义 `__init__` 不收集，以及 Starlette/httpx 弃用提示。

测试使用 `--basetemp tmp/...`，没有写入冻结研究 outputs。

## 5. 恢复后的第一步

```powershell
git status --porcelain=v1
git branch --show-current
git rev-parse HEAD
git log -5 --format="%H %s"
git tag --list "hmars_v4_*"
```

若本文件对应的修复尚未提交，应先审计工作树、运行 `git diff --check` 和全量测试，再提交。禁止丢弃或覆盖不明修改。

## 6. 下一执行阶段

1. 固定一个新的完整 Git commit；
2. 创建 `outputs/research/dev_core_v4` 与 `outputs/research_datasets/dev_core_v4`；
3. 使用与 v3 相同的 topology/profile/scale/seeds/treatments，保证修复前后可配对诊断；
4. 运行、verify、freeze，再从冻结快照分析；
5. 检查 M4/G4 是否真实执行建议、算法输入是否变化、计划指纹是否变化、是否被采纳；
6. 检查 D2/D4/D5 是否出现安全验证后的 applied replan；
7. 若开发门槛仍不通过，基于失败 evidence 新建下一代码提交和 campaign，绝不覆盖 v3/v4；
8. 只有开发门槛通过后才运行 `dev_stress`、validation、final 和真实 LLM 矩阵；
9. 论文只能使用冻结 validation/final 证据，不能使用开发调试值作为最终结果。

## 7. `dev_core_v4` 创建模板

在工作树干净且全量测试通过后执行，并将 `$HEAD` 保持为完整 40 位实际提交：

```powershell
$PY = "python"
$RUNNER = "scripts/research/run_campaign.py"
$HEAD = (git rev-parse HEAD).Trim()

& $PY $RUNNER create `
  --campaign-root "outputs/research/dev_core_v4" `
  --dataset-root "outputs/research_datasets/dev_core_v4" `
  --campaign-id "dev_core_v4" `
  --phase development `
  --topologies "parallel_standard" `
  --profiles "balanced" `
  --scales "medium" `
  --seeds "11,23" `
  --treatments "A0,A2,A3,M0,M2,M4,G0,G2,G4,G5,D1,D2,D4,D5" `
  --run-modes "mock" `
  --repeats 1 `
  --dynamic-event-regime standard_dynamic `
  --git-commit $HEAD

& $PY $RUNNER resume --campaign-root "outputs/research/dev_core_v4"
```

完成后依次执行：

```powershell
python scripts/research/campaign_admin.py verify --campaign-root "outputs/research/dev_core_v4"
python scripts/research/campaign_admin.py freeze --campaign-root "outputs/research/dev_core_v4"
python scripts/research/campaign_admin.py verify --campaign-root "outputs/research/dev_core_v4"
```

分析必须读取 frozen snapshot，并使用固定 bootstrap/permutation/random seed；不得从 live attempt 目录手工摘值。

## 8. 论文边界

- 第三章：多约束仓储下异构多智能体协作的全局调度优化；
- 第四章：多目标冲突和动态事件下的多智能体博弈、裁决与安全重规划；
- 当前旧 DOCX 中的旧实验值、系统 ID 和结论均不得直接沿用；
- 最终 DOCX 必须在全部正式实验冻结后重建；
- 所有数据必须能回溯到 campaign、case、attempt、run_id、plan fingerprint、Git commit 和 artifact hash；
- 若正式结果不支持优势，必须如实报告零效应、代价和适用边界，不得修改评分权重制造结论。

## 9. 新会话恢复提示词

```text
继续 H-MARS 的“系统研究优化—真实实验—统计评价—论文完整重建”任务。仓库位于：
E:\Users\xzy\文档\H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台 2

先完整读取 docs/research_experiment_recovery_prompt_v3.md 和 docs/research_dev_core_v3_diagnosis.md，再检查 git status、当前分支、HEAD、最近提交和稳定标签。不得移动 hmars_v4_real_llm_stable 与 hmars_v4_dashboard_light_stable，不得修改或覆盖冻结 outputs/research/dev_core_v3。

dev_core_v3 的真实结果暴露了增量评分上下文、Debate compromise、no-op 指令、结构动作合同和动态重规划连续性缺陷；这些缺陷已在后续工作树/提交中修复，全量测试基线为 609/609 passed。先核对修复是否已提交和工作树是否干净；若未提交，审计并提交。然后用完整实际 commit 创建 dev_core_v4，先重跑相同 26 个 case 和 2 条 alias，verify/freeze/分析后才决定是否进入 dev_stress。禁止伪造、补写、挑选或把开发数据当正式论文数据。只有冻结 validation/final/real-LLM 证据完成后，才重写第三、四章及完整论文 DOCX。
```
