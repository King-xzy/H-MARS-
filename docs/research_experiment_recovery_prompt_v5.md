# H-MARS 研究任务恢复说明（v5 实验前）

请从分支 `codex/research-experiment-completion` 继续 H-MARS 研究实验。稳定标签不得
移动；`outputs/research/dev_core_v3`、`outputs/research/dev_core_v4` 及其失败 attempt
均属于历史审计证据，不得删除、覆盖或改写。

## 1. 本说明的证据边界

- 本轮 v5 修复从 v4 诊断提交
  `8a772f4cf75080b31ee068a8d6d800d1079ce07d` 继续开发；恢复时必须用
  `git rev-parse HEAD` 获取实际 v5 检查点，不得把该 v4 基线误写成 v5 代码版本；
- v4 的真实开发诊断见 `docs/research_dev_core_v4_diagnosis.md`；
- 截至本轮代码检查完成时，`outputs/research/dev_core_v5` 和
  `outputs/research_datasets/dev_core_v5` 均未创建；
- 因此本文只规定 v5 的恢复、创建和验收流程，不声明任何 v5 实验结果；
- v4 的单种子数值只能作为开发诊断，不能转写为 v5 结果或论文总体结论。

## 2. 唯一允许的研究运行环境

旧 `.venv` 可见系统级 Anaconda 包，不再用于新研究 campaign。v5 只能使用隔离环境：

```powershell
$PY = ".\.venv-research\Scripts\python.exe"
$env:PYTHONPATH = (Resolve-Path ".\src").Path
& $PY -c "from hmars.monitoring.research_runtime import require_ortools_runtime; import json; print(json.dumps(require_ortools_runtime(), ensure_ascii=False, indent=2))"
```

当前已经实测的环境事实如下，但 campaign 创建时仍须重新运行 preflight：

- Python：3.13.5；
- `include-system-site-packages = false`；
- OR-Tools：`9.15.6755`；
- CP-SAT 最小求解：`OPTIMAL`；
- `requirements-research.lock` SHA-256：
  `a445a078725205ab9044dadd449d181513297a2bc50ef90f658c55948f26a4fe`；
- 当前 runtime contract fingerprint：
  `b22088437d1b3de628a3ba999f911420ddafc03f6d781c568f6459cad04d1086`。

这些哈希是当前环境的观测值，不是允许手工覆盖的常量。`create` 会把实际 runtime
contract 和 fingerprint 写入 campaign config；`resume` 会在领取 case 之前重新计算并
比较。若 lock、Python 或依赖发生变化，应保留旧 campaign 并创建新 campaign，禁止
修改 manifest 来迎合新环境。

禁止事项：

- 禁止用裸 `python`、旧 `.venv` 或 Anaconda Python 创建/恢复 v5；
- 禁止使用 `--skip-environment-verification` 运行可进入论文的数据；
- 禁止在 `.venv-research` 中临时安装未进入 lock 的包后继续原 campaign；
- 禁止把 runtime fingerprint mismatch 记成普通 failed case 后继续运行。

## 3. v5 代码落地后必须先完成的检查

1. 查看共享工作树，确认没有丢失并行修改：

   ```powershell
   git status --short
   git diff --check
   ```

2. 使用 `.venv-research` 运行受影响定向测试，至少覆盖：

   - 增量 GameScoring 与 full chain 使用相同 authoritative state；
   - Agent 指令的适用性、消费位置和因果记录；
   - `required_robot_id` 在全部 MRTA 策略中的求解前硬约束；
   - assignment、schedule、path、execution 四层计划指纹；
   - local、expanded-local、global replan 的连续性、能源和运行时安全验证；
   - runtime contract 创建、冻结和 resume 漂移拒绝。

3. 使用临时 basetemp 运行全量测试。v4 的“609 passed”只是旧提交记录，不能替代
   当前检查点的重新测试。本轮提交前的隔离环境结果为 `693 tests collected`、
   `693 passed`，另有 2 条非失败 warning；恢复后若代码或环境变化，必须重新运行。

4. 审查测试通过后提交全部 v5 代码和 lock，记录新提交：

   ```powershell
   git add .
   git commit -m "research: harden causal optimization and runtime replanning"
   $V5_COMMIT = (git rev-parse HEAD).Trim()
   git status --short
   ```

5. 只有 `$V5_COMMIT` 已确定且工作树满足 campaign 的环境校验后，才能创建 v5。

## 4. `dev_core_v5` 的新建要求

`dev_core_v5` 是新的开发机制验证，不得续写 v4，也不得复制 v4 的 completed case。
第一阶段只运行受本轮修改直接影响的 seed 11 子集：M4、G5、D1、D2、D4、D5。
G5 是与完整 M4 同构的只读分析别名，不得当作第二个独立重复样本。

```powershell
$PY = ".\.venv-research\Scripts\python.exe"
$V5_COMMIT = (git rev-parse HEAD).Trim()

& $PY scripts/research/run_campaign.py create `
  --campaign-root outputs/research/dev_core_v5 `
  --dataset-root outputs/research_datasets/dev_core_v5 `
  --campaign-id dev_core_v5 `
  --phase development `
  --topologies parallel_standard `
  --profiles balanced `
  --scales medium `
  --seeds 11 `
  --treatments M4,G5,D1,D2,D4,D5 `
  --run-modes mock `
  --repeats 1 `
  --git-commit $V5_COMMIT
```

创建后、执行前必须只读核对 `campaign_manifest.json` 和 `matrix.json`：

- `git_commit` 等于 `$V5_COMMIT`；
- `config.research_runtime_fingerprint` 等于本次 preflight 的实际 fingerprint；
- topology/profile/scale/seed/run mode 与上述注册矩阵一致；
- G5 被记录为证据别名，而不是额外执行；
- D1/D2/D4/D5 共享同一内容寻址的 M4 基线合同；
- case 数量、treatment ID 和 dataset hash 无缺失。

恢复或分 case 执行必须继续使用同一解释器：

```powershell
& $PY scripts/research/run_campaign.py resume `
  --campaign-root outputs/research/dev_core_v5 `
  --stop-on-error

# 如需恢复单个已注册 case，只能使用 manifest 中存在的 case_id：
& $PY scripts/research/run_campaign.py resume `
  --campaign-root outputs/research/dev_core_v5 `
  --case-id <registered_case_id> `
  --stop-on-error
```

中断后不得删除失败 attempt。再次 `resume` 应创建新 attempt，并由 ledger、artifact
reference 和 failure manifest 保留完整历史。

## 5. v5 第一阶段机制验收

### 5.1 第三章协作与博弈链

对 M4/G5 只做机制门控，不在一个开发种子上进行显著性结论：

- 所有重生成方案必须具有完整 authoritative validation context；
- 不得出现 `validation_context_incomplete`、`unknown_robot_assignment` 或
  `charging_resource_missing` 等由上下文丢失造成的伪违规；
- 每条 Agent/折中指令必须记录适用证据、验证结果、实际消费算法和拒绝原因；
- `required_robot_id` 必须在 MRTA 求解前生效，禁止求解后改写 `robot_id`；
- 结构动作或参数指令只有真实改变 assignment、schedule、path 或 execution
  fingerprint 时，才能记为结构变化；
- 指令已执行但候选未被采纳时，应记录 `executed_not_adopted`，不得写成
  `proposed_not_executed`；
- 若最终仍无质量增益，应保留负结果并依据 trace 继续诊断，禁止修改冻结评分权重。

M4/G5 的 seed 11 通过机制门控，也只说明执行闭环可信。要支持第三章优势结论，后续
仍须在新 campaign 中加入 M0/M2 等基线，并扩展多 topology、profile、scale 和 seed。

### 5.2 第四章动态重规划链

对 D1/D2/D4/D5 必须验证配对和执行语义：

- 四个处理共享相同 dataset、event hash、初始计划 ID 及初始 execution fingerprint；
- applied replan 必须形成连续的 old/new plan 链，并改变 schedule、path 或 execution
  fingerprint；只改变计划名称不得计为成功重规划；
- benign `no_replan_required` 必须与失败重规划分开统计；
- 旧路径、充电动作、battery curve 和 terminal egress 合并后必须保持时空连续；
- 规划验证与仿真执行使用同口径的顶点冲突、边交换、资源容量和完成时域；
- D2/D4/D5 若发生真实 runtime collision、edge swap、能源失败或未解释的任务丢失，
  不得通过机制门控；
- D4 局部重规划耗时是否小于 10 秒、D4/D5 是否改善完成率和延迟，只能从本次真实
  artifact 读取，不得预填预期值。

## 6. 第一阶段之后的决策

1. 若任何 case failed/invalid，先保存根因和 attempt，再修代码并创建新的 campaign
   版本；代码提交变化后禁止继续把旧 campaign 当作同版本证据。
2. 若机制可信但 outcome 没有优势，依据真实 trace 调整研究方法，不得通过改
   GameScoring 权重、删负样本或挑 seed 制造提升。
3. 只有 seed 11 机制门控通过后，才能设计多 topology/profile/scale/seed 的
   development stress、validation 和 final test。
4. 真实 DeepSeek `fast_real/full_real` 子集最后单独运行；Mock、fallback 和 real API
   必须分层报告。
5. 论文只能使用冻结、hash-valid、treatment-integrity-valid 且可回溯到 commit、
   runtime fingerprint、case、attempt 和 artifact hash 的结果。

## 7. 真实性红线

- 不补写、手改、复制、插值或推测任何实验数值；
- 不把 v3/v4 结果改名为 v5 结果；
- 不把 G5 alias 当作独立样本；
- 不把 failed、invalid、fallback 或 benign skip 混成成功重规划；
- 不删除负结果和失败 attempt；
- 不把 Mock 结果标为真实 LLM；
- 不以单个开发种子宣称统计显著或总体优越；
- 不在环境、lock、代码提交或数据变化后继续复用旧 manifest。
