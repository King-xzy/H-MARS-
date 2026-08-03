# H-MARS 研究优化与论文实验恢复说明

本文件用于任务因停电、断网、API 配额或会话中断后恢复。任何后续执行者都必须先读取本文件、Git 状态、实验账本和最新检查点，不得从头覆盖已有证据。

## 可直接复制的新会话恢复提示词

> 继续 H-MARS 的“研究优化—真实实验—统计评价—论文重建”任务。仓库位于
> `E:\Users\xzy\文档\H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台 2`。
> 先完整读取 `docs/research_experiment_recovery_prompt.md`，再检查
> `git status --short --branch`、最新提交、`output/thesis/experiment_evidence/` 下的
> campaign manifest/ledger 和未完成 case。当前研究分支应为
> `codex/research-experiment-completion`；稳定标签
> `hmars_v4_real_llm_stable` 与 `hmars_v4_dashboard_light_stable` 不得移动。
> 必须延续已有实验，不得删除或覆盖失败记录，不得伪造数据，不得通过改变评分权重制造优势。
> 按账本 `--resume` 恢复尚未完成阶段，完成系统优化、真实对比/消融/动态/LLM
> 分层实验、统计检验和论文 DOCX 重建；最终逐页渲染核验。

## 当前稳定点

- 稳定标签：`hmars_v4_real_llm_stable`
- 稳定标签：`hmars_v4_dashboard_light_stable`
- 研究分支：`codex/research-experiment-completion`
- 研究任务起始检查点：`3114668 chore: checkpoint professional evidence presentation`
- 研究实现检查点：执行 `git log -1 --oneline` 获取；正式 campaign 必须绑定
  当前干净提交，不得使用起始检查点代替。
- 旧实验只作为优化前历史基线，不得作为新方法最终结果。

## 已完成的研究基础设施

- 483 项全量回归测试通过（2026-08-03，约 431.4 秒）。
- 五种独立仓库拓扑、五种负载画像和三种规模均由确定性生成器产生并验证。
- A0–A7 为八种真实候选生成策略；CP-SAT 的实际状态、gap、耗时和 fallback
  均进入证据。
- M0–M4、G0–G5 和 D0/D1/D2/D4/D5 已具备不同的生产执行语义，不是只换标签。
- GameScoring 权重保持冻结；任务覆盖、截止期、负载和充电响应的分母/口径已修正，
  评分证据 schema 为 `game_scoring_evidence_v2`。
- HardConstraint 从完整任务、机器人、地图、充电资源和路径重算，缺证据时
  fail-closed。
- 仿真按真实移动边扣电、执行充电动作、保留未分配任务、累计真实距离，并区分
  碰撞、换边、共享资源等待、拥堵暴露和邻近告警。
- 规划与仿真已补齐机器人首次任务前、任务间和最终停驻的物理占位；旧计划的
  未来预约仅从新路线的真实出发时刻起替换，不再产生“幽灵后缀”。阻塞通道
  样例的单事件安全重规划已由约 38--53 秒降至约 8.95 秒。
- 充电动作已验证物理充电桩、半开正时长区间、路径驻留、到桩前能源可达性，
  并修复跨计划版本重复计数、当前时刻重复回放和局部重规划丢失充电动作。
- 新鲜 A3 开发烟测 `tmp/traffic_smoke_a3_v3e/` 得到 60/60 任务完成、0 路径
  失败、0 真实碰撞、0 边交换、0 窄巷容量事件、15/15 充电执行、0 能源失败、
  最低电量 45.8；该结果仅为开发诊断，不得作为最终论文样本。
- 动态事件对规划链不可见；通道阻塞和事件时刻由预注册 seed 生成，未生效事件
  不伪造重规划。
- D 组共享同一 `frozen_M4_mock` 初始计划；M4/G5 共用一次完整处理证据。
- Campaign 冻结同时保留成功与失败终态，分析器支持只读快照、配对污染审计、
  失败率分母、预注册统计 family 和安全非劣检验。

## 中断后应继续的阶段

按顺序执行，不得跳到论文填数：

1. 确认工作树干净且 483 项测试仍通过。
2. 将当前临时的 `task_service_end_times + 拼接返航路径` 升级为显式
   `TerminalEgressPlan`，并在研究数据中声明唯一停车位；正式实验前必须消除
   卸货后返航仍按任务载荷计能的模型债。
3. 增加确定性 gzip 内容寻址证据存储、失败证据清单、D 组持久化共享基线和
   append-only ledger，先兼容读取再切换新 campaign 写入。
4. 运行新的 development smoke，审计 A/M/G/D 的真实处理差异和事件暴露。
5. 仅根据开发集修复实现缺陷；失败 campaign 原样保留。
6. 运行 validation，按 `docs/research_experiment_protocol.md` 的冻结条件判断。
7. 方法冻结后运行 final_test、ablation 和真实 LLM 分层实验。
8. 冻结 `evidence_snapshot.json`，只读统计分析。
9. 仅从冻结证据生成论文表图、正文和 DOCX，并逐页渲染核验。

## 恢复时的第一组命令

```powershell
git status --short --branch
git log -5 --oneline
git tag --list "hmars_v4*"
& ".venv\Scripts\python.exe" -m pytest -q
```

若 `.venv` 不存在：

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) ".uv-cache"
uv venv .venv --system-site-packages --python E:\Anaconda\python.exe
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
```

不得把 `.env`、API Key、完整认证头或密钥值写入日志、论文、实验清单或 Git。

## 不可违反的证据原则

1. 每个结果必须来自可复现运行，并绑定 Git 提交、数据哈希、配置哈希、随机种子和运行模式。
2. 失败、超时、回退和负向结果必须保留；不得只挑选有利样本。
3. `mock`、`fast_real`、`full_real` 必须明确区分；真实 API 失败后 fallback 的结果不能标为真实 LLM。
4. CP-SAT 只有在 `actual_strategy` 为 `ortools_cp_sat` 时才计作 CP-SAT，不得把拍卖 fallback 计入。
5. 论文中的表、图、数值和结论只能从冻结的 `evidence_snapshot.json` 生成。
6. 方法开发集与最终测试集必须分离。最终测试集冻结后，不得根据结果继续调参；若确需改方法，创建新 campaign 并完整重跑。
7. 不得通过修改 GameScoring 权重、阈值或统计口径来制造优势。

## 计划中的研究处理组

第三章协作：

- M0：固定算法候选与评价，无 Agent；
- M1：纯 DispatcherAgent，允许经验证的动作，关闭 OptimizationAdvisor；
- M2：多专业智能体评价但不执行建议；
- M3：多专业智能体、OptimizationAdvisor、参数指令与重算；
- M4：完整协作，增加经验证的结构化动作；
- 独立 ablation phase：从 M4 移除专业角色、OptimizationAdvisor 或
  ParameterValidator；每个消融使用唯一处理编号。

第四章博弈：

- G0：无博弈；
- G1：多数投票；
- G2：单轮效用聚合；
- G3：定向质疑；
- G4：折中候选生成；
- G5：完整多轮博弈、Judge、可执行优化与安全验证；与完整 M4 共用一次
  哈希绑定证据，不重复执行后冒充独立样本。

动态重规划：

- D0：静态参考；
- D1：事件但不重规划；
- D2：全局重规划；
- D3：历史不安全局部重规划，只保留旧失败证据，不重新生成；
- D4：带保留后缀预约和跨边界安全守卫的局部重规划；
- D5：D4 扩展影响域，失败后回退全局重规划。

## 完成判据

- 全量自动化测试通过；
- 至少五种独立仓库拓扑通过连通性和任务可达性验证；
- 对比实验、消融实验、动态事件实验和 LLM 模式实验均由真实运行生成；
- 保存原始案例、失败案例、统计代码、置信区间、效应量和多重比较校正；
- 第三章只陈述协作实验支持的结论，第四章只陈述博弈/重规划实验支持的结论；
- 最终 DOCX 按用户提供论文模板生成并逐页渲染检查。

## 回退

查看稳定版本：

```powershell
git switch --detach hmars_v4_dashboard_light_stable
```

恢复研究分支：

```powershell
git switch codex/research-experiment-completion
```

不要使用 `git reset --hard`，不要移动或覆盖稳定标签。
