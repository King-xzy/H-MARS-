# H-MARS 研究实验执行计划 v3

## 1. 文档目的与适用边界

本文档给出方法开发、验证、最终测试和真实 LLM 实验的预注册执行矩阵。所有计数均按当前 `scripts/research/run_campaign.py` 的实际展开规则核算；本文档只提供命令模板，不执行任何实验。

本计划遵循以下边界：

1. 每个正式 campaign 必须绑定创建时的完整 40 位小写 Git commit、配置哈希、数据哈希和矩阵哈希。
2. 验证集或最终测试集开始后，不得依据结果修改同一 commit 下的方法、评分权重、阈值或场景。如果必须修改，应保留原 campaign，回到 development 创建新 commit 和新 campaign。
3. `G5` 与完整 `M4` 是同一条生产执行链。`G5` 只能作为指向同一条哈希有效 `M4` 证据的只读别名，不能重复执行，也不能计作独立样本。
4. 同一场景下的技术重复用于估计运行随机性。统计推断前必须在场景内聚合，不能把重复次数当作独立样本量。
5. 失败、超时、真实 LLM fallback、证据不完整和完整性校验失败均进入预注册执行分母，不得删除或用无限重试“清零”。
6. 本文的“执行数”指真正启动一次生产执行器的注册 case；“别名数”不执行算法；“分析记录数”是执行数与只读别名数之和。

## 2. 计数规则和统计单位

### 2.1 基础场景块

在固定动态事件制度下，场景块数定义为：

\[
B=|\mathcal{L}|\times|\mathcal{P}|\times|\mathcal{S}|\times|\mathcal{K}|,
\]

其中，\(\mathcal{L}\) 为拓扑集合，\(\mathcal{P}\) 为负载剖面集合，\(\mathcal{S}\) 为规模集合，\(\mathcal{K}\) 为随机种子集合。若同一 campaign 跨越多个动态事件制度，还须乘以事件制度集合 \(|\mathcal{E}|\)。同一布局与任务在不同事件制度下属于匹配条件，不因此被视为新的随机独立样本。当前代码支持：

- 拓扑：`sparse_wide`、`parallel_standard`、`dense_narrow`、`multi_resource`、`asymmetric_bottleneck`；
- 负载剖面：`balanced`、`deadline_pressure`、`energy_pressure`、`congestion_pressure`、`mixed_risk`；
- 规模：`small`（8 台机器人、40 个订单）、`medium`（12 台机器人、60 个订单）、`large`（16 台机器人、80 个订单）；
- 动态事件制度：`standard_dynamic` 或 `high_disruption`。

### 2.2 处理组展开

- A 组算法和 D 组重规划处理在 runner 内采用 `deterministic` 有效模式；CLI 仍传入合法的 `--run-modes mock`，但不会把 A/D 组错误标成 mock LLM。
- M/G 组按 CLI 指定的 `mock`、`fast_real` 或 `full_real` 模式分别执行。
- 当处理列表同时含 `M4` 和 `G5` 时，实际只执行 `M4`；每条 `M4` 证据派生一条 `G5` 只读别名。
- 一个 case 的多次 attempt 是恢复记录，不是额外实验执行，也不是额外独立样本。

### 2.3 配对分析单位

主要配对分析单位是 `scenario_cluster_id`，即固定拓扑、负载剖面、规模、种子及事件制度形成的一个预注册场景块。处理组在同一场景块内配对。该固定因子网格不是从无限总体随机抽取的 iid 样本，统计结论只推广到预注册场景网格及明确相邻条件。LLM 技术重复先按“场景块 × 运行模式 × 处理”聚合：连续指标取重复均值并保留标准差与范围；安全或成功二元指标采用“全部重复成功才为成功”或“任一重复出现不利事件即为不利”的保守规则。

因此：

- 25 个场景中，每个“运行模式 × 处理”各有 3 次技术重复；每个配对比较仍只有 25 个预注册分析块，不能写成 75 个独立样本；
- `M4` 和其 `G5` 别名共享一个执行事实，分析块只计一次；
- 同一场景的多个处理是配对观测，不能把处理数乘入分析块数量；
- 失败 repeat 仍进入执行失败分母，并使该场景块在连续指标推断中标记为不完整，不能插补。

D 组每个场景块只内部构建一次共享的冻结 `M4` 基线。该内部构建不增加注册 case 数，但必须单独报告次数和耗时；本计划共含 \(2+9+25+12+75=123\) 次内部基线构建。比较 D1/D2/D4/D5 的运行成本时，须剔除该一次性构建耗时或按同一规则摊销，禁止让首个 case 承担全部成本而造成顺序偏差。

## 3. 开发阶段

开发阶段允许根据缺陷证据修改实现，但每次修改后必须新建 campaign。开发结果用于形成方法，不作为最终论文主结论。

### 3.1 `dev_core`：26 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `development` |
| topology | `parallel_standard` |
| profile | `balanced` |
| scale | `medium` |
| seed | `11,23` |
| static treatments | `A0,A2,A3,M0,M2,M4,G0,G2,G4,G5` |
| dynamic treatments | `D1,D2,D4,D5` |
| requested mode | `mock` |
| repeat | `1` |
| dynamic regime | `standard_dynamic` |
| 预注册场景块（配对分析单元） | 2 |

每个场景块实际执行：3 个 A 组 + 3 个 M 组 + 3 个 G 组（`G0/G2/G4`）+ 4 个 D 组，共 13 次。`G5` 由 `M4` 派生，不执行。

\[
2\times(3+3+3+4)=26\text{ executions},\qquad 2\text{ aliases}.
\]

### 3.2 `dev_stress`：117 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `development` |
| topology | `dense_narrow,multi_resource,asymmetric_bottleneck` |
| profile | `deadline_pressure,energy_pressure,congestion_pressure` |
| scale | `medium` |
| seed | `23` |
| treatments | 与 `dev_core` 相同 |
| requested mode | `mock` |
| repeat | `1` |
| dynamic regime | `high_disruption` |
| 预注册场景块（配对分析单元） | \(3\times3=9\) |

\[
9\times13=117\text{ executions},\qquad 9\text{ aliases}.
\]

### 3.3 开发停止门槛

只有同时满足下列条件，才能使用新 commit 创建验证集：

1. 26 次 `dev_core` 和 117 次 `dev_stress` 均达到可校验终态；不存在 `pending`、`running` 或 `invalid_completed` case。
2. ledger、CAS 引用、failure manifest、terminal egress、数据集合同及 case 输入哈希全部有效。
3. A2 必须证明实际运行 CP-SAT；fallback 只能作为失败证据，不能标记为 A2 成功。
4. M4 相对 M2 至少产生一类可追溯的结构变化，并能追溯到被采纳且通过验证器的动作。
5. D4/D5 的共享初始计划指纹和事件脚本哈希一致；任何新计划在应用前通过跨边界硬约束验证。
6. 真实碰撞、边交换和能源执行失败不得因指标改名而被隐藏；共享资源等待和拥堵暴露不得误记为碰撞。
7. 若未达到门槛，保留失败 campaign，在 development 修复后以新 commit、新 campaign 重跑；不得选择性删除不利场景。

## 4. 验证阶段：735 次执行

验证集固定使用种子 37。四个 campaign 相互独立，均绑定同一方法 commit；验证结果只用于“是否冻结方法”，不用于继续挑选阈值。

### 4.1 `validation_static`：325 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `validation` |
| topology | 全部 5 种 |
| profile | 全部 5 种 |
| scale | `medium` |
| seed | `37` |
| treatments | `A0,A2,A3,M0,M1,M2,M3,M4,G0,G1,G2,G3,G4,G5` |
| requested mode | `mock` |
| repeat | `1` |
| 预注册场景块（配对分析单元） | \(5\times5=25\) |

每个场景块实际执行 3 个算法、5 个协作处理和 `G0` 至 `G4` 五个博弈处理，共 13 次；`G5` 是 `M4` 别名。

\[
25\times13=325\text{ executions},\qquad25\text{ aliases}.
\]

### 4.2 `validation_ablation`：225 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `ablation` |
| topology | 全部 5 种 |
| profile | 全部 5 种 |
| scale | `medium` |
| seed | `37` |
| treatments | `M4,M4@dispatcher,M4@order_priority,M4@robot_resource,M4@traffic_safety,M4@charging_resource,M4@rule_rag,M4@optimization_advisor,M4@parameter_validator` |
| requested mode | `mock` |
| repeat | `1` |
| 预注册场景块（配对分析单元） | 25 |

\[
25\times9=225\text{ executions}.
\]

每个消融必须在证据中显示 `strict_role_ablation` 已实际生效；仅删除展示字段或意见表行不构成消融。

### 4.3 `validation_dynamic`：125 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `validation` |
| topology | 全部 5 种 |
| profile | 全部 5 种 |
| scale | `medium` |
| seed | `37` |
| treatments | `D0,D1,D2,D4,D5` |
| requested mode | `mock`（有效执行模式为 `deterministic`） |
| repeat | `1` |
| dynamic regime | `standard_dynamic` |
| 预注册场景块（配对分析单元） | 25 |

\[
25\times5=125\text{ executions}.
\]

### 4.4 `validation_high_disruption`：60 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `validation` |
| topology | `dense_narrow,multi_resource,asymmetric_bottleneck` |
| profile | `deadline_pressure,energy_pressure,congestion_pressure,mixed_risk` |
| scale | `medium` |
| seed | `37` |
| treatments | `D0,D1,D2,D4,D5` |
| requested mode | `mock`（有效执行模式为 `deterministic`） |
| repeat | `1` |
| dynamic regime | `high_disruption` |
| 预注册场景块（配对分析单元） | \(3\times4=12\) |

\[
12\times5=60\text{ executions}.
\]

### 4.5 验证计数与方法冻结门槛

\[
325+225+125+60=735\text{ actual executions}.
\]

另有 25 条 `G5` 只读别名，因此验证阶段共有 760 条分析记录，但独立执行分母仍为 735。

方法冻结必须满足：

1. 四个 campaign 的 735 个注册执行全部进入哈希有效终态；失败和超时可以作为终态冻结，但必须留在分母。
2. `validation_static` 中 M4 的硬可行率不低于 M0/M2；M4 相对 M2 存在经验证的计划结构变化，且完成率、截止期或安全指标至少一项改善而无显著安全退化。
3. A2 的求解状态、实际策略和任何 fallback 完整可审计。
4. 九个消融处理均显示目标角色或组件在 Agent、Debate、Judge、Optimization 全链路中真实禁用。
5. D 组同一场景共享同一 `frozen_M4_mock` 初始计划、事件哈希和重复编号；任一配对污染都阻止 D 组推断。
6. D4/D5 不产生机器人任务区间重叠；D5 的真实碰撞、边交换和能源失败对 D1 满足预注册非劣条件，并在恢复质量上优于 D1；D5 的典型重规划耗时低于 D2。
7. 高扰动事件必须逐事件报告 injected/effective/affected/replan attempted/applied；无效事件如实保留，不伪造成系统成功或失败。
8. 所有失败、timeout、abandoned/interrupted attempt 均能由 `failure_manifest.json` 和 ledger 哈希追溯。

若任一冻结门槛不满足，不进入最终测试；保留验证证据并回到 development。

## 5. 最终测试阶段

最终测试固定使用未参与开发和验证的种子 `41`。主静态和动态矩阵覆盖全部 5 种拓扑、5 种负载剖面与 `small,medium,large` 三种规模，形成 75 个预注册场景块；算法面板预先限定为其中 25 个 `medium` 场景。方法冻结后只运行一次；看到结果后不得调参。

### 5.1 `final_static_primary`：525 次执行和 75 条别名

| 字段 | 精确取值 |
|---|---|
| phase | `final_test` |
| topology | 全部 5 种 |
| profile | 全部 5 种 |
| scale | `small,medium,large` |
| seed | `41` |
| treatments | `M0,M1,M2,M4,G0,G1,G2,G5` |
| requested mode | `mock` |
| repeat | `1` |
| 预注册场景块（配对分析单元） | \(5\times5\times3=75\) |

实际处理为 `M0,M1,M2,M4,G0,G1,G2` 七个：

\[
75\times7=525\text{ executions},\qquad75\text{ G5 aliases}.
\]

因此该 campaign 产生 600 条分析记录，其中 525 条是真实执行，75 条是不执行的 G5 证据别名。

### 5.2 `final_algorithm`：150 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `final_test` |
| topology/profile | 全部 5 种拓扑 × 全部 5 种负载剖面 |
| scale/seed | `medium` / `41` |
| treatments | `A0,A1,A2,A3,M0,M4` |
| requested mode | `mock`；A0–A3 的有效模式为 `deterministic`，M0/M4 的有效模式为 `mock` |
| repeat | `1` |
| 预注册场景块（配对分析单元） | 25 |

\[
25\times6=150\text{ executions}.
\]

`A0`、`A1`、`A2`和 `A3` 分别代表最近邻、拍卖、真实 CP-SAT 与 game-balanced 传统基线；`M0`和 `M4` 提供统一候选评价与完整协作参照。A2 必须保留求解器终态，fallback 不得冒充 CP-SAT 结果。

### 5.3 `final_dynamic_high`：300 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `final_test` |
| topology/profile/scale/seed | 与 `final_static_primary` 完全相同 |
| treatments | `D1,D2,D4,D5` |
| requested mode | `mock`（有效执行模式为 `deterministic`） |
| repeat | `1` |
| dynamic regime | `high_disruption` |
| 预注册场景块（配对分析单元） | 75 |

\[
75\times4=300\text{ executions}.
\]

### 5.4 最终阶段计数口径

\[
525+150+300=975\text{ actual executions}.
\]

`final_static_primary` 另派生 75 条 `G5` 只读别名，因此最终阶段共有 1050 条分析流记录，但执行失败率和运行成本的分母为 975。`G5` 只用于从同一 M4 证据构造预注册的第四章比较，不进入独立执行分母。

### 5.5 最终冻结门槛

1. 三个 campaign 必须绑定相同冻结 commit、同一评价权重哈希和相同数据生成器版本。
2. 975 个实际执行全部进入可校验终态；不得因某个场景结果不利而重跑或删除。
3. `final_static_primary` 的 75 个 G5 alias 均须携带源 M4 case、输入哈希和输出哈希，并标记 `executed_independently=false`。
4. 最终报告只读取冻结后的 `evidence_snapshot.json`、`failure_manifest.json` 和内容寻址 artifact；不读取工作目录中的 latest 文件。
5. 任何最终测试后的方法修改都使本批结果成为历史失败版本；新方法必须从 development 重新开始。

## 6. 真实 LLM 阶段：3 个 campaign、214 次 workflow/case 执行

### 6.1 `llm_pilot`：4 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `llm_pilot` |
| topology | `parallel_standard,asymmetric_bottleneck` |
| profile | `balanced,mixed_risk` |
| scale | `medium` |
| seed | `23` |
| treatments | `M4` |
| mode | `fast_real` |
| repeat | `1` |
| 预注册场景块（配对分析单元） | 4 |

\[
2\times2\times1=4\text{ executions}.
\]

pilot 只用于验证 provider/model、8 个 Agent、OptimizationAdvisor、trace hash、token、finish reason、retry 和 fallback 合同，不用于显著性结论。

### 6.2 `llm_fast_matrix`：150 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `llm_matrix` |
| topology | 全部 5 种 |
| profile | 全部 5 种 |
| scale | `medium` |
| seed | `41` |
| treatments | `M4` |
| modes | `mock,fast_real` |
| repeat | `3` |
| 预注册场景块（配对分析单元） | 25 |

\[
25\times2\text{ modes}\times3\text{ repeats}=150\text{ executions}.
\]

其中 75 次调用 `fast_real`，75 次为配对 mock 控制。三个重复先在每个“场景块 × mode”内聚合，每个配对比较仍只有 25 个预注册分析块。

### 6.3 `llm_full_subset`：60 次执行

| 字段 | 精确取值 |
|---|---|
| phase | `llm_matrix` |
| topology | 全部 5 种 |
| profile | `balanced,mixed_risk` |
| scale | `medium` |
| seed | `41` |
| treatments | `M4` |
| modes | `fast_real,full_real` |
| repeat | `3` |
| 预注册场景块（配对分析单元） | \(5\times2=10\) |

\[
10\times2\text{ modes}\times3\text{ repeats}=60\text{ executions}.
\]

该子集在同一 campaign 内提供 fast_real 与 full_real 的完整配对，并以 3 次技术重复估计模型随机性。同一 seed、拓扑、负载和规模的 mock 参照已在 `llm_fast_matrix` 内预注册；跨 campaign 联合只能在 Git commit、dataset hash、评价权重哈希、数据生成器与终态语义版本、场景块身份及预先定义的执行配置投影哈希全部一致时用于描述性补充，不能要求两个结构不同的 campaign 具有相同完整 `config_hash`，full-vs-fast 主检验也不依赖该拼接。

### 6.4 LLM 计数口径修正

\[
4+150+60=214\text{ campaign executions}.
\]

但 214 不是“214 次真实 API 请求”。按上述设计：

\[
4+(25\times3)+(10\times2\times3)=139\text{ workflows containing real API calls},
\]

其余 75 次是 `llm_fast_matrix` 中预注册的 mock 对照。每次包含真实 API 调用的 workflow 内部含 8 个核心 Agent 和 OptimizationAdvisor 等多次请求，因此论文必须分开报告“workflow 执行数”、“LLM request 数”和“token 数”，不能互相替代。

### 6.5 LLM 停止和冻结门槛

1. pilot 的 4 次 fast_real 必须全部满足真实 API 身份合同后，才创建 fast matrix。
2. `fast_real` 和 `full_real` 中任何 fallback、mock source、缺失 provider/model、错误 run_id、缺失 prompt/context hash 或未恢复调用失败，都将该 repeat 标记为失败；不得以 fallback 输出替代真实 LLM 证据。
3. 内部 retry 按运行时预注册配置执行；campaign 级不得因输出分数低而重跑。仅可对明确的基础设施中断创建新 attempt，且旧 attempt 永久保留在 failure manifest。
4. 每个场景块只有所有预注册 repeat 都有效时才进入连续指标推断；失败 repeat 仍进入执行失败率和 LLM 可靠性分母。
5. full subset 仅在 pilot 和 fast matrix 冻结且 API 时间/费用预算可接受后运行；预算不足时如实缩减新预注册矩阵，不能用 fast_real 冒充 full_real。
6. LLM 阶段是方法冻结后的正交补充研究。pilot、fast matrix 或 full subset 的任何结果均不得回流修改方法、权重或阈值；否则最终测试与 LLM 证据同时作废，必须回到 development。final、fast matrix 与 full subset 中相同 seed/scenario 的观测不得合并为独立复制。

## 7. 统一失败分母与冻结规则

### 7.1 执行层分母

- 执行失败率分母：该 campaign 全部预注册实际 executions；别名不进入分母。
- repeat 级 LLM 可靠性分母：全部预注册 repeat，包括 timeout、fallback 和无效 trace。
- attempt 级中断：在 `failure_manifest.json` 单独报告，但同一 case 的恢复 attempt 不增加预注册执行数。
- G5 alias：继承源 M4 的事实用于描述性或预注册配对，不重复增加成功数、失败数或样本量。

### 7.2 连续指标与二元指标

- 连续指标只使用完整、哈希有效的场景块；同时报告注册块、完整块和不完整块数量，不插补。
- 重复先在场景内聚合，再进行配对置换、Wilcoxon、Bootstrap 或效应量分析。
- 安全二元指标按场景块保守聚合；非劣结论必须满足预注册单侧置信界，不得以 `p>0.05` 宣称非劣。

### 7.3 freeze 前的强制检查

每个正式 campaign 只有在以下条件均满足时才能冻结：

1. `pending=0`、`running=0`、`invalid_completed=0`，每个注册 case 是 hash-valid `completed` 或可追溯 `failed/timeout` 终态；
2. `ledger_valid=true`、`failure_manifest_valid=true`；
3. CAS descriptor、blob 内容哈希、completion checkpoint 和 terminal result 哈希全部有效；
4. 当前完整 Git HEAD 与 campaign manifest 一致，正式阶段工作树无已跟踪修改；
5. D 组配对指纹、事件脚本和 frozen M4 baseline 校验通过；
6. LLM 正式组的 real-api contract 校验通过，否则对应 case 作为失败冻结；
7. freeze 后只允许只读分析，禁止覆盖 snapshot、重写 terminal result 或移动稳定标签。

### 7.4 各 campaign 的专属停止/冻结门槛

| campaign | 继续下一阶段前必须满足的专属门槛 | freeze 处理 |
|---|---|---|
| `dev_core_v3` | A2/M/G/D 各处理实际身份正确；无缺失 stage；核心计划与仿真合同可追溯 | 可冻结为诊断快照，不作为论文主结论 |
| `dev_stress_v3` | 中等规模下的窄通道、多资源和非对称瓶颈高扰动无指标口径错误；terminal egress、碰撞去重、能源和 D 组跨边界安全合同通过 | 可冻结为压力诊断快照；失败不得删除 |
| `validation_static_v3` | M4 对 M0/M2 的主比较和 G0–G5 梯度具备完整配对；A2 无伪 fallback | 达到统一 freeze 检查后冻结；否则停止验证 |
| `validation_ablation_v3` | 9 个处理身份唯一；8 个目标角色/组件消融均有实际执行证据 | 消融身份或配对污染时禁止冻结为有效消融证据 |
| `validation_dynamic_v3` | 每个场景的 D0/D1/D2/D4/D5 共享基线与事件哈希；D4/D5 应用前验证有效 | 配对审计通过后冻结 |
| `validation_high_disruption_v3` | 12 个压力场景的事件暴露分类完整；无效事件不被改写为成功重规划 | 事件证据和安全边界通过后冻结 |
| `final_static_primary_v3` | 525 个执行终态与 75 条 alias 来源绑定全部有效 | 一次性冻结；结果出现后禁止改方法 |
| `final_algorithm_v3` | A0/A1/A2/A3/M0/M4 实际策略与统一评价器身份正确，且 25 个中等规模场景可与主矩阵的对应子集配对 | 一次性冻结 |
| `final_dynamic_high_v3` | D1/D2/D4/D5 的 75 个场景共享冻结初始计划，运行冲突和恢复指标完整 | 一次性冻结 |
| `llm_pilot_v3` | 4 次均为 `real_api`，required Agent 与 OptimizationAdvisor trace 完整，fallback 为 0 | 通过后冻结，再创建 fast matrix |
| `llm_fast_matrix_v3` | 25 个场景的 mock/fast_real 配对注册完整；每个 mode 的 3 个重复均有终态 | 失败 repeat 保留在分母，完整性通过后冻结 |
| `llm_full_subset_v3` | 10 个场景的 fast_real/full_real 配对与各3次重复完整；full_real 身份和费用/耗时证据有效 | 冻结后才允许做模式比较 |

## 8. CLI 命令模板（仅模板，不执行）

以下示例适用于 PowerShell。执行前应人工确认当前分支、工作树、API 配置和磁盘预算。

```powershell
$PY = ".\.venv\Scripts\python.exe"
$RUNNER = "scripts/research/run_campaign.py"
$ADMIN = "scripts/research/campaign_admin.py"
$HEAD = (git rev-parse HEAD).Trim()
```

### 8.1 开发 campaign

```powershell
& $PY $RUNNER create `
  --campaign-root "outputs/research/dev_core_v3" `
  --dataset-root "outputs/research_datasets/dev_core_v3" `
  --campaign-id "dev_core_v3" `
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

& $PY $RUNNER create `
  --campaign-root "outputs/research/dev_stress_v3" `
  --dataset-root "outputs/research_datasets/dev_stress_v3" `
  --campaign-id "dev_stress_v3" `
  --phase development `
  --topologies "dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "deadline_pressure,energy_pressure,congestion_pressure" `
  --scales "medium" `
  --seeds "23" `
  --treatments "A0,A2,A3,M0,M2,M4,G0,G2,G4,G5,D1,D2,D4,D5" `
  --run-modes "mock" `
  --repeats 1 `
  --dynamic-event-regime high_disruption `
  --git-commit $HEAD
```

### 8.2 验证 campaign

```powershell
& $PY $RUNNER create `
  --campaign-root "outputs/research/validation_static_v3" `
  --dataset-root "outputs/research_datasets/validation_static_v3" `
  --campaign-id "validation_static_v3" `
  --phase validation `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "medium" `
  --seeds "37" `
  --treatments "A0,A2,A3,M0,M1,M2,M3,M4,G0,G1,G2,G3,G4,G5" `
  --run-modes "mock" `
  --repeats 1 `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/validation_ablation_v3" `
  --dataset-root "outputs/research_datasets/validation_ablation_v3" `
  --campaign-id "validation_ablation_v3" `
  --phase ablation `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "medium" `
  --seeds "37" `
  --treatments "M4,M4@dispatcher,M4@order_priority,M4@robot_resource,M4@traffic_safety,M4@charging_resource,M4@rule_rag,M4@optimization_advisor,M4@parameter_validator" `
  --run-modes "mock" `
  --repeats 1 `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/validation_dynamic_v3" `
  --dataset-root "outputs/research_datasets/validation_dynamic_v3" `
  --campaign-id "validation_dynamic_v3" `
  --phase validation `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "medium" `
  --seeds "37" `
  --treatments "D0,D1,D2,D4,D5" `
  --run-modes "mock" `
  --repeats 1 `
  --dynamic-event-regime standard_dynamic `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/validation_high_disruption_v3" `
  --dataset-root "outputs/research_datasets/validation_high_disruption_v3" `
  --campaign-id "validation_high_disruption_v3" `
  --phase validation `
  --topologies "dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "medium" `
  --seeds "37" `
  --treatments "D0,D1,D2,D4,D5" `
  --run-modes "mock" `
  --repeats 1 `
  --dynamic-event-regime high_disruption `
  --git-commit $HEAD
```

### 8.3 最终测试 campaign

```powershell
& $PY $RUNNER create `
  --campaign-root "outputs/research/final_static_primary_v3" `
  --dataset-root "outputs/research_datasets/final_static_primary_v3" `
  --campaign-id "final_static_primary_v3" `
  --phase final_test `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "small,medium,large" `
  --seeds "41" `
  --treatments "M0,M1,M2,M4,G0,G1,G2,G5" `
  --run-modes "mock" `
  --repeats 1 `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/final_algorithm_v3" `
  --dataset-root "outputs/research_datasets/final_algorithm_v3" `
  --campaign-id "final_algorithm_v3" `
  --phase final_test `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "medium" `
  --seeds "41" `
  --treatments "A0,A1,A2,A3,M0,M4" `
  --run-modes "mock" `
  --repeats 1 `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/final_dynamic_high_v3" `
  --dataset-root "outputs/research_datasets/final_dynamic_high_v3" `
  --campaign-id "final_dynamic_high_v3" `
  --phase final_test `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "small,medium,large" `
  --seeds "41" `
  --treatments "D1,D2,D4,D5" `
  --run-modes "mock" `
  --repeats 1 `
  --dynamic-event-regime high_disruption `
  --git-commit $HEAD
```

### 8.4 真实 LLM campaign

```powershell
& $PY $RUNNER create `
  --campaign-root "outputs/research/llm_pilot_v3" `
  --dataset-root "outputs/research_datasets/llm_pilot_v3" `
  --campaign-id "llm_pilot_v3" `
  --phase llm_pilot `
  --topologies "parallel_standard,asymmetric_bottleneck" `
  --profiles "balanced,mixed_risk" `
  --scales "medium" `
  --seeds "23" `
  --treatments "M4" `
  --run-modes "fast_real" `
  --repeats 1 `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/llm_fast_matrix_v3" `
  --dataset-root "outputs/research_datasets/llm_fast_matrix_v3" `
  --campaign-id "llm_fast_matrix_v3" `
  --phase llm_matrix `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,deadline_pressure,energy_pressure,congestion_pressure,mixed_risk" `
  --scales "medium" `
  --seeds "41" `
  --treatments "M4" `
  --run-modes "mock,fast_real" `
  --repeats 3 `
  --git-commit $HEAD

& $PY $RUNNER create `
  --campaign-root "outputs/research/llm_full_subset_v3" `
  --dataset-root "outputs/research_datasets/llm_full_subset_v3" `
  --campaign-id "llm_full_subset_v3" `
  --phase llm_matrix `
  --topologies "sparse_wide,parallel_standard,dense_narrow,multi_resource,asymmetric_bottleneck" `
  --profiles "balanced,mixed_risk" `
  --scales "medium" `
  --seeds "41" `
  --treatments "M4" `
  --run-modes "fast_real,full_real" `
  --repeats 3 `
  --git-commit $HEAD
```

### 8.5 执行、验证与冻结模板

对每个已经创建的 campaign，依次人工执行：

```powershell
& $PY $RUNNER resume --campaign-root "<campaign-root>"
& $PY $ADMIN verify --campaign-root "<campaign-root>"
& $PY $ADMIN freeze --campaign-root "<campaign-root>"
& $PY $ADMIN verify --campaign-root "<campaign-root>"
```

不得为正式实验使用 `--skip-environment-verification`，不得使用 `--allow-unsupported` 注册伪处理。只有在状态、ledger、failure manifest、CAS 和 snapshot 全部验证通过后，才可将该 campaign 纳入论文证据。

## 9. 总计复核

| 阶段 | 实际执行数 | 只读 alias | 分析记录数 | 预注册场景块口径 |
|---|---:|---:|---:|---|
| dev_core | 26 | 2 | 28 | 2 |
| dev_stress | 117 | 9 | 126 | 9 |
| validation_static | 325 | 25 | 350 | 25 |
| validation_ablation | 225 | 0 | 225 | 25 |
| validation_dynamic | 125 | 0 | 125 | 25 |
| validation_high_disruption | 60 | 0 | 60 | 12 |
| final_static_primary | 525 | 75 | 600 | 75 |
| final_algorithm | 150 | 0 | 150 | 25 |
| final_dynamic_high | 300 | 0 | 300 | 75 |
| llm_pilot | 4 | 0 | 4 | 4 |
| llm_fast_matrix | 150 | 0 | 150 | 25 |
| llm_full_subset | 60 | 0 | 60 | 10 |

阶段小计：

- 开发：143 次执行，11 条 alias；
- 验证：735 次执行，25 条 alias；
- 最终测试：975 次执行，75 条 alias，即 1050 条分析记录；
- LLM：214 次 workflow/case 执行，其中 139 次包含真实 API 调用、75 次为 mock 对照。

全部阶段合计 2067 次实际执行、111 条只读 alias 和 2178 条分析记录。该合计只描述预注册工作量，不把不同阶段、相同场景或 alias 合并为统计独立样本。

上述 alias、repeat 和 attempt 均不得被重新解释为额外独立样本。
