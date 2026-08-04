# H-MARS `dev_core_v4` 开发实验诊断

> 状态：开发诊断，未冻结，不得作为论文最终结果。
> 代码提交：`8a772f4cf75080b31ee068a8d6d800d1079ce07d`
> 实验根目录：`outputs/research/dev_core_v4`
> 数据目录：`outputs/research_datasets/dev_core_v4`

## 1. 执行环境与审计边界

正式尝试必须使用项目虚拟环境：

```powershell
& ".\.venv\Scripts\python.exe" -c "import sys, ortools; print(sys.executable); print(ortools.__version__)"
```

本机全局 `E:\Anaconda\python.exe` 不包含 OR-Tools，曾导致
`case_000006_M4_r01/attempt_0001` 在 CP-SAT 严格模式失败。失败尝试已保留；
同一 case 的 `attempt_0002` 使用项目虚拟环境完成。不得删除、覆盖或将首次
失败混入正式结果。

本轮已经执行并完成：

- `case_000006_M4_r01`：完整协作，seed 11；
- `case_000009_G4_r01`：Round0--Round2 折中执行，seed 11；
- `case_000010_D1_r01`：注入事件、禁用重规划；
- `case_000011_D2_r01`：全局重规划；
- `case_000012_D4_r01`：局部安全重规划；
- `case_000013_D5_r01`：自适应局部扩展与全局回退。

上述 6 个有效完成 case 均通过 treatment integrity 检查；campaign 其余 case
仍为 pending。

## 2. 第三章协作机制诊断

### 2.1 M4：执行链已接通，但没有最终增益

M4 真实执行 1 个 optimization round，7 个候选均重新生成和评分。10 条参数
指令中 5 条通过验证并进入算法：

- `mapf.max_time`: 200 -> 300；
- `traffic.critical_conflict_threshold`: 3 -> 2；
- `mrta.low_battery_threshold`: 30 -> 45；
- `charging.reserve_battery`: 10 -> 15；
- `mrta.global_load_penalty`: 0.015 -> 0.035。

其余 4 条因 `no_effect`、1 条因 `evaluation_weight_frozen` 被拒绝。不存在
regeneration context integrity failure，最终方案硬约束可行、硬违规为 0。

但是：

- 初始方案与最终方案均为 `global_ortools_cp_sat`；
- canonical score 为 `0.8324 -> 0.8324`；
- assignment fingerprint 不变；
- 提议方案未通过最小质量改进门控，`adopted=false`；
- 仿真完成 60/60、失败 0、真实碰撞 0，但准时率仅 0.4333。

候选内部并非完全不变。`game_balanced` 有 26/60 个任务改派，负载均衡从
0.8821 提升至 1.0000，分数从 0.8077 升至 0.8157；但期限、路径和能源指标
显著恶化，仍低于 OR-Tools。因此安全门控拒绝该候选是正确行为，不能为制造
提升而强制采纳。

### 2.2 G4：三轮折中进入优化，但动作能力不足

G4 真实执行 Round0 独立评价、Round1 质疑/回应和 Round2 折中：

- Debate 内部消息 13 条；
- 冲突 3 组；
- 候选票数：ORTools 4、auction 1、game-balanced 1；
- 形成 8 条带 `debate_provenance` 的参数指令；
- 4 条有效指令进入一轮算法重生成；
- 结构动作请求数为 0。

相较 v3，旧版“折中建议被角色过滤、optimization round=0”已经修复。但 G4
最终仍是同一 OR-Tools 方案和 `0.8324`，没有 outcome advantage。

G4 是不含独立 Judge 消费的折中执行处理；完整 G5 由同场景 M4 证据别名表示。
当前 `compromise_status=proposed_not_executed` 与实际“已执行、未采纳”不一致，
后续应改成 `executed_not_adopted`，但不得改写已有 v4 产物。

### 2.3 当前协作瓶颈

当前主要问题不是评分权重，而是指令与算法能力不匹配：

- 交通冲突为 0 时仍生成交通阈值和 MAPF 时域指令；
- `traffic.critical_conflict_threshold` 只改变分类，不会修改路径；
- `mapf.max_time` 只扩展可行搜索时域，原路径全可行时不会改变结果；
- `global_load_penalty` 主要被 `game_balanced` 消费，对 OR-Tools incumbent 无效；
- `charging.reserve_battery` 提高验证阈值，却不会插入可执行充电动作；
- Agent 默认建议仍偏静态模板，缺少上下文适用性和反事实验证。

下一版必须在不改 GameScoring 权重的前提下增加：指令适用性验证、证据条件
建议、可执行结构动作和逐指令反事实记录。

## 3. 第四章动态重规划诊断

四个 D 处理共享同一个 hash-bound M4 初始方案，其 assignment fingerprint 均为：

`2ff05715a8e97da5e992273f51805e73c6b46995a25015ecf86cda99c226ea26`

两个真实注入事件一致：

- `t=34`: `aisle_blocked`，位置 `(16,22)`，影响 `robot_006/task_order_0048`；
- `t=62`: `battery_drop`，`robot_006` 电量下降 12。

v4 中阻塞格被持久写入 RuntimeState，事件后无人穿越 `(16,22)`；v3 中
`robot_006` 曾在 `t=120` 穿过该格。该差分证明事件已真实进入执行语义。

### 3.1 同种子结果

| 处理 | 完成率 | 完成任务 | 应用重规划 | 总延迟 | 重规划耗时/s | 最低电量 | 真实碰撞 | 拥堵暴露样本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 事件、无重规划 | 0.9667 | 58/60 | 0 | 6936 | 0.0000 | 44.6 | 0 | 281 |
| D2 全局重规划 | 0.9167 | 55/60 | 2/2 | 8419 | 261.7337 | 33.4 | 1 | 911 |
| D4 局部安全 | 1.0000 | 60/60 | 1/2 | 6628 | 1.7828 | 44.6 | 0 | 63 |
| D5 自适应安全 | 1.0000 | 60/60 | 1/2 | 8025 | 139.4841 | 44.6 | 0 | 77 |

D4 相对 D1：完成率提高 3.33 个百分点，未完成任务从 2 降至 0，总延迟减少
308，拥堵暴露样本从 281 降至 63；代价是 1.7828 秒重规划时间。该结果是当前
最可信的正向信号，但只有一个种子，不能进行论文总体结论。

D2 两个全局方案均通过规划验证并应用，但执行层出现 1 次真实碰撞、5 个任务
未完成且达到仿真时域上限，说明规划验证与运行时语义仍不一致。D2 不得作为
“全局重规划更优”的证据。

D5 在阻塞事件上采用 `expanded_local`，在电量事件上所有范围均 fail-closed；
最终完成 60/60，但延迟和重规划耗时均高于 D4，当前不能证明自适应策略全面
优于局部策略。

### 3.2 剩余动态缺陷

- D4 阻塞事件的 local merge 仍有 1 个任务位置连续性错误和 1 个
  `charging battery_before` 不匹配；
- D5 第二事件仍有 `missing_future_path` 和顶点冲突；
- D2 hard validator 未覆盖执行层同口径碰撞和完成时域；
- global scope 的计划 ID 仍错误包含 `local_replan`；
- assignment fingerprint 无法证明路径/时序变化，需要独立 schedule/path fingerprint。

## 4. 本轮可用结论与禁止事项

可以陈述：

- v4 已修复多个执行完整性缺陷；
- Debate 建议已经进入算法重生成；
- 动态事件已经影响 RuntimeState 和机器人执行；
- D4 在该开发种子中优于 D1/D2/D5。

不得陈述：

- M4/G4 已显著提高全局得分；
- 8 Agent 在所有场景都改变最终方案；
- D5 已全面优于局部或全局重规划；
- 单个开发种子足以支持硕士论文统计结论；
- `success=true` 的重规划一定改善执行质量。

下一步应修复协作指令适用性与动态验证差异，建立新提交和 `dev_core_v5`，只先
重跑 M4/G5/D1/D2/D4/D5 的受影响机制。通过后再扩展多场景、多种子验证。
