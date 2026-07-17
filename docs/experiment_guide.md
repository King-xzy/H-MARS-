# H-MARS Experiment Guide

## 1. 为什么需要实验对比

实验对比用于量化不同策略在效率、安全、规则合规、能源和重规划方面的表现。

## 2. 可比较的策略

当前轻量实验支持记录 nearest_greedy、auction_based、game_balanced、prioritized_mapf、cbs、rhcr 等策略名。当前版本仍复用默认 LangGraph 流程，策略深度注入可作为后续扩展。

## 3. 指标说明

核心指标包括 completion_rate、best_score、rule_compliance_score、traffic_safety_score、energy_safety_score 和 replan_count。

## 4. completion_rate

完成任务数占任务总数的比例。

## 5. best_score

GameScoring 对候选计划的综合评分。

## 6. rule_compliance_score

RuleRAG 检测后的规则合规分数。

## 7. traffic_safety_score

交通安全相关评分。

## 8. energy_safety_score

电量安全与充电资源相关评分。

## 9. replan_count

仿真执行中触发动态重规划的次数。

## 10. 如何运行 experiment script

```powershell
$env:PYTHONPATH="src"
python scripts/run_experiment_comparison.py
```

## 11. 如何解读结果

查看 `outputs/metrics/experiment_*.json` 和 `outputs/reports/experiment_comparison_*.md`。

## 12. 后续论文可扩展实验方向

可扩展多仓库地图、多订单规模、不同异常频率、不同机器人数量和真实 LLM/MockLLM 对比实验。
