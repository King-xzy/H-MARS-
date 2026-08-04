# H-MARS 研究任务恢复提示词（v4 诊断后）

请从分支 `codex/research-experiment-completion` 继续 H-MARS 研究实验。不要移动
稳定标签，不要覆盖或删除 `outputs/research/dev_core_v3`、`dev_core_v4` 及其
attempt 记录。

## 当前确定状态

- 当前诊断提交：`8a772f4cf75080b31ee068a8d6d800d1079ce07d`；
- 全量测试：609 passed；
- v4 诊断：见 `docs/research_dev_core_v4_diagnosis.md`；
- v4 已完成 M4/G4/D1/D2/D4/D5 的 seed11 机制验证；
- M4/G4 执行链接通但最终 score/plan 无增益；
- D4 完成 60/60、重规划 1.7828 秒，是当前最可信开发信号；
- D2 验证通过但运行时碰撞 1、只完成 55/60；
- D5 完成 60/60，但耗时与延迟高于 D4。

## 必须使用的 Python

```powershell
$PY = ".\.venv\Scripts\python.exe"
& $PY -c "import sys, ortools; print(sys.executable); print(ortools.__version__)"
```

禁止用裸 `python` 执行正式实验；本机裸 `python` 指向缺少 OR-Tools 的
`E:\Anaconda\python.exe`。

## 正在实施的下一版修复

1. 协作/博弈：
   - 指令情境适用性验证；
   - 证据条件默认建议；
   - 可验证的 INSERT_CHARGE/换序/改派等结构动作；
   - 指令消费算法和反事实效果追踪；
   - 不改 GameScoring 权重。
2. 动态重规划：
   - 修 D4 continuity/battery mismatch；
   - 修 D5 missing_future_path/vertex conflict；
   - 修 D2 validator 与 runtime 的碰撞/时域语义差异；
   - 增加 schedule/path fingerprint；
   - 修 global replan 的计划版本命名。
3. 实验基础设施：
   - 正式 case claim 前验证 OR-Tools 和解释器环境；
   - Dispatcher 失败立即进入 error_handler，保留首个工具错误；
   - G4 compromise 状态改为 executed/not-adopted 的真实语义。

## 恢复后执行顺序

1. `git status --short`，审查未提交修改，不要丢弃；
2. 运行受影响定向测试；
3. 使用临时 basetemp 跑全量测试；
4. 提交新代码，记录完整 commit hash；
5. 新建 `dev_core_v5`，绑定新 commit，不能续写 v4；
6. 先跑 seed11 的 M4/G5 和 D1/D2/D4/D5；
7. 若 outcome 仍不足，依据真实 trace 继续修复，不改权重制造提升；
8. 机制通过后再运行多 topology/profile/scale/seed 的 validation/final；
9. 最后运行真实 DeepSeek LLM 子集；
10. 仅使用冻结、hash-valid 的真实数据重写论文。

## 真实性红线

- 不补写、手改、复制或推测实验数值；
- 不把 failed/invalid case 当成功；
- 不删除负结果；
- 不把 Mock 结果标为真实 LLM；
- 不把开发集调参结果当最终测试；
- 不为取得高分修改冻结评价权重；
- 不在代码提交变化后继续使用旧 campaign 作为同一版本证据。
