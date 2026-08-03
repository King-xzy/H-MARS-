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

## 13. 正式研究实验账本（禁止覆盖）

论文实验不得直接把临时结果写入旧的 `outputs`。每一批正式实验应创建一个新的 campaign 目录，例如：

```text
output/thesis/experiment_evidence/<campaign_id>/
├── campaign_manifest.json
├── matrix.json
├── ledger.jsonl
├── cases/
├── attempts/
├── checkpoints/
├── checksums/
├── summary.json
└── evidence_snapshot.json
```

其中：

- `campaign_manifest.json` 固定本批实验的 Git commit、配置哈希、数据集哈希和矩阵哈希；
- `matrix.json` 固定全部案例，案例不得在看到测试结果后增删；
- `ledger.jsonl` 是带前向哈希链的事件账本；
- `attempts/<case_id>/attempt_XXXX/` 保留每次执行，失败重试必须新建 attempt；
- `checkpoints/` 记录每个阶段的输入哈希、输出哈希、Git commit、配置/数据哈希和耗时；
- `checksums/` 保存检查点及产物校验和；
- `evidence_snapshot.json` 只能冻结一次，是论文图、表和数值的唯一数据入口。

任何 API Key、认证头、密码、访问令牌或私钥都不得进入 manifest、账本、错误信息及结果文件。账本模块会对常见敏感字段和 Bearer/Key 字符串做持久化前脱敏，但实验脚本仍不得主动把 `.env` 或请求头作为 metadata 传入。

## 14. 创建 campaign

实验脚本应在首次运行时调用统一基础设施：

```python
from hmars.monitoring.research_campaign import ResearchCampaign

campaign = ResearchCampaign.create(
    "output/thesis/experiment_evidence/ch3_collaboration_v1",
    campaign_id="ch3_collaboration_v1",
    cases=[
        {
            "case_id": "map01_load20_seed001_m0",
            "parameters": {
                "map_id": "map01",
                "task_count": 20,
                "seed": 1,
                "treatment": "M0",
            },
        },
    ],
    config=experiment_config,
    data_paths=["data/research/map01"],
    repo_root=".",
)
```

如果目标目录非空，创建操作会直接拒绝，防止覆盖既有实验。

## 15. `--resume` 的强制语义

每个正式实验入口都应提供 `--resume`，并把它原样传给 `claim_case`：

```python
claim = campaign.claim_case(case_id, resume=args.resume)
if claim.should_skip:
    continue

try:
    stage = campaign.begin_stage(
        case_id,
        claim.attempt_id,
        "workflow",
        input_payload=case_parameters,
    )
    # 真实运行；所有产物写入 claim.attempt_dir / "outputs"
    stage.complete(output_paths=[raw_result_path])
    campaign.complete_attempt(
        case_id,
        claim.attempt_id,
        result_summary=metric_summary,
        output_paths=[raw_result_path],
    )
except Exception as exc:
    campaign.fail_attempt(case_id, claim.attempt_id, exc)
    raise
```

恢复规则如下：

1. 未带 `--resume` 时，只允许从未执行过的 case；已有 attempt 会报错；
2. 带 `--resume` 时，只有状态为 completed 且案例输入、完成检查点、产物大小与 SHA-256 全部通过的 case 才跳过；
3. 产物缺失或被修改时，不得沿用 completed 状态，必须创建新的 attempt；
4. failed 或断电遗留的 running attempt 永久保留，恢复执行创建 `attempt_XXXX+1`；
5. campaign 开始/恢复前必须调用 `verify_environment`，确认当前 Git commit、配置和数据与 manifest 一致；不一致时应创建新 campaign，而不是在旧账本继续运行。

## 16. 汇总、完整性检查与冻结

管理命令不会运行算法，只读取和校验 campaign：

```powershell
$env:PYTHONPATH = "src"
python scripts/research/campaign_admin.py status `
  --campaign-root output/thesis/experiment_evidence/ch3_collaboration_v1

python scripts/research/campaign_admin.py verify `
  --campaign-root output/thesis/experiment_evidence/ch3_collaboration_v1

python scripts/research/campaign_admin.py rebuild-summary `
  --campaign-root output/thesis/experiment_evidence/ch3_collaboration_v1

python scripts/research/campaign_admin.py freeze `
  --campaign-root output/thesis/experiment_evidence/ch3_collaboration_v1
```

`rebuild-summary` 只纳入哈希有效的 completed cases；失败样本和无效 completed 样本不会被静默删除。只有全部注册案例均有效完成、账本哈希链通过时才允许 `freeze`。冻结后再次执行 `freeze` 会拒绝覆盖。论文生成脚本只能读取冻结后的 `evidence_snapshot.json`，不得从散落的 CSV、最新运行目录或人工复制数值生成结论。

## 17. 多拓扑合成研究数据集工厂

正式论文实验使用 `scripts/research/dataset_factory.py` 生成受控输入。该工厂生成的是**合成实验数据**，不是从真实仓库采集的测量数据；论文、图表和报告必须保留 `controlled_synthetic_experiment_input` 数据来源声明，不能将其表述为企业实测。

内置五种相互独立的仓库拓扑：

- `sparse_wide`：稀疏宽通道布局；
- `parallel_standard`：平行货架标准布局；
- `dense_narrow`：高密度窄通道布局；
- `multi_resource`：多工作站、多交付点和多充电资源布局；
- `asymmetric_bottleneck`：非对称双入口瓶颈布局。

每个拓扑具有独立的障碍、通道、工作站、交付点和充电区，并写入稳定的 `layout_id` 与 `layout_hash`。内置负载剖面为 `balanced`、`deadline_pressure`、`energy_pressure`、`congestion_pressure` 和 `mixed_risk`；标准规模为 8 台机器人/40 个订单、12 台机器人/60 个订单和 16 台机器人/80 个订单，也可通过命令行显式设置自定义规模。

生成单个数据集：

```powershell
$env:PYTHONPATH = "src"
python scripts/research/dataset_factory.py `
  --output-dir data/research/pilot_sparse_seed001 `
  --topology sparse_wide `
  --profile balanced `
  --scale small `
  --seed 1 `
  --event-regime none
```

如需自定义规模，必须同时给出 `--robots` 和 `--orders`。输出目录必须为空，工厂不会覆盖既有数据。每个目录完整包含：

```text
map.json
warehouse.json
orders.csv
robots.csv
robots.json
shelves.csv
chargers.csv
items.csv
events.json
rules.md
scenario_definition.json
```

`scenario_definition.json` 固定随机种子、拓扑、负载剖面、规模、事件制度、全部产物 SHA-256、布局哈希和数据集哈希。生成后会自动验证：

1. 全部可通行栅格的连通性；
2. 障碍、窄通道和设施坐标合法性；
3. 工作站、交付点、充电位容量为正且互不重叠；
4. 机器人出生点唯一、分散并位于可通行区域；
5. 订单取货点与货架/库存一致；
6. 机器人至取货点以及取货点至工作站路径可达；
7. 订单载荷至少可由一台机器人承担；
8. 布局哈希、产物哈希和整套数据集哈希未被篡改。

程序化构建实验矩阵时使用 `build_scenario_requests`，生成后调用每个 `GeneratedScenario.campaign_case()` 即可得到可直接注册到 `ResearchCampaign.create(cases=...)` 的案例记录。`campaign_case()` 同时携带 `layout_hash` 和 `dataset_hash`，因此 campaign 的 `data_paths` 应传入这些场景目录；注册矩阵仅定义实验输入，不会自行运行调度算法或大规模实验。

## 18. 正式 Campaign 执行器与统计分析

`scripts/research/run_campaign.py` 是正式实验的唯一批量执行入口。`create` 先生成并校验数据集，再一次性冻结布局、负载、规模、随机种子、处理组、运行模式和重复次数；`resume` 只能执行已经注册的 case，不能在看到结果后增加样本。冻结协议中的数据划分为：

- `development`：中等规模，随机种子 11、23；
- `validation`：全部三种规模，随机种子 37；
- `final_test`：全部三种规模，随机种子 41、53、67；
- `llm_pilot`：中等规模、小范围真实 API 预实验；
- `llm_matrix`：预注册 25 个中等规模场景，对 `mock`、`fast_real`、`full_real` 分别重复 3 次。

命令行允许显式给出 `--topologies`、`--profiles`、`--scales`、`--seeds` 和 `--treatments` 来创建开发期 smoke 子集，但不会修改上述正式 preset。示例：

```powershell
$env:PYTHONPATH = "src"

python scripts/research/run_campaign.py create `
  --campaign-root output/thesis/experiment_evidence/ch3_validation_v1 `
  --phase validation

python scripts/research/run_campaign.py resume `
  --campaign-root output/thesis/experiment_evidence/ch3_validation_v1
```

每个 attempt 使用独立的 `HMARS_OUTPUT_ROOT`，保存算法产物、Agent 输出、A2A 消息、Optimization trace、仿真结果和 LLM trace。执行摘要同时记录 requested/actual strategy、fallback、计划结构指纹、固定评价权重哈希、运行模式、token 和分阶段耗时。CP-SAT 回退到拍卖时，该 case 不进入 CP-SAT 统计；`fast_real`/`full_real` 出现 mock 或 fallback 时，该 case 不进入真实 LLM 统计。

当前生产接口尚不能严格执行的处理组会明确标记为 `unsupported`，不得通过离线改名或结果后处理补齐。其中 D3 是 `historical_legacy` 故障基线，新代码禁止重建；只有旧版本、旧 commit 的独立 campaign 可以作为历史证据引用。

统计入口如下：

```powershell
python scripts/research/analyze_campaign.py `
  --campaign-root output/thesis/experiment_evidence/ch3_validation_v1
```

分析器只读取哈希有效且 `treatment_integrity_valid=true` 的 completed cases，输出 `valid_cases.csv`、`excluded_cases.csv`、`descriptive_statistics.csv`、`paired_tests.csv` 和 `analysis_report.json`。同场景处理组采用配对 Wilcoxon、配对置换检验和 Bootstrap 置信区间；多组完整区块采用 Friedman 检验；二元成功指标采用精确 McNemar 检验；多重比较采用 Holm 校正，并报告配对效应量。缺失组保持缺失，不做插补。
