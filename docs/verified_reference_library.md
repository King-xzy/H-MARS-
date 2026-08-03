# H-MARS 已核验参考文献候选库

## 1. 使用范围与核验原则

本文件是 H-MARS 硕士论文的参考文献证据库，不是最终参考文献排序表。候选范围限定为 2016—2026 年，优先保留 2021—2026 年研究。每条记录至少通过以下一种原始或权威来源核验：出版社论文页、DOI/Crossref 元数据、正式会议论文集、ACL Anthology、PMLR、OpenReview/ICLR、NeurIPS 官方论文集或 arXiv 原始记录。

核验状态说明：

- `已核验-正式论文`：已在出版社、DOI/Crossref 或正式会议论文集中核对。
- `已核验-预印本`：只确认到 arXiv 原始记录，正文引用时必须标注为预印本。
- `已核验-官方规范`：工程标准或官方文档，不得冒充同行评审论文。
- 本库不凭空补作者、卷期或页码；未在当前核验记录中确认的字段在 BibTeX 中省略。
- 已排除 2016 年以前文献、无法定位原始页的条目、同一成果的 SSRN 重复版本和明显低质量来源。

## 2. 年代统计

| 年份 | 数量 |
|---|---:|
| 2016 | 1 |
| 2017 | 2 |
| 2018 | 5 |
| 2019 | 9 |
| 2020 | 6 |
| 2021 | 20 |
| 2022 | 19 |
| 2023 | 25 |
| 2024 | 26 |
| 2025 | 3 |
| 2026 | 2 |
| **论文合计** | **118** |
| **2021—2026** | **95（80.5%）** |
| **官方规范/文档** | **5（不计入论文合计）** |

## 3. 智能体概念边界

论文不得写“智能体是近几年才提出的”。传统自主智能体、多智能体协作、任务分配、博弈和多智能体强化学习已有长期研究积累。近年快速兴起的是“以大语言模型为认知核心，并融合角色、记忆、规划、反思、工具调用和自然语言通信的 LLM Agent 与 LLM 多智能体系统”。

该边界由 Wang 等 2024 年综述直接支持：该文明确指出 autonomous agents 长期以来一直是研究重点，同时指出 LLM 的发展引发了 LLM-based autonomous agents 的新一轮研究热潮。论文正文应据此区分“传统智能体研究历史”和“LLM Agent 的近期兴起”，避免把两者混为一谈。

## 4. MRTA、任务分配与协作调度

1. **Aziz et al., Task Allocation Using a Team of Robots** — 2022, *Current Robotics Reports*. [DOI](https://doi.org/10.1007/s43154-022-00087-4)。核验：已核验-正式论文（Springer/Crossref）；用途：第2章MRTA分类、第3章问题定义。
2. **Athira et al., A Systematic Literature Review on Multi-Robot Task Allocation** — 2024, *ACM Computing Surveys*. [DOI](https://doi.org/10.1145/3700591)。核验：已核验-正式论文（ACM/Crossref）；用途：第2章近期综述与研究空白。
3. **Martin et al., Multi-robot task allocation problem with multiple nonlinear criteria using branch and bound and genetic algorithms** — 2021, *Intelligent Service Robotics*. [DOI](https://doi.org/10.1007/s11370-021-00393-4)。核验：已核验-正式论文（Springer）；用途：第3章多目标建模、精确算法和启发式比较。
4. **Mahato et al., Consensus-based fast and energy-efficient multi-robot task allocation** — 2023, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2022.104270)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章通信约束、分布式共识和能源目标。
5. **Shin et al., Sample greedy based task allocation for multiple robot systems** — 2022, *Swarm Intelligence*. [DOI](https://doi.org/10.1007/s11721-022-00213-0)。核验：已核验-正式论文（Springer）；用途：第3章贪心基线和近似保证。
6. **Ghassemi and Chowdhury, Multi-robot task allocation in disaster response: Addressing dynamic tasks with deadlines and robots with range and payload constraints** — 2022, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2021.103905)。核验：已核验-正式论文（Elsevier）；用途：第3章截止期、载荷和航程约束，第4章动态任务。
7. **Valero et al., Multi-robot task allocation methods: A fuzzy optimization approach** — 2023, *Information Sciences*. [DOI](https://doi.org/10.1016/j.ins.2023.119508)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章多准则评价和不确定性处理。
8. **Martin et al., Multi-robot task allocation clustering based on game theory** — 2023, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2022.104314)。核验：已核验-正式论文（Elsevier）；用途：第4章合作博弈、Shapley值和联盟形成。
9. **Clinch et al., Auction algorithm sensitivity for multi-robot task allocation** — 2023, *Automatica*. [DOI](https://doi.org/10.1016/j.automatica.2023.111239)。核验：已核验-正式论文（Elsevier）；用途：第3章拍卖基线和参数敏感性。
10. **Galati et al., Auction-Based Task Allocation and Motion Planning for Multi-Robot Systems with Human Supervision** — 2023, *Journal of Intelligent & Robotic Systems*. [DOI](https://doi.org/10.1007/s10846-023-01935-x)。核验：已核验-正式论文（Springer）；用途：第3章任务—路径联合规划，第4章人工复核。
11. **Mayya et al., Resilient Task Allocation in Heterogeneous Multi-Robot Systems** — 2021, *IEEE Robotics and Automation Letters*. [DOI](https://doi.org/10.1109/LRA.2021.3057559)。核验：已核验-正式论文（IEEE/Crossref）；用途：第3章异构机器人和第4章故障韧性。
12. **Park et al., Cooperative Multi-Robot Task Allocation with Reinforcement Learning** — 2022, *Applied Sciences*. [DOI](https://doi.org/10.3390/app12010272)。核验：已核验-正式论文（MDPI/Crossref）；用途：第3章学习型任务分配比较。
13. **Cechinel et al., Multi-robot Task Allocation Using Island Model Genetic Algorithm** — 2021, *IFAC-PapersOnLine*. [DOI](https://doi.org/10.1016/j.ifacol.2021.08.063)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章群体优化基线。
14. **Dai et al., Multi-Robot Dynamic Task Allocation for Exploration and Destruction** — 2019, *Journal of Intelligent & Robotic Systems*. [DOI](https://doi.org/10.1007/s10846-019-01081-3)。核验：已核验-正式论文（Springer/Crossref）；用途：第4章动态任务分配。
15. **Djenadi and Mendil, Energy-aware task allocation strategy for multi robot system** — 2021, *International Journal of Modelling and Simulation*. [DOI](https://doi.org/10.1080/02286203.2020.1855405)。核验：已核验-正式论文（Taylor & Francis/Crossref）；用途：第3章能源约束和第4章能源效用。
16. **Otte et al., Auctions for multi-robot task allocation in communication limited environments** — 2019, *Autonomous Robots*. [DOI](https://doi.org/10.1007/s10514-019-09828-5)。核验：已核验-正式论文（Springer/Crossref）；用途：第3章通信受限拍卖。
17. **Dutta et al., Coalition Formation for Multi-Robot Task Allocation via Correlation Clustering** — 2019, *Cybernetics and Systems*. [DOI](https://doi.org/10.1080/01969722.2019.1677334)。核验：已核验-正式论文（Taylor & Francis/Crossref）；用途：第4章联盟博弈和角色聚类。
18. **Lee, Resource-based task allocation for multi-robot systems** — 2018, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2018.02.016)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章资源约束分配。
19. **Panchu et al., Multi-objective Optimisation of Multi-robot Task Allocation with Precedence Constraints** — 2018, *Defence Science Journal*. [DOI](https://doi.org/10.14429/dsj.68.11187)。核验：已核验-正式论文（Crossref/期刊官网）；用途：第3章多目标和任务先后约束。
20. **Kartal et al., Monte Carlo Tree Search for Multi-Robot Task Allocation** — 2016, *AAAI Conference on Artificial Intelligence*. [DOI](https://doi.org/10.1609/aaai.v30i1.9945)。核验：已核验-正式论文（AAAI）；用途：第3章搜索型分配基线。
21. **Wang and Chen, Task scheduling for transport and pick robots in logistics: a comparative study on constructive heuristics** — 2021, *Autonomous Intelligent Systems*. [DOI](https://doi.org/10.1007/s43684-021-00017-9)。核验：已核验-正式论文（Springer）；用途：第3章仓储异构机器人协作调度。
22. **Liu et al., Balanced task allocation and collision-free scheduling of multi-robot systems in large spacecraft structure manufacturing** — 2023, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2022.104289)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章负载均衡和第4章安全冲突权衡。

## 5. MAPF、MAPD与任务—路径联合规划

23. **Wu et al., Multi-Agent Pickup and Delivery with Task Deadlines** — 2021, *International Symposium on Combinatorial Search*. [DOI](https://doi.org/10.1609/socs.v12i1.18585)。核验：已核验-正式论文（AAAI）；用途：第3章deadline模型和第4章动态订单。
24. **Kudo and Cai, Anytime Multi-Task Multi-Agent Pickup and Delivery Under Energy Constraint** — 2024, *IEEE Robotics and Automation Letters*. [DOI](https://doi.org/10.1109/LRA.2024.3471389)。核验：已核验-正式论文（IEEE/Crossref）；用途：第3章能源约束MAPD和第4章任意时优化。
25. **Queiroz et al., Solving Multi-Agent Pickup and Delivery Problems using Multiobjective Optimization** — 2023, *Journal of Intelligent & Robotic Systems*. [DOI](https://doi.org/10.1007/s10846-023-01951-x)。核验：已核验-正式论文（Springer）；用途：第3章多目标候选生成。
26. **Kudo and Cai, A TSP-Based Online Algorithm for Multi-Task Multi-Agent Pickup and Delivery** — 2023, *IEEE Robotics and Automation Letters*. [DOI](https://doi.org/10.1109/LRA.2023.3301300)。核验：已核验-正式论文（IEEE）；用途：第3章在线基线和第4章动态插单。
27. **Li and Ma, Double-Deck Multi-Agent Pickup and Delivery: Multi-Robot Rearrangement in Large-Scale Warehouses** — 2023, *IEEE Robotics and Automation Letters*. [DOI](https://doi.org/10.1109/LRA.2023.3272272)。核验：已核验-正式论文（IEEE）；用途：第3章大规模仓储结构。
28. **Chen et al., Integrated Task Assignment and Path Planning for Capacitated Multi-Agent Pickup and Delivery** — 2021, *IEEE Robotics and Automation Letters*. [DOI](https://doi.org/10.1109/LRA.2021.3074883)。核验：已核验-正式论文（IEEE）；用途：第3章任务分配与路径联合优化。
29. **Lam et al., Optimal Multi-Agent Pickup and Delivery Using Branch-and-Cut-and-Price Algorithms** — 2024, *Transportation Science*. [DOI](https://doi.org/10.1287/trsc.2023.0268)。核验：已核验-正式论文（INFORMS/Crossref）；用途：第3章小规模最优解参照。
30. **Ma et al., Lifelong Path Planning with Kinematic Constraints for Multi-Agent Pickup and Delivery** — 2019, *AAAI Conference on Artificial Intelligence*. [DOI](https://doi.org/10.1609/aaai.v33i01.33017651)。核验：已核验-正式论文（AAAI）；用途：第4章终身规划和运动学约束。
31. **Zahradka et al., Quality Analysis of Multi-Agent Multi-Item Pickup and Delivery Solutions Using a Decoupled Approach** — 2022, *IFAC-PapersOnLine*. [DOI](https://doi.org/10.1016/j.ifacol.2023.01.134)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章解耦方案质量比较。
32. **Zong et al., MAPDP: Cooperative Multi-Agent Reinforcement Learning to Solve Pickup and Delivery Problems** — 2022, *AAAI Conference on Artificial Intelligence*. [DOI](https://doi.org/10.1609/aaai.v36i9.21236)。核验：已核验-正式论文（AAAI）；用途：第3章学习型MAPD对照。
33. **Li et al., Dynamic path finding for multi-load agent pickup and delivery problem** — 2025, *Theoretical Computer Science*. [DOI](https://doi.org/10.1016/j.tcs.2024.114897)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章动态路径和多载荷。
34. **Sun and Zhao, Benchmark for multi-agent pickup and delivery problem in a robotic mobile fulfillment system** — 2024, *Flexible Services and Manufacturing Journal*. [DOI](https://doi.org/10.1007/s10696-024-09563-9)。核验：已核验-正式论文（Springer）；用途：实验基准和场景生成。
35. **Li et al., Anytime Multi-Agent Path Finding via Large Neighborhood Search** — 2021, *IJCAI*. [DOI](https://doi.org/10.24963/ijcai.2021/568)。核验：已核验-正式论文（IJCAI）；用途：第3章LNS候选策略和第4章限时重规划。
36. **Li et al., MAPF-LNS2: Fast Repairing for Multi-Agent Path Finding via Large Neighborhood Search** — 2022, *AAAI*. [DOI](https://doi.org/10.1609/aaai.v36i9.21266)。核验：已核验-正式论文（AAAI）；用途：第4章局部修复的重要对照。
37. **Huang et al., Anytime Multi-Agent Path Finding via Machine Learning-Guided Large Neighborhood Search** — 2022, *AAAI*. [DOI](https://doi.org/10.1609/aaai.v36i9.21168)。核验：已核验-正式论文（AAAI）；用途：第4章学习引导重规划。
38. **Phan et al., Adaptive Anytime Multi-Agent Path Finding Using Bandit-Based Large Neighborhood Search** — 2024, *AAAI*. [DOI](https://doi.org/10.1609/aaai.v38i16.29701)。核验：已核验-正式论文（AAAI）；用途：第4章自适应邻域选择。
39. **Lam et al., Exact Anytime Multi-Agent Path Finding Using Branch-and-Cut-and-Price and Large Neighborhood Search** — 2023, *ICAPS*. [DOI](https://doi.org/10.1609/icaps.v33i1.27202)。核验：已核验-正式论文（ICAPS）；用途：第4章精确—启发式混合方法。
40. **Ren et al., Multi-objective Conflict-based Search for Multi-agent Path Finding** — 2021, *ICRA*. [DOI](https://doi.org/10.1109/ICRA48506.2021.9560985)。核验：已核验-正式论文（IEEE）；用途：第3、4章多目标路径冲突权衡。
41. **Huang et al., Learning to Resolve Conflicts for Multi-Agent Path Finding with Conflict-Based Search** — 2021, *AAAI*. [DOI](https://doi.org/10.1609/aaai.v35i13.17341)。核验：已核验-正式论文（AAAI）；用途：第4章冲突解决策略。
42. **Li et al., Improved Heuristics for Multi-Agent Path Finding with Conflict-Based Search** — 2019, *IJCAI*. [DOI](https://doi.org/10.24963/ijcai.2019/63)。核验：已核验-正式论文（IJCAI）；用途：第2章CBS与路径冲突基础。
43. **Kottinger et al., Conflict-Based Search for Explainable Multi-Agent Path Finding** — 2022, *ICAPS*. [DOI](https://doi.org/10.1609/icaps.v32i1.19859)。核验：已核验-正式论文（ICAPS）；用途：第4章可解释裁决和冲突证据。
44. **Ho and Nakadai, Preference-based multi-objective multi-agent path finding** — 2022, *Autonomous Agents and Multi-Agent Systems*. [DOI](https://doi.org/10.1007/s10458-022-09593-3)。核验：已核验-正式论文（Springer）；用途：第4章偏好和效用建模。
45. **Rybář and Surynek, Highways in Warehouse Multi-Agent Path Finding: A Case Study** — 2022, *ICAART*. [DOI](https://doi.org/10.5220/0010845200003116)。核验：已核验-正式论文（SCITEPRESS/Crossref）；用途：第3章仓储通道与路径优先级。
46. **Maoudj and Christensen, Decentralized Multi-Agent Path Finding in Dynamic Warehouse Environments** — 2023, *ICAR*. [DOI](https://doi.org/10.1109/ICAR58858.2023.10406648)。核验：已核验-正式论文（IEEE）；用途：第4章动态仓储分布式路径规划。
47. **Mestek and Barták, Multi-Agent Path Finding: Policies Instead of Plans** — 2024, *ICAART*. [DOI](https://doi.org/10.5220/0012397200003636)。核验：已核验-正式论文（SCITEPRESS/Crossref）；用途：第4章闭环策略与固定路径对比。
48. **Ren et al., Conflict-Based Steiner Search for Multi-Agent Combinatorial Path Finding** — 2022, *Robotics: Science and Systems XVIII*. [DOI](https://doi.org/10.15607/RSS.2022.XVIII.058)。核验：已核验-正式论文（RSS）；用途：第3章组合路径规划。
49. **Surynek, On Satisfiability Modulo Theories in Continuous Multi-Agent Path Finding: Compilation-based and Search-based Approaches Compared** — 2020, *ICAART*. [DOI](https://doi.org/10.5220/0008980101820193)。核验：已核验-正式论文（SCITEPRESS/Crossref）；用途：第2章连续MAPF和形式化方法。
50. **Vainshtein et al., Terraforming—Environment Manipulation during Disruptions for Multi-Agent Pickup and Delivery** — 2023, *SoCS*. [DOI](https://doi.org/10.1609/socs.v16i1.27287)。核验：已核验-正式论文（AAAI）；用途：第4章中断恢复和环境扰动。

## 6. RMFS与智能仓储调度

51. **Benavides-Robles et al., Robotic Mobile Fulfillment System: A Systematic Review** — 2024, *IEEE Access*. [DOI](https://doi.org/10.1109/ACCESS.2024.3359434)。核验：已核验-正式论文（IEEE）；用途：第1、2章RMFS研究现状。
52. **Lamballais et al., Estimating performance in a Robotic Mobile Fulfillment System** — 2017, *European Journal of Operational Research*. [DOI](https://doi.org/10.1016/j.ejor.2016.06.063)。核验：已核验-正式论文（Elsevier）；用途：第2章RMFS性能模型。
53. **Zhang et al., Order picking optimization in a robotic mobile fulfillment system** — 2022, *Expert Systems with Applications*. [DOI](https://doi.org/10.1016/j.eswa.2022.118338)。核验：已核验-正式论文（Elsevier）；用途：第3章订单拣选和任务排序。
54. **Kim et al., Item Assignment Problem in a Robotic Mobile Fulfillment System** — 2020, *IEEE Transactions on Automation Science and Engineering*. [DOI](https://doi.org/10.1109/TASE.2020.2979897)。核验：已核验-正式论文（IEEE）；用途：第2、3章货位分配。
55. **Gharehgozli and Zaerpour, Robot scheduling for pod retrieval in a robotic mobile fulfillment system** — 2020, *Transportation Research Part E*. [DOI](https://doi.org/10.1016/j.tre.2020.102087)。核验：已核验-正式论文（Elsevier）；用途：第3章机器人调度基线。
56. **Zhen et al., How to Deploy Robotic Mobile Fulfillment Systems** — 2023, *Transportation Science*. [DOI](https://doi.org/10.1287/trsc.2022.0265)。核验：已核验-正式论文（INFORMS）；用途：第2章RMFS部署、布局和规模。
57. **Lamballais et al., Inventory allocation in robotic mobile fulfillment systems** — 2019, *IISE Transactions*. [DOI](https://doi.org/10.1080/24725854.2018.1560517)。核验：已核验-正式论文（Taylor & Francis）；用途：第2章库存和货位影响。
58. **Merschformann et al., Decision rules for robotic mobile fulfillment systems** — 2019, *Operations Research Perspectives*. [DOI](https://doi.org/10.1016/j.orp.2019.100128)。核验：已核验-正式论文（Elsevier）；用途：第3章规则策略基线。
59. **Zou et al., Evaluating battery charging and swapping strategies in a robotic mobile fulfillment system** — 2018, *European Journal of Operational Research*. [DOI](https://doi.org/10.1016/j.ejor.2017.12.008)。核验：已核验-正式论文（Elsevier）；用途：第3、4章充电和换电策略。
60. **Yang et al., Non-Traditional Layout Design for Robotic Mobile Fulfillment System with Multiple Workstations** — 2021, *Algorithms*. [DOI](https://doi.org/10.3390/a14070203)。核验：已核验-正式论文（MDPI）；用途：地图与多工作站实验设计。
61. **Yuan et al., Storage Assignment Optimization in Robotic Mobile Fulfillment Systems** — 2021, *Complexity*. [DOI](https://doi.org/10.1155/2021/4679739)。核验：已核验-正式论文（Crossref/期刊官网）；用途：第3章存储分配。
62. **Keung et al., A cyber-physical robotic mobile fulfillment system in smart manufacturing: The simulation aspect** — 2023, *Robotics and Computer-Integrated Manufacturing*. [DOI](https://doi.org/10.1016/j.rcim.2023.102578)。核验：已核验-正式论文（Elsevier）；用途：第4章数字孪生仿真闭环。
63. **Ding et al., Velocity-based rack storage location assignment for the unidirectional robotic mobile fulfillment system** — 2024, *Transportation Research Part E*. [DOI](https://doi.org/10.1016/j.tre.2024.103533)。核验：已核验-正式论文（Elsevier）；用途：地图方向约束和货架分区。
64. **Wang et al., Storage assignment optimization for fishbone robotic mobile fulfillment systems** — 2022, *Complex & Intelligent Systems*. [DOI](https://doi.org/10.1007/s40747-021-00597-2)。核验：已核验-正式论文（Springer）；用途：多布局、多地图实验。
65. **Zhao et al., Warehouse layout optimization for fishbone robotic mobile fulfillment systems** — 2025, *Expert Systems with Applications*. [DOI](https://doi.org/10.1016/j.eswa.2024.125166)。核验：已核验-正式论文（Elsevier）；用途：地图结构敏感性实验。
66. **Lu et al., An automated guided vehicle conflict-free scheduling approach considering assignment rules in a robotic mobile fulfillment system** — 2023, *Computers & Industrial Engineering*. [DOI](https://doi.org/10.1016/j.cie.2022.108932)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章无冲突调度和第4章拥堵权衡。
67. **Oh et al., Multi-Agent Route Optimization for Robotic Mobile Fulfillment Systems** — 2020, *Journal of the Korean Institute of Industrial Engineers*. [DOI](https://doi.org/10.7232/JKIIE.2020.46.3.230)。核验：已核验-正式论文（Crossref/期刊官网）；用途：第3章RMFS多机器人路径优化。

## 7. 充电、能源、交通、碰撞与死锁

68. **Fu et al., Research on online scheduling and charging strategy of robots based on shortest path algorithm** — 2021, *Computers & Industrial Engineering*. [DOI](https://doi.org/10.1016/j.cie.2021.107097)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章在线充电和排队。
69. **Tomy et al., Battery charge scheduling in long-life autonomous mobile robots via multi-objective decision making under uncertainty** — 2020, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2020.103629)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章充电决策和第4章不确定性。
70. **Chen et al., Does battery management matter? Performance evaluation and operating policies in a self-climbing robotic warehouse** — 2024, *European Journal of Operational Research*. [DOI](https://doi.org/10.1016/j.ejor.2023.06.025)。核验：已核验-正式论文（Elsevier）；用途：充电技术、策略和充电桩数量实验。
71. **Basso et al., An optimization approach and a heuristic procedure to schedule battery charging processes for stackers of palletized cargo** — 2019, *Computers & Industrial Engineering*. [DOI](https://doi.org/10.1016/j.cie.2019.04.045)。核验：已核验-正式论文（Elsevier/Crossref）；用途：仓储充电调度精确模型与启发式。
72. **Gul, Energy Harvesting and Task-Aware Multi-Robot Task Allocation in Robotic Wireless Sensor Networks** — 2023, *Sensors*. [DOI](https://doi.org/10.3390/s23063284)。核验：已核验-正式论文（MDPI/Crossref）；用途：能源—任务耦合。
73. **Raibail et al., Decentralized Multi-Robot Collision Avoidance: A Systematic Review from 2015 to 2021** — 2022, *Symmetry*. [DOI](https://doi.org/10.3390/sym14030610)。核验：已核验-正式论文（MDPI）；用途：第2章碰撞避免综述。
74. **Zhao et al., Spare zone based hierarchical motion coordination for multi-AGV systems** — 2021, *Simulation Modelling Practice and Theory*. [DOI](https://doi.org/10.1016/j.simpat.2021.102294)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章死锁恢复和备用区。
75. **Fujitani et al., Deadlock-Free Method for Multi-Agent Pickup and Delivery Problem Using Priority Inheritance with Temporary Priority** — 2022, *Procedia Computer Science*. [DOI](https://doi.org/10.1016/j.procs.2022.09.212)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章临时优先级和死锁避免。
76. **Salimi Lafmejani and Berman, Nonlinear MPC for collision-free and deadlock-free navigation of multiple nonholonomic mobile robots** — 2021, *Robotics and Autonomous Systems*. [DOI](https://doi.org/10.1016/j.robot.2021.103774)。核验：已核验-正式论文（Elsevier）；用途：第4章闭环安全控制对照。
77. **Tabasso et al., Time Coordination and Collision Avoidance Using Leader-Follower Strategies in Multi-Vehicle Missions** — 2021, *Robotics*. [DOI](https://doi.org/10.3390/robotics10010034)。核验：已核验-正式论文（MDPI）；用途：第4章时序协调和碰撞避免。
78. **Chen et al., Distributed Non-Communicating Multi-Robot Collision Avoidance via Map-Based Deep Reinforcement Learning** — 2020, *Sensors*. [DOI](https://doi.org/10.3390/s20174836)。核验：已核验-正式论文（MDPI/Crossref）；用途：分布式避碰对照。
79. **Arif, Robot coalition formation against time-extended multi-robot tasks** — 2021, *International Journal of Intelligent Unmanned Systems*. [DOI](https://doi.org/10.1108/IJIUS-12-2020-0070)。核验：已核验-正式论文（Emerald/Crossref）；用途：第4章联盟形成和死锁约束。
80. **Tang et al., Energy-limited Lifelong Multi-agent Pickup and Delivery** — 2026, *Machine Intelligence Research*. [DOI](https://doi.org/10.1007/s11633-025-1569-x)。核验：已核验-正式论文（Springer/Crossref）；用途：第4章能源受限终身MAPD；建议作为补充而非核心文献。
81. **Emanuelsson et al., Multiagent Rollout with Reshuffling for Warehouse Robots Path Planning** — 2023, *IFAC-PapersOnLine*. [DOI](https://doi.org/10.1016/j.ifacol.2023.10.1430)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第3章路径基线和第4章顺序重排。

## 8. 数字孪生、异常感知与动态重规划

82. **Stączek et al., A Digital Twin Approach for the Improvement of an Autonomous Mobile Robots (AMR’s) Operating Environment—A Case Study** — 2021, *Sensors*. [DOI](https://doi.org/10.3390/s21237830)。核验：已核验-正式论文（MDPI）；用途：第4章数字孪生验证环境。
83. **Bélanger et al., A Literature Review on Digital Twins in Warehouses** — 2023, *Procedia Computer Science*. [DOI](https://doi.org/10.1016/j.procs.2023.01.302)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第2章仓储数字孪生综述。
84. **Drissi Elbouzidi et al., The Role of AI in Warehouse Digital Twins: Literature Review** — 2023, *Applied Sciences*. [DOI](https://doi.org/10.3390/app13116746)。核验：已核验-正式论文（MDPI/Crossref）；用途：第2章AI与仓储数字孪生研究缺口。
85. **Ashrafian and Pedersen, Digital Twin for Complex Logistics Systems: The Case Study of a Large-Scale Automated Order Picking and Fulfillment System** — 2023, *IFAC-PapersOnLine*. [DOI](https://doi.org/10.1016/j.ifacol.2023.10.808)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章物流系统仿真与运行证据。
86. **Villalonga et al., A decision-making framework for dynamic scheduling of cyber-physical production systems based on digital twins** — 2021, *Annual Reviews in Control*. [DOI](https://doi.org/10.1016/j.arcontrol.2021.04.008)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章状态感知—再调度闭环。
87. **Gao et al., Design of digital twin applications in automated storage yard scheduling** — 2022, *Advanced Engineering Informatics*. [DOI](https://doi.org/10.1016/j.aei.2021.101477)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章不确定场景与仿真优化。
88. **Zhang et al., Digital Twin Enhanced Dynamic Job-Shop Scheduling** — 2021, *Journal of Manufacturing Systems*. [DOI](https://doi.org/10.1016/j.jmsy.2020.04.008)。核验：已核验-正式论文（Elsevier/Crossref）；用途：第4章动态调度和滚动反馈。
89. **Li et al., Digital twin-based job shop anomaly detection and dynamic scheduling** — 2023, *Robotics and Computer-Integrated Manufacturing*. [DOI](https://doi.org/10.1016/j.rcim.2022.102443)。核验：已核验-正式论文（Elsevier/Crossref）；用途：事件检测—重规划触发机制。
90. **Xie et al., Design of a digital-twin-based dynamic scheduling system for AGVs in automated container terminals** — 2026, *Digital Twin*. [DOI](https://doi.org/10.1080/27525783.2026.2668136)。核验：已核验-正式论文（Taylor & Francis/Crossref）；用途：AGV动态调度最新补充。
91. **Yuan et al., Digital-twin-based dynamic flexible job shop scheduling problem via multi-agent proximal policy optimisation** — 2025, *Digital Twin*. [DOI](https://doi.org/10.1080/27525783.2025.2507007)。核验：已核验-正式论文（Taylor & Francis/Crossref）；用途：数字孪生、多智能体和动态调度交叉研究。

## 9. 多智能体协作、博弈与 LLM Agent

92. **Wang et al., A survey on large language model based autonomous agents** — 2024, *Frontiers of Computer Science*. [DOI](https://doi.org/10.1007/s11704-024-40231-1)。核验：已核验-正式论文（Springer）；用途：第2章智能体历史边界和LLM Agent定义。
93. **Guo et al., Large Language Model Based Multi-agents: A Survey of Progress and Challenges** — 2024, *IJCAI*. [IJCAI官方页](https://www.ijcai.org/proceedings/2024/890)。核验：已核验-正式论文（IJCAI）；该 DOI 当前的 Crossref 元数据与 IJCAI 官方记录冲突，因此以会议官方页为准；用途：第2章LLM-MAS角色、通信和协作综述。
94. **Cheng et al., Exploring Large Language Model based Intelligent Agents: Definitions, Methods, and Prospects** — 2024, arXiv:2401.03428. [原始页](https://arxiv.org/abs/2401.03428)。核验：已核验-预印本；用途：Agent组成、规划、记忆和工具调用。
95. **Chen et al., A Survey on LLM-based Multi-Agent System: Recent Advances and New Frontiers in Application** — 2024, arXiv:2412.17481. [原始页](https://arxiv.org/abs/2412.17481)。核验：已核验-预印本；用途：LLM-MAS应用和研究空白。
96. **Zhu et al., A survey of multi-agent deep reinforcement learning with communication** — 2024, *Autonomous Agents and Multi-Agent Systems*. [DOI](https://doi.org/10.1007/s10458-023-09633-6)。核验：已核验-正式论文（Springer/Crossref）；用途：第2章传统MAS通信与LLM自然语言通信的区别。
97. **Lowe et al., Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments** — 2017, *NeurIPS*. [官方页](https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html)。核验：已核验-正式论文（NeurIPS）；用途：第2、4章协作—竞争混合建模。
98. **Foerster et al., Counterfactual Multi-Agent Policy Gradients** — 2018, *AAAI*. [DOI](https://doi.org/10.1609/aaai.v32i1.11794)。核验：已核验-正式论文（AAAI）；用途：第4章个体贡献和反事实信用分配。
99. **Rashid et al., QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning** — 2018, *ICML*. [官方页](https://proceedings.mlr.press/v80/rashid18a.html)。核验：已核验-正式论文（PMLR）；用途：第2章集中训练、分散决策。
100. **Son et al., QTRAN: Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement Learning** — 2019, *ICML*. [官方页](https://proceedings.mlr.press/v97/son19a.html)。核验：已核验-正式论文（PMLR）；用途：第3章多主体价值融合理论参照。
101. **Yu et al., The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games** — 2022, *NeurIPS*. [DOI](https://doi.org/10.52202/068431-1787)。核验：已核验-正式论文（NeurIPS）；用途：第3章协作基线和消融设计。
102. **Kuba et al., Trust Region Policy Optimisation in Multi-Agent Reinforcement Learning** — 2022, *ICLR*. [官方页](https://openreview.net/forum?id=EcGGFkNTxdJ)。核验：已核验-正式论文（OpenReview/ICLR）；用途：第2章异构主体联合更新。
103. **Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models** — 2023, *ICLR*. [官方页](https://openreview.net/forum?id=WE_vluYUL-X)。核验：已核验-正式论文（OpenReview/ICLR）；用途：第3章推理—执行—反馈闭环依据。
104. **Schick et al., Toolformer: Language Models Can Teach Themselves to Use Tools** — 2023, *NeurIPS*. [DOI](https://doi.org/10.52202/075280-2997)。核验：已核验-正式论文（NeurIPS）；用途：第2、3章LLM工具调用和MCP工具链。
105. **Shinn et al., Reflexion: Language Agents with Verbal Reinforcement Learning** — 2023, *NeurIPS*. [DOI](https://doi.org/10.52202/075280-0377)。核验：已核验-正式论文（NeurIPS）；用途：第3章仿真反馈驱动迭代优化。
106. **Park et al., Generative Agents: Interactive Simulacra of Human Behavior** — 2023, *UIST*. [DOI](https://doi.org/10.1145/3586183.3606763)。核验：已核验-正式论文（ACM）；用途：角色、记忆、反思和规划结构。
107. **Hong et al., MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework** — 2024, *ICLR*. [官方页](https://openreview.net/forum?id=VtmBAGCN7o)。核验：已核验-正式论文（OpenReview/ICLR）；用途：第3章专业角色划分和标准作业流程。
108. **Chen et al., AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors** — 2024, *ICLR*. [官方页](https://proceedings.iclr.cc/paper_files/paper/2024/hash/578e65cdee35d00c708d4c64bce32971-Abstract-Conference.html)。核验：已核验-正式论文（ICLR）；用途：第3章异构专家协作和群体涌现。
109. **Wu et al., AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversations** — 2024, *COLM*. [OpenReview正式页](https://openreview.net/forum?id=BAakY1hNKS)。核验：已核验-正式论文（COLM，含 Jiale Liu）；用途：多智能体对话编排与工具执行。
110. **Qian et al., ChatDev: Communicative Agents for Software Development** — 2024, *ACL*. [DOI](https://doi.org/10.18653/v1/2024.acl-long.810)。核验：已核验-正式论文（ACL Anthology）；用途：角色化通信、阶段协作和对话去幻觉。
111. **Liang et al., Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate** — 2024, *EMNLP*. [DOI](https://doi.org/10.18653/v1/2024.emnlp-main.992)。核验：已核验-正式论文（ACL Anthology）；用途：第4章多轮反驳、Judge和观点退化问题。
112. **Li et al., Improving Multi-Agent Debate with Sparse Communication Topology** — 2024, *Findings of EMNLP*. [DOI](https://doi.org/10.18653/v1/2024.findings-emnlp.427)。核验：已核验-正式论文（ACL Anthology）；用途：第4章通信拓扑和成本消融。
113. **Bo et al., Reflective Multi-Agent Collaboration based on Large Language Models** — 2024, *NeurIPS*. [DOI](https://doi.org/10.52202/079017-4397)。核验：已核验-正式论文（NeurIPS）；用途：第3章反思协作和个体贡献识别。
114. **Abdelnabi et al., Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation** — 2024, *NeurIPS*. [DOI](https://doi.org/10.52202/079017-2658)。核验：已核验-正式论文（NeurIPS）；用途：第4章多议题协商、角色效用和裁决局限。
115. **Zhang et al., Chain of Agents: Large Language Models Collaborating on Long-Context Tasks** — 2024, *NeurIPS*. [DOI](https://doi.org/10.52202/079017-4202)。核验：已核验-正式论文（NeurIPS）；用途：Judge上下文压缩和分段证据聚合。
116. **Ma et al., AgentBoard: An Analytical Evaluation Board of Multi-turn LLM Agents** — 2024, *NeurIPS*. [DOI](https://doi.org/10.52202/079017-2365)。核验：已核验-正式论文（NeurIPS）；用途：Agent过程评价、进度指标和可观测性。
117. **Liu et al., Autonomous Agents for Collaborative Task under Information Asymmetry** — 2024, *NeurIPS*. [DOI](https://doi.org/10.52202/079017-0090)。核验：已核验-正式论文（NeurIPS）；用途：第3、4章局部知识、证据交换和通信约束。
118. **Li et al., Language Grounded Multi-agent Reinforcement Learning with Human-interpretable Communication** — 2024, *NeurIPS*. [DOI](https://doi.org/10.52202/079017-2790)。核验：已核验-正式论文（NeurIPS）；用途：第3章可解释通信和自然语言协作。

## 10. 工程规范与官方文档

1. **LangChain, LangGraph Overview** — 官方文档，持续更新。[官方页](https://docs.langchain.com/oss/python/langgraph/overview)。核验：已核验-官方规范；用途：有状态图编排、持久化执行和人工介入。
2. **Linux Foundation A2A Project, Agent2Agent Protocol Specification Release v1.0.0** — 官方规范。[固定版本页](https://github.com/a2aproject/A2A/blob/v1.0.0/docs/specification.md)。核验：已核验-官方规范（非论文）；用途：Agent发现、消息交换和协作任务协议。
3. **Linux Foundation, Launches the Agent2Agent Protocol Project** — 2025，官方公告。[官方页](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents)。核验：已核验-官方规范；用途：A2A来源和治理归属。
4. **Model Context Protocol, MCP Specification 2025-06-18** — 官方规范。[官方页](https://modelcontextprotocol.io/specification/2025-06-18/basic/index)。核验：已核验-官方规范；用途：模型与外部工具、资源的标准接口。
5. **FastAPI, Background Tasks** — 官方文档。[官方页](https://fastapi.tiangolo.com/tutorial/background-tasks/)。核验：已核验-官方规范；用途：异步运行架构说明。

## 11. 最终筛选建议

- 最终论文建议保留 75—85 篇，不机械引用全部候选。
- 第1—2章保留25—30篇，优先近期综述、RMFS、MRTA、MAPF和LLM Agent综述。
- 第3章保留25—30篇，重点覆盖MRTA、多目标MAPD、任务—路径联合规划、异构专家协作和工具执行。
- 第4章保留25—30篇，重点覆盖MAPF-LNS2、动态MAPD、能源调度、死锁、数字孪生、多智能体辩论和裁决。
- 2016—2020年文献只保留难以由近五年工作替代的算法基础，建议不超过最终文献总量的15%。
- 工程规范单列为电子文献或软件/协议文档，不能作为核心理论创新证据。
- 如果严格禁止引用2016年前文献，正文讨论经典研究历史时应写成“根据近年综述所回顾的研究脉络”，不可把近年综述误写成早期概念的首创论文。
