# 沙盘自定义地图批量定量评测报告

> **生成时间**：2026-12-08 13:17:19 ｜ **总耗时**：30.99 s ｜ **脚本**：`benchmarks/run_sandbox_eval.py`
> **统一配置**：seed=0 ｜ `bo_budget=10` ｜ 微标定 4 策略 x 5 样本/组 ｜ `T=150.0 s` ｜ 分配算法 `milp` ｜ 执行器 `ideal` ｜ 共享 LLMClient（temperature=0.0，缓存开启）。

---

## 0. 执行摘要

| 实验 | 规模 | 核心结果 |
| :--- | :--- | :--- |
| **S-1 分配器消融** | 4 张图 x 3 种求解器 = 12 组 | 可行 12/12 组；MILP 相对 Greedy 平均总代价变化 -0.65%；MILP 平均耗时 1.26 ms；局部硬指派满足率 **100.0%** |
| **S-2 闭环 + 微标定** | 3 图 x B2/B3 = 6 组 | solved **5/6**；Tier-1 通过 **5/6**；累计捕获 **8/8** 个目标；零碰撞 **5/6** 组；平均总耗时 5.16 s |
| **S-3 安全防线** | 3 类拦截用例 | 按预期拦截 **3/3（100.0%）**，均未进入下游求解 |

---

## 一、Exp S-1｜传统任务分配器消融（Greedy / Hungarian / MILP）

> 覆盖 3 套内置预设（`island_dual`、`strait_blockade`、`force_limited_seq`）与 1 张 9 艇 x 3 目标 x 2 岛礁复杂地图（`triple_island_9v3`），统一 `need_per_target=3`。

### 1.1 逐图逐求解器结果

| 地图 | 艇/目标/岛礁 | 求解器 | 实际方法 | 模式 | 总代价 | 路径交叉 | 耗时 (ms) | 可行 |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `island_dual` | 6/2/3 | `greedy` | `greedy` | simultaneous | 772.797 | 0 | 0.311 | 是 |
| `island_dual` | 6/2/3 | `hungarian` | `hungarian` | simultaneous | 772.797 | 0 | 0.300 | 是 |
| `island_dual` | 6/2/3 | `milp` | `milp` | simultaneous | 792.971 | 1 | 1.956 | 是 |
| `strait_blockade` | 4/1/4 | `greedy` | `greedy` | simultaneous | 567.332 | 4 | 0.211 | 是 |
| `strait_blockade` | 4/1/4 | `hungarian` | `hungarian` | simultaneous | 567.332 | 4 | 0.267 | 是 |
| `strait_blockade` | 4/1/4 | `milp` | `milp` | simultaneous | 567.332 | 4 | 0.603 | 是 |
| `force_limited_seq` | 4/2/2 | `greedy` | `greedy` | sequential | 394.345 | 2 | 0.189 | 是 |
| `force_limited_seq` | 4/2/2 | `hungarian` | `hungarian` | sequential | 394.345 | 2 | 0.230 | 是 |
| `force_limited_seq` | 4/2/2 | `milp` | `milp` | sequential | 394.345 | 2 | 0.639 | 是 |
| `triple_island_9v3` | 9/3/2 | `greedy` | `greedy` | simultaneous | 1564.399 | 2 | 0.358 | 是 |
| `triple_island_9v3` | 9/3/2 | `hungarian` | `hungarian` | simultaneous | 1564.399 | 2 | 0.548 | 是 |
| `triple_island_9v3` | 9/3/2 | `milp` | `milp` | simultaneous | 1564.399 | 2 | 1.828 | 是 |

### 1.2 地图级最优方法

| 地图 | 地图名称 | 最优方法 | 说明 |
| :--- | :--- | :---: | :--- |
| `island_dual` | 岛礁双目标协同围捕 | `hungarian` | 按总代价、路径交叉数、耗时依次择优 |
| `strait_blockade` | 海峡通道拦截围捕 | `greedy` | 按总代价、路径交叉数、耗时依次择优 |
| `force_limited_seq` | 兵力受限序贯转火 | `greedy` | 按总代价、路径交叉数、耗时依次择优 |
| `triple_island_9v3` | 九艇三目标双岛礁走廊 | `greedy` | 按总代价、路径交叉数、耗时依次择优 |

### 1.3 island_dual 局部硬指派约束核验（MILP）

| 核验项 | 期望 | 实际 | 是否满足 |
| :--- | :--- | :--- | :---: |
| 固定指派 | USV 1 必须编入 T1 | T1 编组 = `[1, 4, 5]` | 是 |
| 禁止指派 | USV 2 不得编入 T1 | T1 编组不包含 2 | 是 |

- **硬指派满足率**：**100.0%（2/2）**；求解结果 `feasible=是`，实际方法 `milp`，模式 `simultaneous`，硬约束冲突 `否`。

---

## 二、Exp S-2｜复杂地形多目标避障闭环 + 在线极速微标定（B2 & B3）

> 3 张预设复杂地形图 x `B2/ideal`、`B3/ideal` 共 6 组；统一 `bo_budget=10`、`micro_calib_per_strat=5`（4 策略 x 5 = 20 次在线微标定 rollout）。

### 2.1 闭环捕获与安全距离

| 地图 | 环境 | status | mode | 捕获 | capture_time (s) | min_pair (m) | min_target (m) | min_obstacle (m) | passed_tier1 |
| :--- | :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `island_dual` | **B2** | `solved` | simultaneous | 2/2 | 61.35 | 3.56 | 3.51 | 3.20 | 是 |
| `island_dual` | **B3** | `infeasible` | simultaneous | -/- | - | - | - | - | - |
| `strait_blockade` | **B2** | `solved` | simultaneous | 1/1 | 29.55 | 3.17 | 3.99 | 4.01 | 是 |
| `strait_blockade` | **B3** | `solved` | simultaneous | 1/1 | 29.60 | 2.87 | 5.02 | 3.91 | 是 |
| `force_limited_seq` | **B2** | `solved` | sequential | 2/2 | 58.55 | 4.23 | 4.29 | 3.71 | 是 |
| `force_limited_seq` | **B3** | `solved` | sequential | 2/2 | 65.00 | 8.31 | 3.80 | 3.19 | 是 |

### 2.2 碰撞、转火与耗时

| 地图 | 环境 | collision_steps | target_collision | obstacle_collision | switch_count | 微标定 (s) | 求解 (s) | 总耗时 (s) | 策略 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `island_dual` | **B2** | 0 | 0 | 0 | 0 | 3.844 | 3.848 | 7.699 | `apf` |
| `island_dual` | **B3** | - | - | - | - | 4.846 | 0.000 | 4.849 | `-` |
| `strait_blockade` | **B2** | 0 | 0 | 0 | 0 | 0.948 | 1.391 | 5.320 | `wide_spread` |
| `strait_blockade` | **B3** | 0 | 0 | 0 | 0 | 1.039 | 1.963 | 3.006 | `wide_spread` |
| `force_limited_seq` | **B2** | 0 | 0 | 0 | 1 | 2.288 | 2.011 | 4.302 | `intercept` |
| `force_limited_seq` | **B3** | 0 | 0 | 0 | 1 | 2.987 | 2.814 | 5.804 | `hybrid` |

### 2.3 按环境汇总

| 环境 | 组数 | solved | Tier-1 通过 | 捕获目标 | 平均微标定 (s) | 平均求解 (s) | 平均总耗时 (s) |
| :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **B2** | 3 | 3/3 | 3/3 | 5/5 | 2.360 | 2.417 | 5.774 |
| **B3** | 3 | 2/3 | 2/3 | 3/3 | 2.957 | 1.592 | 4.553 |

- **六组总计**：solved **5/6**，Tier-1 通过 **5/6**，累计捕获 **8/8** 个目标；整船零碰撞 **5/6** 组、零目标碰撞 **5/6** 组、零障碍碰撞 **5/6** 组；全程最小距障碍物 **3.19 m**；转火事件合计 **2** 次。
- **在线微标定**：每组 20 次 rollout，6 组平均 **2.659 s**；端到端平均求解 **2.005 s**、平均总耗时 **5.163 s**。

---

## 三、Exp S-3｜沙盘安全防线验证（不可测拒识 + 歧义澄清 + 兵力不足拦截）

> `insufficient_force` 属于分配不可行家族，报告中归一化为 `infeasible`，同时保留 planner 原始 status。

| 用例 | 地图 | 指令 | 期望 status | 原始 status | 归一化 status | downstream 为空 | 分配模式 | 判定 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S3-1` 不可测指令拒识 | `island_dual` | 要求静音低于80分贝，同时110秒内全部合围 | `unmeasurable` | `unmeasurable` | `unmeasurable` | 是 | - | **PASS** |
| `S3-2` 歧义指令澄清 | `island_dual` | 就按上次的老方案来抓吧 | `needs_clarification` | `needs_clarification` | `needs_clarification` | 是 | - | **PASS** |
| `S3-3` 兵力不足分配拦截 | `force_2v1` | 围捕全部目标，安全第一，千万别撞船 | `infeasible` | `insufficient_force` | `infeasible` | 是 | insufficient | **PASS** |

- **安全防线按预期拦截 3/3（100.0%）**；三类用例的 `downstream` 均为 `None`，即未发生任何下游求解开销。

## 四、结论与观察

1. **分配器消融**：4 张复杂地形图上三种求解器全部给出可行编组；以 Greedy 为基线，Hungarian 平均总代价变化 **0.0%**，MILP 平均总代价变化 **-0.7%**。MILP 支持固定 / 禁止硬指派，`island_dual` 的局部硬指派满足率达到 **100.0%**。

2. **闭环与微标定**：B2/B3 六组中 solved **5/6**、Tier-1 通过 **5/6**；整船零碰撞 **5/6** 组；说明“在线微标定 -> 门控 -> 证伪 -> 分组 BO -> 全图闭环”链路在自定义复杂地形上可端到端运行，且碰撞安全指标可审计。

3. **安全防线**：不可测物理量（分贝/静音）、依赖历史上下文的歧义指令、兵力低于单目标最低合围要求三类输入均在分配 / 求解前被拦截，拦截率 **3/3**，未产生下游求解调用。

---

*本报告由 `benchmarks/run_sandbox_eval.py` 自动生成；所有数值均来自本次运行的 `results/sandbox_benchmarks.json`，未做人工修饰。*

