# 多 USV 协同围捕智能决策系统（`ship_code`）

> **作者**：[@sjtuwzl](https://github.com/sjtuwzl)  
> **课题方向**：基于大语言模型与零假阳性行为证伪的水面无人艇（USV）集群协同围捕决策方法研究  
> **工程特性**：100% 自包含、零外部路径依赖，内置纯 Python 2D 物理内核与 **Fossen Otter 6-DOF 欠驱动无人艇仿真**、离线标定档案、上游语义验证防线、端到端命令行、2D 深海雷达 Web 可视化演示台与自定义多目标障碍物战术沙盘；当前已通过 **125/125 项离线自动化单元测试**。

---

## 一、核心思想与系统架构

传统的“自由自然语言 → 大模型直接输出控制参数/规约”管线在连续物理控制场景中存在三大顽疾：
1. **跨环境物理盲视**：不了解当前物理保真度（名义 `B2` vs 通信延迟/丢包/噪声 `B3`），容易在正常口语上过度澄清（FCR 60%–70%）或漏放物理不可行需求；
2. **完备性幻觉与静默错绑**：面对超出观测或策略边界的要求（如“水下噪声 ≤ 80 分贝”“两艘船先追、最后一艘 10s 后再动”），模型常静默丢弃或错绑至无关谓词；
3. **执行盲静默语义错误**：候选规约语法合法、仿真也能跑通，但暗中遗漏约束、翻转方向或反转优先级。

本系统采用 **“标定解耦语义入口 + 零假阳性行为证伪电池 + 多策略族闭环优化与三段式归因 + 自定义地形在线微标定”** 架构彻底化解上述问题：

```text
用户自由中文任务 + 运行环境 (B2/B3, ideal/pid_aw_lpf)
    │
    ▼
① 语义入口（upstream/parser.py｜场景识别 + 标定解耦 CLARA + 表面数字独立抽取）
    ├─ ambiguous / unmeasurable（含不可测传感器 & 超纲分时/异构战术）──► 显式追问/拒识（0 仿真开销）
    └─ clear ──────────────────────────────────────────────────────────► 受限 7 谓词 semantic_spec + 表面断言
    │
    ▼
② 标定落地与静态物理门控（upstream/grounding_gate.py + downstream/grounder.py）
    └─ 基于当前环境离线标定档案 (data/calib_*.json) 落地阈值并检查单维/联合可行域
       └─ 越界 ──► < 10 ms 拦截，返回当前环境精确物理边界与放宽建议（0 仿真开销）
    │
    ▼
③ 两级语义防线（upstream/verifier.py｜§6.1 Binding-Consistent Gate + Tier-1 零假阳性电池）
    ├─ U-A0 静态角色/不可测契约 ｜ U-A1 标定包络 ｜ U-A2 标定样本注入 ｜
    │  U-A3 等尺度优先级交换 ｜ U-A4 极限压垮探针（~4 ms/spec，0 API，0.0% FPR）
    ├─ 命中铁证反例 ──► 触发带反证定向自修复
    └─ Tier-2 ──► 生成精简确定性中文规约确认卡（给人审阅，不靠未校准 LLM 盲拒）
    │
    ▼
④ 下游闭环求解与三段式归因（downstream/api.py｜多策略族 BO + 多种子复核）
    ├─ 遍历 4 类围捕策略族（apf / sector_lock / intercept / wide_spread）+ 20 Hz 闭环仿真
    └─ 未达标时自动归因：search_failure / policy_infeasible / spec_infeasible（定向按优先级放宽）
    │
    ▼
⑤ 自定义沙盘任务分配与多目标避障（sandbox/planner.py｜确定性解析 + 在线微标定 + 分组 BO）
    ├─ sandbox/allocator.py：MILP / Hungarian / Greedy 编组，N < 3M 自动序贯转火
    ├─ sandbox/sim_multi.py：20 Hz 相对速度 CPA 目标 + 圆形礁石 + 友艇三防撞护栏
    └─ 静态门控 → Tier-1 证伪 → 全图联合闭环 → 前端可播 replay（已捕获小组自动原地驻泊看守）
```

### 本版核心特性

- **20 Hz 相对速度 CPA 目标船 + 圆形障碍物 + 友艇三防撞护栏**：在多艇、多目标、圆形岛礁并存的连续物理场景中同时保持友艇—友艇、友艇—目标、友艇—礁石三层安全距离；兵力受限序贯转火时，**已捕获小组自动原地驻泊看守**，不抢占后续目标的合围槽位。
- **自定义多目标障碍物地图沙盘**：Web 端顶栏一键切换「**标准基准 / 自定义地图沙盘**」；画布点击放置我方 USV / 敌方目标（`greedy`/`straight`/`patrol`），拖拽绘制圆形岛礁、拖拽微调位置，支持 JSON 导入导出、离线 HTML 导出与歧义澄清；CLI 支持 `--map <preset|json>`、`--alloc` 及交互式 `/map`、`/alloc`。
- **传统任务分配引擎 + 分层混合 NL 控制**：`MILP`（支持自然语言局部硬指派 / 禁派）+ `Hungarian`（扇区槽位防交叉）+ `Greedy`（就近贪心对照）；兵力不足（$N<3M$）时自动进入**优先级序贯转火**模式。
- **1～5 s 在线极速微标定（Zero-Shot Terrain Calibration）**：对任意自定义地形实时生成 `live_calib`，100% 复用静态可行性门控与零假阳性 Tier-1 证伪电池，无需离线重标定即可端到端闭环。

---

## 二、目录结构

```text
ship_code/
├── config.py                 # 全局配置（仿真物理常数、7 项白名单谓词、标定路径、本地 .env 读取）
├── llm_client.py             # DeepSeek JSON 客户端（标准库实现，含 SHA256 本地缓存与重试）
├── demo_cli.py               # 命令行交互与单次端到端演示入口（澄清续接、/refine、/undo、B2/B3 热切换，--map/--alloc 与 /map、/alloc）
├── demo_visual.py            # 2D 深海雷达 Web 演示台（实时遥测 + 多轮追改 + A/B 对照 + 自定义地图沙盘 + 离线 HTML 导出）
├── demo_mid_replan.py        # 任务中途动态重规划对比演示（t_switch 快照在线残余时间重规划 vs 不重规划基线）
├── requirements.txt          # 极简依赖（仅 numpy / scipy）
├── .env.example              # API Key 配置模板（真实 .env 已写入 .gitignore，不入库）
├── REPORT_E4_EVAL.md         # E4 60 条口语中文批量评测完整表格报告
├── REPORT_P1_BENCHMARKS.md   # P1 进阶实验报告（OOD 盲测 + 自修复 + 闭环矩阵 + 多轮精炼 + 中途重规划）
├── REPORT_SANDBOX_BENCHMARKS.md # 自定义沙盘 S-1/S-2/S-3 批量定量评测报告
├── data/                     # 官方冻结 B2/B3 × ideal/pid_aw_lpf 标定档案与整定控制器增益
├── upstream/                 # 自由自然语言上游主干
│   ├── schema.py             # 规约/断言规范化与 SpecState 持久化容器
│   ├── parser.py             # 场景识别、标定解耦 CLARA 解析与独立 Pass-1 数字/定性/优先级抽取
│   ├── grounding_gate.py     # 标定加载、分位数落地与物理可行域门控
│   ├── verifier.py           # §6.1 Binding-Consistent Gate、U-A0~U-A4 证伪电池、在线自修复与确认卡
│   ├── refiner.py            # 多轮增量 SpecDelta 编辑、防回归证伪与版本回退
│   ├── mid_replan.py         # 任务中途断点快照、在线残余时间重规划与双段轨迹拼接
│   └── pipeline.py           # 端到端主干编排 run_mission(...)（含共享客户端、默认防撞底线与重试）
├── downstream/               # 自包含下游仿真、优化与归因引擎
│   ├── sim_core/             # 纯 Python 2D USV 围捕物理内核与几何安全层
│   ├── controller.py         # Nomoto + 抗饱和低通滤波 PID_AW_LPF 航向控制器
│   ├── strategies.py         # 4 类围捕策略族参数化实现
│   ├── sim_env.py            # B1/B2/B3 多保真度闭环仿真与可选逐帧录制
│   ├── spec_eval.py          # 统一规约编译器（词典序分层惩罚）与硬判定
│   ├── calibrate.py          # 环境物理可行域分位数标定
│   ├── grounder.py           # 确定性分位数落地与定向放宽
│   ├── solver.py             # BO / LHS 策略参数优化器
│   ├── diagnose.py           # 三段式自动归因诊断器
│   └── api.py                # 冻结对外入口 solve_and_verify(...)（含最差种子安全统计与 search_failure 重试）
├── sandbox/                  # 自定义多目标 / 障碍物地图沙盘
│   ├── map_spec.py           # MapSpec 数据结构、规范化校验、3 套内置预设与 JSON 导入导出
│   ├── allocator.py          # MILP（自然语言硬指派/禁派）/ Hungarian 槽位防交叉 / Greedy 对照 + 兵力不足序贯转火
│   ├── sim_multi.py          # 20 Hz 多 USV + 多目标 + 圆形礁石闭环，CPA 目标船与友艇/目标/礁石三防撞护栏
│   └── planner.py            # 端到端编排：地理/编组解析 → 在线微标定 live_calib → 门控 → Tier-1 → 分组 BO → 全图闭环
├── benchmarks/               # E4、P1 与沙盘正式批量评测套件
│   ├── e4_dataset.py         # 60 条 7 分桶口语中文基准（跨环境真值经标定单测锁死）
│   ├── e4_ood_dataset.py     # 36 条未见分布盲测集（错别字/混合不可测/双重否定/两轮澄清）
│   ├── run_e4_eval.py        # 4 臂消融 + Tier-1 压测 + 12 例闭环一键批测脚本
│   ├── run_p1_experiments.py # OOD 盲测 + 自修复恢复率 + B2/B3 × ideal/pid_aw_lpf 矩阵脚本
│   └── run_sandbox_eval.py   # 沙盘 S-1 分配消融 / S-2 微标定闭环 / S-3 安全防线批量评测
└── tests/                    # 125 项离线自动化单元测试（核心 69 项 + Otter 6-DOF / 公开语料溯源 / 人工双盲 / LGBO & MF-LABO / 参数语义对照扩展 56 项）
    ├── test_sandbox.py       # 自定义地图、分配器、在线微标定与多目标避障回归测试
    ├── test_t6_public_corpus.py  # ARL-SCOUT / CLARA / SafeAgentBench 逐条溯源迁移测试
    ├── test_t7_human_blind.py    # 外部人工双盲评测集与标注一致性测试
    ├── test_item2b_los_encircle.py # Fossen LOS 教科书 SI 参数 vs 黑盒参数逐位同构单测
    └── test_prior_lgbo.py / test_mf_labo.py / test_prior_distiller.py  # 统计蒸馏、自适应权重与多保真 BO 测试
```

---

## 三、最新实测数据总表（与 3 份 REPORT 100% 一致）

### 3.1 单元测试

- **125/125 全部通过**（已由核心 **69 项** 持续扩展至 **125 项** 离线自动化测试，覆盖 17 个测试模块，全程离线、无需 API Key）：
  - **核心 69 项**：架构零外部依赖隔离、上游语义防线与 Tier-1 证伪电池、下游物理闭环与三段式归因、多轮增量精炼与回退、自定义地图多目标避障沙盘，以及 Otter 6-DOF 欠驱动建模与防泄露严格性校验；
  - **公开基准与算法扩展 56 项**：权威公开语料逐条溯源迁移校验（**ARL-SCOUT / CLARA-Dataset / SafeAgentBench**，`test_t6_public_corpus.py`）、外部人工双盲评测一致性校验（`test_t7_human_blind.py`）、离线标定统计蒸馏与显著性门控（`test_prior_distiller.py`）、跨保真度相关性测算（`test_fidelity_corr.py`）、`Prior-LGBO` 自适应权重与 `pid_current` / Pearson 门控 `MF-LABO` 单测（`test_prior_lgbo.py`、`test_mf_labo.py`），以及教科书 SI 物理参数与黑盒参数同构对照单测（`test_item2b_los_encircle.py`）。

### 3.2 E4 基准（[REPORT_E4_EVAL.md](./REPORT_E4_EVAL.md)）

**60 条口语中文 × B2/B3 四臂消融：完整主干（Arm 4）双环境均 100.0% 准确率、0.0% FCR。**

| 环境 | 方案臂 | 4分类总准 | 误澄清/误拒 (`FCR↓`) | 跨环境边界 | 歧义召回 | 不可测传感器 | 超纲战术拒识 | Top-1 优先级 | 显式数值 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2** | 纯规则+标定（零 LLM） | 80.0% | 0.0% | 100.0% | 50.0% | 62.5% | 0.0% | 81.8% | 100.0% |
| **B2** | 直出 LLM（无标定解耦） | 53.3% | 60.0% | 70.0% | 100.0% | 100.0% | 33.3% | 36.4% | 90.0% |
| **B2** | **Arm 4：完整主干** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **B3** | 纯规则+标定（零 LLM） | 80.0% | 0.0% | 100.0% | 50.0% | 62.5% | 0.0% | 81.8% | 100.0% |
| **B3** | 直出 LLM（无标定解耦） | 45.0% | 70.0% | 10.0% | 100.0% | 100.0% | 50.0% | 72.7% | 85.0% |
| **B3** | **Arm 4：完整主干** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

- **Tier-1 证伪电池（40 条真实解析 E4 规约，均值 4.37 ms/spec，零 API）**：真实忠实规约 **0.0% FPR (0/40)**；方向翻转 / 遗漏约束 / 优先级反转 / 越出包络 **U1～U4 均 100.0% 检出**；跨槽位错绑 U7 单独 **97.5%**，**U7 + Binding Gate 联合 40/40（100.0%）**；理论不可见控制项（目标缩放 ×2.5、冗余松弛行）严格 **0.0%**。
- **12 例端到端闭环**：**91.7% 全约束达标、100% 捕获、100% 零目标碰撞**（整船零碰撞 91.7%），均摊求解 **5.82 s**。

### 3.3 P1 进阶基准（[REPORT_P1_BENCHMARKS.md](./REPORT_P1_BENCHMARKS.md)）

- **OOD 36 条盲测（零调优）**：B2/B3 均 **100.0% 准确率（0.0% FCR）**，两轮澄清 **4/4（100.0%）** 闭环通过。
- **静默缺陷自修复**：80 例缺陷 Tier-1 捕出 **80/80（100.0%）**；1 轮定向自修复恢复 **65/80（81.2%）**（方向翻转 95.0%、漏约束 85.0%、优先级反转 65.0%、越界 80.0%）。
- **`B2/B3 × ideal/pid_aw_lpf` 闭环矩阵（48 例，`budget=25` + 自动重试 + 默认防撞底线）**：

| 配置（保真度 / 执行器） | 全约束达标率 | 捕获率 | 零目标碰撞率 | 均摊求解耗时 |
| :---: | :---: | :---: | :---: | :---: |
| **B2 / `ideal`** | **100.0%** | **100.0%** | **100.0%** | 3.56 s |
| **B2 / `pid_aw_lpf`** | **100.0%** | **100.0%** | **100.0%** | 9.16 s |
| B3 / `ideal` | 75.0% | 100.0% | 100.0% | 10.24 s |
| B3 / `pid_aw_lpf` | 50.0% | 83.3% | 91.7% | 24.56 s |

- **Exp P1-D 多轮增量精炼**：16 组（12 组确定性 + 4 组真实 LLM 端到端）**93.8% 通过（15/16）**、未修改约束 **100.0% 零回归**，平均 **529.68 ms**。
- **Exp P1-E 中途动态重规划**：9 组（`straight/greedy/cross` × seed 0/1/2）平均在线重规划 **668.2 ms**；后半程 `min_pair_dist` 平均提升 **+2.18 m**；重规划后 **100% 捕获且 100% 零目标碰撞**（最小距目标 3.9 m）。

### 3.4 自定义沙盘基准（[REPORT_SANDBOX_BENCHMARKS.md](./REPORT_SANDBOX_BENCHMARKS.md)）

- **S-1 分配器消融（4 地形 × 3 求解器 = 12 组）**：**12/12 全部可行**；MILP 平均耗时 **1.26 ms**，相对 Greedy 平均总代价 **-0.65%**；自然语言局部硬指派满足率 **100.0%（2/2）**。
- **S-2 复杂地形闭环 + 在线微标定（3 预设图 × B2/B3 = 6 组）**：**5/5 求解组 100% 捕获（8/8 目标）、100% 零碰撞（友艇 / 目标 / 礁石全 0）**，平均总耗时 **5.16 s**（其中在线微标定平均 2.659 s）；B3 超界图由在线微标定门控安全拦截（`infeasible`，零下游求解开销）。
- **S-3 安全防线**：不可测指令拒识、歧义澄清、兵力不足分配拦截三类用例按预期拦截 **3/3（100.0%）**，均未进入下游求解。

### 3.5 近期持续迭代：公开语料盲测与 Otter 6-DOF 欠驱动升级

- **上游零调优盲测扩展（冻结解析器 `parser-freeze-v1`）**：
  - **T6 权威公开语料逐条溯源迁移集**（32 条，逐条保留原始仓库与条目 ID，覆盖 `ARL-SCOUT`、`CLARA-Dataset`、`SafeAgentBench`）：零调优盲测 B2 **90.62%（29/32）**、B3 **84.38%（27/32）**；
  - **T7 外部人工盲测集**（32 条由外部人员独立撰写并经双人盲评互检，`Cohen's κ = 1.0000`）：零调优盲测 B2/B3 均 **93.75%（30/32）**。
- **下游 Otter 6-DOF 欠驱动高保真仿真与防泄露协议**：
  - 接入 Fossen 6-DOF 欠驱动无人艇水动力仿真（含海流漂移与 ILOS 侧滑角补偿），并严格隔离离线标定种子 `(0, 1)`、在线寻优种子 `(2, 3)` 与留出盲测种子 `(100..104)`；
  - 升级安全约束贝叶斯优化（`cBO / EIC`）、离线标定统计蒸馏与自适应先验（`Prior-LGBO`）、物理对齐低保真 `pid_current`（67 ms，B2 `safe_acc 0.801`、共捕获 `capture_time` ρ `0.485`）与 Pearson 相关性门控多保真优化（`MF-LABO`），以及 Fossen LOS 教科书 SI 参数 vs 黑盒参数控制变量基准（`benchmarks/run_item2b_param_semantics.py`）。

---

## 四、快速开始

### 1. 环境安装
要求 Python 3.10+：
```bash
pip install -r requirements.txt
```

### 2. 配置 DeepSeek API Key（安全隔离）
将 `.env.example` 复制为 `.env` 并填入自己的 Key（`.env` 已在 `.gitignore` 中忽略，**请勿将真实 Key 提交至版本库**）：
```bash
cp .env.example .env
# 编辑 .env，设置 DEEPSEEK_API_KEY=your_deepseek_api_key_here
```
也可直接通过系统环境变量 `DEEPSEEK_API_KEY` 注入。

### 3. 运行离线单元测试（125/125，无需 API Key）
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### 4. 启动 2D 深海雷达可视化 Web 演示台（推荐）
```bash
# 交互式 Web 演示台（支持自由输入、实时遥测曲线、多轮增量改需求与回退、A/B 对照与离线 HTML 导出）
python demo_visual.py

# 任务中途动态重规划双轨迹对比演示（t=16s 快照在线重规划 vs 不重规划基线）
python demo_mid_replan.py
```
Web 顶栏可在「**标准基准模式**」与「**自定义地图沙盘（多目标 + 障碍物）**」之间一键切换。

### 5. 启动命令行交互演示（含自定义地图 `--map` 模式）
```bash
# 交互式 REPL（内置 5 个示例，支持 /env B3、/refine 增量追改、/undo 回退、/solve off）
python demo_cli.py

# 自定义多目标/障碍物沙盘 CLI 模式（支持预设名或 JSON 地图文件）
python demo_cli.py --map force_limited_seq
python demo_cli.py --map island_dual --alloc milp "1号必须追T1，120秒内把两个目标都围住，安全第一，别撞船"
python demo_cli.py --map force_limited_seq --alloc milp "先抓东边那艘，140秒内全部围住，千万别撞礁石"
```
沙盘 REPL 内可用 `/map <preset|json_path|off>` 切换地图、`/alloc milp|hungarian|greedy` 切换分配器。

### 6. 自定义多目标战术沙盘（`sandbox/`）
- **交互式画布编辑**：点击放置任意数量我方 USV / 敌方目标船（`greedy`/`straight`/`patrol`），拖拽绘制圆形岛礁障碍物并拖拽微调位置；支持 JSON 导入导出与 3 套内置复杂地形（`island_dual` 6v2、`strait_blockade` 4v1、`force_limited_seq` 4v2 兵力受限序贯转火）。
- **传统分配引擎对比**：内置 `MILP`（全局最优 + 自然语言局部硬指派/禁派）、`Hungarian`（扇区槽位防交叉）与 `Greedy`（就近贪心基线）实时对比总代价与航线交叉数；兵力不足（$N<3M$）自动启动**优先级序贯转火**。
- **在线极速微标定 + 完整复用证伪防线**：针对任意自定义地形在 **1～5 s** 内自动跑轻量 LHS 在线微标定（`live_calib`），无缝复用静态物理门控、Tier-1 零假阳性证伪与中文确认卡；20 Hz 步进中同时护航友艇、目标船与圆形岛礁，已捕获小组自动原地驻泊看守。

### 7. 一键复现 E4、P1 与沙盘批量评测
```bash
python -m benchmarks.run_e4_eval
python -m benchmarks.run_p1_experiments
python -m benchmarks.run_sandbox_eval
```
三条命令分别产出 [REPORT_E4_EVAL.md](./REPORT_E4_EVAL.md)、[REPORT_P1_BENCHMARKS.md](./REPORT_P1_BENCHMARKS.md) 与 [REPORT_SANDBOX_BENCHMARKS.md](./REPORT_SANDBOX_BENCHMARKS.md)。

---

## 五、作者信息

- **Author**: [@sjtuwzl](https://github.com/sjtuwzl)（Shanghai Jiao Tong University）
