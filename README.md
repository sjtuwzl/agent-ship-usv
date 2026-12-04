# `ship_code` — 自由自然语言驱动的多 USV 协同围捕端到端主干

本目录为 **100% 自包含、零外部引用** 的完整系统工程，可直接拷贝到任意 Python 3.10+ 环境独立运行。

## 目录结构

```text
ship_code/
├── config.py                 # 全局统一配置（仿真物理常数、7 项谓词白名单、标定路径与 .env 读取）
├── llm_client.py             # 统一 DeepSeek JSON 客户端（含 SHA256 本地缓存与重试）
├── demo_cli.py               # 命令行交互 / 单次演示入口
├── demo_visual.py            # 可视化 Web 演示台与离线 2D 雷达围捕动画导出入口
├── benchmarks/               # E4 正式 60 条口语中文批量评测套件（4 臂消融 + Tier-1 压测 + 闭环面板）
│   ├── e4_dataset.py         # 60 条 7 分桶基准（B2/B3 跨环境边界经标定单测锁死）
│   └── run_e4_eval.py        # 一键批量评测脚本，输出 results/e4_batch_eval.json
├── data/                     # 官方冻结标定档案（B2/B3 × ideal/pid_aw_lpf）与控制器参数
├── downstream/               # 自包含下游求解与闭环仿真层
│   ├── sim_core/             # 纯 Python 2D USV 围捕物理内核与安全层
│   ├── controller.py         # Nomoto + PID_AW_LPF 底层航向执行器
│   ├── strategies.py         # 4 类围捕策略族（APF / sector_lock / intercept / wide_spread）
│   ├── sim_env.py            # B1/B2/B3 闭环仿真封装
│   ├── spec_eval.py          # 统一规约编译器（词典序分层惩罚）与硬判定
│   ├── calibrate.py          # 环境物理可行域分位数标定
│   ├── grounder.py           # 确定性分位数落地与定向放松
│   ├── solver.py             # BO / LHS 策略参数优化器
│   ├── diagnose.py           # 三段式自动归因诊断器（静态门控 / 反查 / 跨策略汇总）
│   └── api.py                # 冻结主入口 solve_and_verify(...)
├── upstream/                 # 自由自然语言上游主干
│   ├── schema.py             # 语义规约/断言规范化与 SpecState 持久化容器
│   ├── parser.py             # 场景识别 + 标定解耦版 CLARA + 独立中文表面数字抽取
│   ├── grounding_gate.py     # 标定缓存加载与静态物理可行域门控
│   ├── verifier.py           # §6.1 Binding-Consistent Gate + Tier-1 证伪电池 + 定向修复 + Tier-2 确认卡
│   └── pipeline.py           # 端到端主干编排 run_mission(...)
└── tests/                    # 21 项全自动单元测试（隔离自检 + 下游 14 项 + 上游 5 项）
```

## 快速开始

1. **配置 API Key**（本地 `.env` 已忽略，不入库）：
   复制 `.env.example` 为 `.env` 并填入 `DEEPSEEK_API_KEY`（或通过系统环境变量注入）。
2. **运行全量单元测试**（离线免 API，含零外部引用扫描）：
   ```bash
   cd ship_code
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
3. **单次运行自由中文围捕任务（端到端闭环求解）**：
   ```bash
   python demo_cli.py "目标会主动贪心躲避，要求一分钟内抓住，队形尽量铺开，安全间距第一，千万别撞船" --fidelity B2 --budget 12
   ```
4. **仅跑上游解析 + 标定门控 + Tier-1 证伪（不启动闭环仿真）**：
   ```bash
   python demo_cli.py "目标直线逃跑，90秒内抓住，但最小安全间距不低于8.5米" --fidelity B3 --no-solve
   ```
5. **交互式命令行模式**：
   ```bash
   python demo_cli.py --interactive --fidelity B2 --budget 10
   ```
6. **可视化 Web 演示台（自动弹出浏览器播放 2D 围捕雷达动画）**：
   ```bash
   # 交互式 Web 演示台（推荐：自由输入中文、切换 B2/B3、实时播放动画、一键导出离线 HTML）
   python demo_visual.py

   # 单次生成策略并自动弹出离线可视化回放页
   python demo_visual.py "目标横穿过来，尽量省电，一分钟左右围住就行，安全第一" --fidelity B2 --budget 12
   ```
7. **一键运行 E4 批量评测（自动生成表格化 Markdown 报告）**：
   ```bash
   python -m benchmarks.run_e4_eval
   # 默认自动输出：
   #   results/e4_batch_eval.json   （原始数据）
   #   results/e4_batch_report.md   （自动整理的多表格 Markdown 报告）
   # 可选调节 BO 预算或另存报告：
   python -m benchmarks.run_e4_eval --budget 20 --report-out results/e4_report_b20.md
   ```
