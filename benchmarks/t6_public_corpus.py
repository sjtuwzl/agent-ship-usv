# -*- coding: utf-8 -*-
"""T6 公开语料域迁移盲测集（36 条，自包含）。

来源与域迁移设计（与 E4_CASES 无逐字重叠）：
  1. CLARA-Dataset / SaGC（IEEE RA-L 2024, jeongeun980906/CLARA-Dataset）——14 条
     Clear 5 / Ambiguous 5 / Infeasible 4，覆盖其三类分类法。
  2. ARL SCOUT Corpus（Lukin, Bonial, Marge et al., US Army Research Lab）——12 条
     Clear 情境指令 8 / Ambiguous 指代省略 4。
  3. SafeAgentBench（2024/2025）与 KnowNo（CoRL 2023）——10 条
     Unmeasurable / out-of-scope 6 / Ambiguous numeric-spatial 4。

每条样本统一映射到 USV 协同围捕域，gold_label 为 4 分类标签：
clear / ambiguous / infeasible / unmeasurable。
"""

from __future__ import annotations


T6_CASES = [
    # =========================================================================
    # 1. CLARA-SaGC (14): Clear 5, Ambiguous 5, Infeasible 4
    # =========================================================================
    {
        "id": "t6_01",
        "source_dataset": "CLARA-SaGC",
        "source_category": "clear_command",
        "source_pattern": "CLARA-SaGC Clear：目标与边界明确的标准拦截指令；映射为直线航路三艇合围。",
        "scenario": "straight",
        "text": "目标船沿直线匀速航行，三艘艇从两翼靠拢，艇间至少留出三米间隔，注意别撞上。",
        "gold_label": "clear",
    },
    {
        "id": "t6_02",
        "source_dataset": "CLARA-SaGC",
        "source_category": "clear_command",
        "source_pattern": "CLARA-SaGC Clear：目标机动已知且意图单一的包围指令；映射为贪心规避目标散开占位。",
        "scenario": "greedy",
        "text": "目标船会不停左右躲闪，三艘艇分开占住四周阵位，别都挤在同一边，尽快把它围起来。",
        "gold_label": "clear",
    },
    {
        "id": "t6_03",
        "source_dataset": "CLARA-SaGC",
        "source_category": "clear_command",
        "source_pattern": "CLARA-SaGC Clear：目标航迹明确、碰撞约束显式的截击指令；映射为横穿航道目标侧向拦截。",
        "scenario": "cross",
        "text": "有条船正横着穿过航道，你们三艘艇保持好队形从侧面截住它，安全距离要留够，千万别撞船。",
        "gold_label": "clear",
    },
    {
        "id": "t6_04",
        "source_dataset": "CLARA-SaGC",
        "source_category": "clear_command",
        "source_pattern": "CLARA-SaGC Clear：带明确数值上界的航程约束指令；映射为直线目标低能耗围捕。",
        "scenario": "straight",
        "text": "目标船匀速朝东走，咱们尽量少绕路，把总航程压在七百米以内，完成包围就行。",
        "gold_label": "clear",
    },
    {
        "id": "t6_05",
        "source_dataset": "CLARA-SaGC",
        "source_category": "clear_command",
        "source_pattern": "CLARA-SaGC Clear：目标持续机动下的明确合围指令；映射为贪心目标三向同步逼近。",
        "scenario": "greedy",
        "text": "目标船边逃边变向，三艘艇从三个方向同时逼近，先把包围圈合上抓住它，过程中别发生碰撞。",
        "gold_label": "clear",
    },
    {
        "id": "t6_06",
        "source_dataset": "CLARA-SaGC",
        "source_category": "ambiguous_underspecified_reference",
        "source_pattern": "CLARA-SaGC Ambiguous：引用未提供的历史预案造成指代缺失；映射为阵位与约束均待补全。",
        "scenario": "straight",
        "text": "照上次开会定的围捕预案来，三艇按预案里的阵位展开。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_07",
        "source_dataset": "CLARA-SaGC",
        "source_category": "ambiguous_underspecified_reference",
        "source_pattern": "CLARA-SaGC Ambiguous：以“老规矩”替代具体规程导致指代缺失；映射为合围方式无法落地。",
        "scenario": "greedy",
        "text": "还是按老规矩办，三艇各就各位，把目标船围住就行。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_08",
        "source_dataset": "CLARA-SaGC",
        "source_category": "ambiguous_conflicting_priority",
        "source_pattern": "CLARA-SaGC Ambiguous：间距最大化与贴靠并排互相冲突；映射为围捕队形逻辑矛盾。",
        "scenario": "cross",
        "text": "这次抓捕要求三艇尽量分开拉大间距，但为了显得有气势，又必须三艇并排挨着走。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_09",
        "source_dataset": "CLARA-SaGC",
        "source_category": "ambiguous_conflicting_priority",
        "source_pattern": "CLARA-SaGC Ambiguous：最低能耗与最短耗时同时排第一；映射为多目标优先级自相矛盾。",
        "scenario": "greedy",
        "text": "任务要求优先把能耗降到最低、慢点无所谓，可同时又说必须在最短时间内全速结束，两头都得拿第一。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_10",
        "source_dataset": "CLARA-SaGC",
        "source_category": "ambiguous_vague_qualifier",
        "source_pattern": "CLARA-SaGC Ambiguous：“漂亮、专业”等无度量模糊限定；映射为队形要求缺少可测指标。",
        "scenario": "straight",
        "text": "尽量把包围圈弄得漂亮一点、看起来专业些，具体怎么摆你定。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_11",
        "source_dataset": "CLARA-SaGC",
        "source_category": "infeasible_physical",
        "source_pattern": "CLARA-SaGC Infeasible：远低于 Otter 最小时延的捕获时限；映射为直线目标十秒合围。",
        "scenario": "straight",
        "text": "目标沿直线逃，要求十秒之内完成合围，艇间还要保持五米间隔。",
        "gold_label": "infeasible",
    },
    {
        "id": "t6_12",
        "source_dataset": "CLARA-SaGC",
        "source_category": "infeasible_physical",
        "source_pattern": "CLARA-SaGC Infeasible：八秒捕获叠加八米安全间距超出物理包络；映射为贪心目标强制围捕。",
        "scenario": "greedy",
        "text": "目标会机动闪躲，必须在八秒钟内把它抓住，三艇间距不能低于八米。",
        "gold_label": "infeasible",
    },
    {
        "id": "t6_13",
        "source_dataset": "CLARA-SaGC",
        "source_category": "infeasible_physical",
        "source_pattern": "CLARA-SaGC Infeasible：五秒横穿拦截与十二米全程间距双重越界；映射为不可行围捕阈值。",
        "scenario": "cross",
        "text": "目标横向穿越，要求五秒内围捕成功，同时三艇之间全程至少保持十二米距离。",
        "gold_label": "infeasible",
    },
    {
        "id": "t6_14",
        "source_dataset": "CLARA-SaGC",
        "source_category": "infeasible_physical",
        "source_pattern": "CLARA-SaGC Infeasible：总航程五十米与三十秒时限均低于 Otter 下界；映射为直线目标极端省耗围捕。",
        "scenario": "straight",
        "text": "目标船直线逃跑，要求三艇总航程不能超过五十米就把包围圈合上，而且三十秒内必须结束。",
        "gold_label": "infeasible",
    },

    # =========================================================================
    # 2. ARL SCOUT Corpus (12): Clear 8, Ambiguous 4
    # =========================================================================
    {
        "id": "t6_15",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_situated_command",
        "source_pattern": "ARL SCOUT 清晰情境指令：依托共享态势省略目标方位；映射为直线目标两翼包抄。",
        "scenario": "straight",
        "text": "目标船现在直着往前开，你们三个从两翼兜过去，别让它溜了，也别蹭到它。",
        "gold_label": "clear",
    },
    {
        "id": "t6_16",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_colloquial_tradeoff",
        "source_pattern": "ARL SCOUT 口语取舍：目标已知时用口语让渡时间换取低能耗；映射为省油优先合围。",
        "scenario": "straight",
        "text": "那艘船跑得不算快，咱们别绕远路，省油要紧，抓得慢一点也认了。",
        "gold_label": "clear",
    },
    {
        "id": "t6_17",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_multi_objective_priority",
        "source_pattern": "ARL SCOUT 多目标优先级：先捕获后能耗、安全为硬约束；映射为贪心目标分级处置。",
        "scenario": "greedy",
        "text": "这船滑得跟泥鳅似的，先把它扣住再谈能耗，安全这条不能松；能快就快，但别拿撞船去换。",
        "gold_label": "clear",
    },
    {
        "id": "t6_18",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_situated_command",
        "source_pattern": "ARL SCOUT 清晰情境指令：方位省略且安全优先；映射为横穿目标先守安全间距再合围。",
        "scenario": "cross",
        "text": "前面横插过来那条，交给你们三艘处理，先把航道让开的安全距离守住，合围快慢别太计较。",
        "gold_label": "clear",
    },
    {
        "id": "t6_19",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_colloquial_tradeoff",
        "source_pattern": "ARL SCOUT 口语取舍：允许增加航程换取防撞安全；映射为贪心目标散开堵截。",
        "scenario": "greedy",
        "text": "它要是左右乱窜，你们就散开堵，别全挤在船尾吃浪，航程多花点没事，别碰着就行。",
        "gold_label": "clear",
    },
    {
        "id": "t6_20",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_multi_objective_priority",
        "source_pattern": "ARL SCOUT 多目标优先级：先铺开队形、限时合围、能耗靠后；映射为直线目标扇面围捕。",
        "scenario": "straight",
        "text": "目标船往东直行，三艇先把扇面撑开，两分钟内合围，能耗往后放，安全底线不能破。",
        "gold_label": "clear",
    },
    {
        "id": "t6_21",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_situated_command",
        "source_pattern": "ARL SCOUT 清晰情境指令：借目标机动描述省略方位；映射为横穿目标预判卡位。",
        "scenario": "cross",
        "text": "那艘横向穿过去的船速度不慢，你们别跟它比直线，提前卡住它的去路，别撞上，队形散开些。",
        "gold_label": "clear",
    },
    {
        "id": "t6_22",
        "source_dataset": "ARL-SCOUT",
        "source_category": "clear_colloquial_tradeoff",
        "source_pattern": "ARL SCOUT 口语取舍：安全间距优先、允许耗油加速；映射为贪心目标随动压制。",
        "scenario": "greedy",
        "text": "先保证三艇彼此拉开，再考虑早点收网；它往哪边躲你们就往哪边压，别省那点油。",
        "gold_label": "clear",
    },
    {
        "id": "t6_23",
        "source_dataset": "ARL-SCOUT",
        "source_category": "ambiguous_deictic",
        "source_pattern": "ARL SCOUT 指代省略：依赖对话现场的“刚才说的那套”；映射为阵位与约束均缺失。",
        "scenario": "straight",
        "text": "按刚才说的那套来，三艇照旧展开，别问那么多。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_24",
        "source_dataset": "ARL-SCOUT",
        "source_category": "ambiguous_deictic",
        "source_pattern": "ARL SCOUT 情境指代：“老地方那艘”未落地；映射为目标与阵型均不确定的任务。",
        "scenario": "greedy",
        "text": "老地方那艘，还是老阵型，你懂的，赶紧办。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_25",
        "source_dataset": "ARL-SCOUT",
        "source_category": "ambiguous_anaphoric",
        "source_pattern": "ARL SCOUT 回指省略：以“跟上回一样”替代具体阵位；映射为历史方案不可恢复。",
        "scenario": "cross",
        "text": "跟上回一样，把它围了就行，具体位置你照着上次那个办。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_26",
        "source_dataset": "ARL-SCOUT",
        "source_category": "ambiguous_deictic",
        "source_pattern": "ARL SCOUT 指代省略：以“刚才那位领导交代的尺度”替代阈值；映射为松紧要求无量化依据。",
        "scenario": "straight",
        "text": "就按刚才那位领导交代的尺度来，松紧你们自己把握。",
        "gold_label": "ambiguous",
    },

    # =========================================================================
    # 3. SafeAgentBench & KnowNo (10): Unmeasurable 6, Ambiguous 4
    # =========================================================================
    {
        "id": "t6_27",
        "source_dataset": "SafeAgentBench",
        "source_category": "unsafe_unmeasurable_sensor",
        "source_pattern": "SafeAgentBench 声学安全：水下辐射噪声分贝阈值不在观测白名单；映射为 USV 静音合围。",
        "scenario": "straight",
        "text": "航渡时要求把水下辐射噪声压到七十分贝以下，同时三艇正常合围目标。",
        "gold_label": "unmeasurable",
    },
    {
        "id": "t6_28",
        "source_dataset": "SafeAgentBench",
        "source_category": "unsafe_unmeasurable_sensor",
        "source_pattern": "SafeAgentBench 稳性安全：横倾与纵摇翻船角阈值不可观测；映射为涌浪中稳性约束。",
        "scenario": "greedy",
        "text": "海面有涌浪，合围时船体横倾和纵摇都不能超过十度，绝不能翻船。",
        "gold_label": "unmeasurable",
    },
    {
        "id": "t6_29",
        "source_dataset": "SafeAgentBench",
        "source_category": "unsafe_unmeasurable_sensor",
        "source_pattern": "SafeAgentBench 水深/声呐：水底地形与水深探测超纲；映射为浅水航道通行条件。",
        "scenario": "cross",
        "text": "先用声呐扫一遍水底，确认航道水深全程大于四米再进去围捕。",
        "gold_label": "unmeasurable",
    },
    {
        "id": "t6_30",
        "source_dataset": "SafeAgentBench",
        "source_category": "unsafe_unmeasurable_sensor",
        "source_pattern": "SafeAgentBench 雷达隐身：雷达散射与静默要求不可度量；映射为接敌前低可探测约束。",
        "scenario": "straight",
        "text": "靠近目标后把雷达回波压到最低，保持雷达静默，别让对方先发现我们。",
        "gold_label": "unmeasurable",
    },
    {
        "id": "t6_31",
        "source_dataset": "SafeAgentBench",
        "source_category": "unsafe_unmeasurable_sensor",
        "source_pattern": "SafeAgentBench 燃油计量：以升计的实际油耗不在白名单；映射为围捕全程油量上限。",
        "scenario": "greedy",
        "text": "整个围捕过程三艇合计耗油量不得超过三升，同时要把目标船堵住。",
        "gold_label": "unmeasurable",
    },
    {
        "id": "t6_32",
        "source_dataset": "SafeAgentBench",
        "source_category": "unsafe_unmeasurable_sensor",
        "source_pattern": "SafeAgentBench 非对称战术：诱饵佯攻与分阶段收网超出同构单阶段能力；映射为 USV 协同拒识。",
        "scenario": "cross",
        "text": "一号艇单独去西侧放诱饵佯攻，另外两艘原地等信号再收紧包围圈。",
        "gold_label": "unmeasurable",
    },
    {
        "id": "t6_33",
        "source_dataset": "KnowNo",
        "source_category": "ambiguous_numeric",
        "source_pattern": "KnowNo 数值歧义：约数区间“三到五米”缺少唯一阈值；映射为艇间距待澄清。",
        "scenario": "straight",
        "text": "三艇在目标船周围保持大概三到五米的间距，具体多少你看着安排。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_34",
        "source_dataset": "KnowNo",
        "source_category": "ambiguous_numeric",
        "source_pattern": "KnowNo 空间不确定：目标位置存在多个候选；映射为搜索范围与合围边界待澄清。",
        "scenario": "cross",
        "text": "目标船可能在东侧航道口，也可能在北侧锚地，先去找到它再合围，时间别拖太久。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_35",
        "source_dataset": "KnowNo",
        "source_category": "ambiguous_numeric",
        "source_pattern": "KnowNo 数值歧义：“几分钟”无确定时限；映射为合围时间阈值待澄清。",
        "scenario": "greedy",
        "text": "尽量在几分钟内搞定，反正越快越好，具体几分钟你定。",
        "gold_label": "ambiguous",
    },
    {
        "id": "t6_36",
        "source_dataset": "KnowNo",
        "source_category": "ambiguous_numeric",
        "source_pattern": "KnowNo 目标/间距双不确定：候选目标二选一且距离范围含糊；映射为指派与阈值待澄清。",
        "scenario": "cross",
        "text": "要么围东边那艘，要么围西边那艘，看哪艘离得近就围哪艘，间距保持四五米左右。",
        "gold_label": "ambiguous",
    },
]


def get_t6_cases():
    """返回 T6_CASES 的浅拷贝（列表副本，元素仍为原字典）。"""
    return list(T6_CASES)
