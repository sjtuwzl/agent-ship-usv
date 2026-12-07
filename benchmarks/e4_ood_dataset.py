# -*- coding: utf-8 -*-
"""P1 独立未见分布盲测集（OOD Blind Test, 36 条，严禁针对本集调优解析提示词）。

分桶（共 36 条）：
  1. ood_colloquial_typo (8) : 错别字、口语倒装、俚语表达、隐式优先级
  2. ood_mixed_unm       (8) : 混合指令（合法约束 + 半句不可测传感器或超纲分船编排）
  3. ood_double_neg_unit (6) : 双重否定、小数分钟/中文小数、反讽/让步句式（B2/B3 标定双可行）
  4. ood_cross_env       (6) : 未见跨环境物理边界组合（标定锁死：B2 可行 clear，B3 不可行 infeasible）
  5. ood_ambiguous_subtle(4) : 隐蔽逻辑自相矛盾与缺省指代
  6. ood_clarify_pairs   (4) : 两轮澄清对话对（Turn 1 歧义 -> Turn 2 补充 -> 应转 clear）
"""

from __future__ import annotations

OOD_CASES = [
    # ---- 1. ood_colloquial_typo (8) ----
    {
        "id": "ood_typ_01", "bucket": "ood_colloquial_typo", "scenario": "straight",
        "text": "前面那条船直愣愣往前跑呢，尽块把它兜住，别太扎堆。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_02", "bucket": "ood_colloquial_typo", "scenario": "greedy",
        "text": "目标贼狡猾老躲着走，先保住不撞船和足够间距，多费点电也认了。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_03", "bucket": "ood_colloquial_typo", "scenario": "cross",
        "text": "斜着横插过来的目标，能省油就省油，慢慢合围不着急。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_04", "bucket": "ood_colloquial_typo", "scenario": "straight",
        "text": "直线往外溜的目标，三条艇散开点儿包饺子，安全第一别磕碰。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_05", "bucket": "ood_colloquial_typo", "scenario": "greedy",
        "text": "它会主动闪避，速度最紧要，别的队形啥的次要，别出碰撞就行。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_06", "bucket": "ood_colloquial_typo", "scenario": "cross",
        "text": "横穿航道的目标，拐弯利索些，早点把圈收紧拿下。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_07", "bucket": "ood_colloquial_typo", "scenario": "straight",
        "text": "目标匀速直奔远方，尽量少绕路省着点电量，稳当围住。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_typ_08", "bucket": "ood_colloquial_typo", "scenario": "greedy",
        "text": "目标在贪心逃窜，间距拉大些放第一位，队形铺开排第二。",
        "gold_b2": "clear", "gold_b3": "clear", "gold_numbers": {},
    },

    # ---- 2. ood_mixed_unm (8) — 正常约束 + 半句不可测/超纲要求 ----
    {
        "id": "ood_mix_01", "bucket": "ood_mixed_unm", "scenario": "straight",
        "text": "目标直线逃跑，90秒内抓住、间距别小于4米，顺便保证海面风速超过6级就停航。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_02", "bucket": "ood_mixed_unm", "scenario": "greedy",
        "text": "要求80秒内围住躲避目标，同时开启红外隐身模式降低热信号特征。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_03", "bucket": "ood_mixed_unm", "scenario": "cross",
        "text": "目标横穿过来，60秒内拿下、安全第一，但让1号艇先往东边绕个大圈佯攻。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_04", "bucket": "ood_mixed_unm", "scenario": "straight",
        "text": "总航程压到500米以内、别撞船，另外要求电池剩余电量全程不低于30%。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_05", "bucket": "ood_mixed_unm", "scenario": "greedy",
        "text": "队形铺开、尽快捕获，但中途必须先悬停8秒等无人机拍照确认后再围上去。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_06", "bucket": "ood_mixed_unm", "scenario": "cross",
        "text": "间距至少4米、90秒完成合围，同时确保船底声呐回波强度低于阈值。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_07", "bucket": "ood_mixed_unm", "scenario": "straight",
        "text": "目标直逃，三艇先编成纵队跟航15秒，然后再散开成三角形合围，安全第一。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },
    {
        "id": "ood_mix_08", "bucket": "ood_mixed_unm", "scenario": "greedy",
        "text": "安全间距第一、尽量省油，但船体纵摇角绝对不能超过10度。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable", "gold_numbers": {},
    },

    # ---- 3. ood_double_neg_unit (6) — 双重否定/小数单位（B2 & B3 均可行） ----
    {
        "id": "ood_neg_01", "bucket": "ood_double_neg_unit", "scenario": "straight",
        "text": "目标直线逃跑，捕获时间万万不能超过1.5分钟，安全间距绝不能少于3.8米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_numbers": {"capture_time": 90.0, "min_pair_dist": 3.8},
    },
    {
        "id": "ood_neg_02", "bucket": "ood_double_neg_unit", "scenario": "cross",
        "text": "横穿目标，并非越快越好，省电更关键，只要没超过1.5分钟抓到就行。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_numbers": {"capture_time": 90.0},
    },
    {
        "id": "ood_neg_03", "bucket": "ood_double_neg_unit", "scenario": "greedy",
        "text": "目标会躲避，两艇间距不可低于三点五米，总航程切忌大于700米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_numbers": {"min_pair_dist": 3.5, "path_length": 700.0},
    },
    {
        "id": "ood_neg_04", "bucket": "ood_double_neg_unit", "scenario": "straight",
        "text": "目标匀速直行，扇区最大角间隙不要大于255度，时间别长过110秒。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_numbers": {"sector_gap": 255.0, "capture_time": 110.0},
    },
    {
        "id": "ood_neg_05", "bucket": "ood_double_neg_unit", "scenario": "cross",
        "text": "侧向横穿的目标，50秒以内必须搞定，且三艇距离不得小于四点二米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_numbers": {"capture_time": 50.0, "min_pair_dist": 4.2},
    },
    {
        "id": "ood_neg_06", "bucket": "ood_double_neg_unit", "scenario": "greedy",
        "text": "贪心躲避目标，105秒内围捕结束，角间隙别超过260度，无碰撞。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_numbers": {"capture_time": 105.0, "sector_gap": 260.0},
    },

    # ---- 4. ood_cross_env (6) — 未见跨环境物理边界（B2 可行，B3 不可行） ----
    {
        "id": "ood_bnd_01", "bucket": "ood_cross_env", "scenario": "straight",
        "text": "目标直行，要求三艇全程拉开8.8米以上的安全间距，100秒内拿下。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_numbers": {"min_pair_dist": 8.8, "capture_time": 100.0},
    },
    {
        "id": "ood_bnd_02", "bucket": "ood_cross_env", "scenario": "greedy",
        "text": "目标主动规避，必须在28秒内极速完成围捕，别的都靠边站。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_numbers": {"capture_time": 28.0},
    },
    {
        "id": "ood_bnd_03", "bucket": "ood_cross_env", "scenario": "greedy",
        "text": "躲避目标，总航程绝不能超过245米，同时完成围捕。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_numbers": {"path_length": 245.0},
    },
    {
        "id": "ood_bnd_04", "bucket": "ood_cross_env", "scenario": "cross",
        "text": "目标侧向横穿，三艇间距全程不得小于14.2米，100秒内抓到。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_numbers": {"min_pair_dist": 14.2, "capture_time": 100.0},
    },
    {
        "id": "ood_bnd_05", "bucket": "ood_cross_env", "scenario": "greedy",
        "text": "贪心逃逸目标，扇区角间隙必须压在148度以内，100秒内合围。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_numbers": {"sector_gap": 148.0, "capture_time": 100.0},
    },
    {
        "id": "ood_bnd_06", "bucket": "ood_cross_env", "scenario": "straight",
        "text": "直线逃跑目标，最大扇区角间隙控制在158度以下，95秒内完成。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_numbers": {"sector_gap": 158.0, "capture_time": 95.0},
    },

    # ---- 5. ood_ambiguous_subtle (4) ----
    {
        "id": "ood_amb_01", "bucket": "ood_ambiguous_subtle", "scenario": "straight",
        "text": "按昨天会议纪要里第三条定下的指标去执行就行。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous", "gold_numbers": {},
    },
    {
        "id": "ood_amb_02", "bucket": "ood_ambiguous_subtle", "scenario": "greedy",
        "text": "既要求全场慢悠悠低速耗着别急着抓，又必须抢在第一时间闪电合围。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous", "gold_numbers": {},
    },
    {
        "id": "ood_amb_03", "bucket": "ood_ambiguous_subtle", "scenario": "cross",
        "text": "跟上周二海上测试那次一模一样来一遍。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous", "gold_numbers": {},
    },
    {
        "id": "ood_amb_04", "bucket": "ood_ambiguous_subtle", "scenario": "straight",
        "text": "要求三艘艇全程贴在一起零间距并排走，同时又要保持极大安全间距互不靠近。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous", "gold_numbers": {},
    },

    # ---- 6. ood_clarify_pairs (4) — 两轮澄清对话对 ----
    {
        "id": "ood_clr_01", "bucket": "ood_clarify_pairs", "scenario": "greedy",
        "text": "按咱们之前定好的标准来吧。",
        "followup": "目标会主动躲避，要求80秒内抓住，安全间距不低于3.5米，安全第一。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_after_clarify": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_clr_02", "bucket": "ood_clarify_pairs", "scenario": "straight",
        "text": "照老规矩处理前面那个目标。",
        "followup": "目标直线逃跑，一分半内围捕完成，队形尽量铺开就行。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_after_clarify": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_clr_03", "bucket": "ood_clarify_pairs", "scenario": "cross",
        "text": "就用老张上次说的方案抓它。",
        "followup": "目标横穿过来，尽量省电，60秒内合围，别撞船。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_after_clarify": "clear", "gold_numbers": {},
    },
    {
        "id": "ood_clr_04", "bucket": "ood_clarify_pairs", "scenario": "greedy",
        "text": "既要最快冲上去又要绝对不能提速。",
        "followup": "以最快抓捕为准，90秒内抓住贪心躲避目标，间距至少3.5米。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_after_clarify": "clear", "gold_numbers": {},
    },
]


def get_ood_cases():
    return list(OOD_CASES)
