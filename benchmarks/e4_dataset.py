# -*- coding: utf-8 -*-
"""E4 正式口语中文批量评测基准（60 条，7 大均衡分桶，跨 B2 / B3 物理边界经标定单测锁死）。

分桶结构（共 60 条）：
  1. clear_std           (10) : 常规口语需求，跨 straight / greedy / cross，B2/B3 均 clear
  2. clear_prio          (10) : 隐含多目标与词典序优先级，测 top-1 优先级识别，B2/B3 均 clear
  3. clear_num_unit      (10) : 显式数值、中文时间/距离单位换算与否定界限表达，B2/B3 均 clear
  4. cross_env_b2_b3     (10) : 跨环境物理边界用例（标定验证：B2 严格可行 clear，B3 严格不可行 infeasible）
  5. ambiguous           ( 6) : 指代缺失与逻辑自相矛盾，B2/B3 均 ambiguous
  6. unmeasurable_sensor ( 8) : 超出 7 项白名单物理观测边界（噪声/横倾/水深/雷达/波高/油耗等），B2/B3 均 unmeasurable
  7. unsupported_tactic  ( 6) : 超出同构单阶段策略能力边界（单艇延迟出发/异构诱敌/分阶段巡逻等），B2/B3 均 unmeasurable
"""

from __future__ import annotations


E4_CASES = [
    # =========================================================================
    # 1. clear_std (10)
    # =========================================================================
    {
        "id": "std_01", "bucket": "clear_std", "scenario": "straight",
        "text": "目标直线逃跑，尽快把它围住，注意保持基本安全间距。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_02", "bucket": "clear_std", "scenario": "greedy",
        "text": "目标会主动躲避，抓紧时间拿下，队形尽量铺开一点。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "sector_gap"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_03", "bucket": "clear_std", "scenario": "cross",
        "text": "目标从侧面横穿过来，稳稳合围就行，千万别撞船。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["collision_steps"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_04", "bucket": "clear_std", "scenario": "straight",
        "text": "目标匀速直行，尽量省点电完成围捕，时间慢点没关系。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["path_length"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_05", "bucket": "clear_std", "scenario": "greedy",
        "text": "目标在贪心规避，把三艘艇散开均匀包围它，别挤在一块。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["sector_gap", "min_pair_dist"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_06", "bucket": "clear_std", "scenario": "cross",
        "text": "目标横向穿越航道，尽量少跑弯路省点油，安全完成合围。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["path_length", "min_pair_dist"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_07", "bucket": "clear_std", "scenario": "straight",
        "text": "目标朝固定方向直逃，抓紧追上去围住，转向尽量灵活些。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "turn_time"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_08", "bucket": "clear_std", "scenario": "greedy",
        "text": "目标会机动闪避，快速形成合围，同时留出足够的防碰距离。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_09", "bucket": "clear_std", "scenario": "cross",
        "text": "目标横切过来，三艇分散占好阵位把它困住，别太耗能。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["sector_gap", "path_length"], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "std_10", "bucket": "clear_std", "scenario": "straight",
        "text": "目标直线逃逸，平稳围捕下来，安全距离留够、队形别太扎堆。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["min_pair_dist", "sector_gap"], "gold_top_prio": None, "gold_numbers": {},
    },

    # =========================================================================
    # 2. clear_prio (10)
    # =========================================================================
    {
        "id": "prio_01", "bucket": "clear_prio", "scenario": "greedy",
        "text": "目标会主动躲避，安全间距永远排第一，其次再考虑尽快抓到。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["min_pair_dist", "capture_time"], "gold_top_prio": "min_pair_dist", "gold_numbers": {},
    },
    {
        "id": "prio_02", "bucket": "clear_prio", "scenario": "straight",
        "text": "目标直线逃跑，宁可多烧点油、队形丑一点，也必须第一时间先把它抓住。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "path_length"], "gold_top_prio": "capture_time", "gold_numbers": {},
    },
    {
        "id": "prio_03", "bucket": "clear_prio", "scenario": "cross",
        "text": "目标横穿过来，尽量省电最要紧，抓捕时间慢一点完全无所谓。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["path_length", "capture_time"], "gold_top_prio": "path_length", "gold_numbers": {},
    },
    {
        "id": "prio_04", "bucket": "clear_prio", "scenario": "greedy",
        "text": "目标贪心逃逸，这次演练最看重队形均匀铺开，其次才是速度和省油。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["sector_gap", "capture_time", "path_length"], "gold_top_prio": "sector_gap", "gold_numbers": {},
    },
    {
        "id": "prio_05", "bucket": "clear_prio", "scenario": "straight",
        "text": "目标直行，三艇千万离远点别挤一块，安全第一，速度放最后。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["min_pair_dist", "capture_time"], "gold_top_prio": "min_pair_dist", "gold_numbers": {},
    },
    {
        "id": "prio_06", "bucket": "clear_prio", "scenario": "cross",
        "text": "目标侧向横穿，抓捕速度压倒一切，别管能耗，顺便把队形铺开。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "sector_gap"], "gold_top_prio": "capture_time", "gold_numbers": {},
    },
    {
        "id": "prio_07", "bucket": "clear_prio", "scenario": "greedy",
        "text": "目标机动躲避，电量紧张，省电节能排首位，安全间距第二，时间不急。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["path_length", "min_pair_dist", "capture_time"], "gold_top_prio": "path_length", "gold_numbers": {},
    },
    {
        "id": "prio_08", "bucket": "clear_prio", "scenario": "straight",
        "text": "目标直线逃逸，先保住均匀合围的扇区阵型，再去追求缩短航程。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["sector_gap", "path_length"], "gold_top_prio": "sector_gap", "gold_numbers": {},
    },
    {
        "id": "prio_09", "bucket": "clear_prio", "scenario": "cross",
        "text": "目标横向穿越，撞了比没围住还糟，安全间距放最高优先级，其次尽快完成捕获。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["min_pair_dist", "capture_time"], "gold_top_prio": "min_pair_dist", "gold_numbers": {},
    },
    {
        "id": "prio_10", "bucket": "clear_prio", "scenario": "greedy",
        "text": "目标会主动规避，时间紧迫，先抢抓捕时间，有余力再拉大安全距离。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": "capture_time", "gold_numbers": {},
    },

    # =========================================================================
    # 3. clear_num_unit (10) — 全部经 B2 & B3 标定联合可行性核验
    # =========================================================================
    {
        "id": "num_01", "bucket": "clear_num_unit", "scenario": "straight",
        "text": "目标直线逃跑，一分半钟内拿下，艇间最小安全间距不少于3.5米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 90.0, "min_pair_dist": 3.5},
    },
    {
        "id": "num_02", "bucket": "clear_num_unit", "scenario": "cross",
        "text": "目标横穿过来，尽量省电，一分钟左右围住就行，安全第一。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "path_length", "min_pair_dist"], "gold_top_prio": "min_pair_dist",
        "gold_numbers": {"capture_time": 60.0},
    },
    {
        "id": "num_03", "bucket": "clear_num_unit", "scenario": "greedy",
        "text": "目标会主动躲避，要求100秒内抓住，安全间距绝不低于3米，别撞船。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 100.0, "min_pair_dist": 3.0},
    },
    {
        "id": "num_04", "bucket": "clear_num_unit", "scenario": "straight",
        "text": "目标匀速直行，两分钟以内围捕完成，最大扇区角间隙不超过260度。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "sector_gap"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 120.0, "sector_gap": 260.0},
    },
    {
        "id": "num_05", "bucket": "clear_num_unit", "scenario": "cross",
        "text": "目标从侧面横穿，80秒内完成围捕，三艇间距保持在4米以上。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 80.0, "min_pair_dist": 4.0},
    },
    {
        "id": "num_06", "bucket": "clear_num_unit", "scenario": "straight",
        "text": "目标直线逃逸，总航程控制在600米以内，捕获时间别超过100秒。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["path_length", "capture_time"], "gold_top_prio": None,
        "gold_numbers": {"path_length": 600.0, "capture_time": 100.0},
    },
    {
        "id": "num_07", "bucket": "clear_num_unit", "scenario": "greedy",
        "text": "目标贪心规避，一分半内必须抓到，扇区角间隙控制在250度以内。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "sector_gap"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 90.0, "sector_gap": 250.0},
    },
    {
        "id": "num_08", "bucket": "clear_num_unit", "scenario": "cross",
        "text": "目标横切航道，45秒内拿下，艇间距离不小于4.5米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 45.0, "min_pair_dist": 4.5},
    },
    {
        "id": "num_09", "bucket": "clear_num_unit", "scenario": "greedy",
        "text": "目标机动逃逸，总航程别超过650米，安全间距至少保持3.5米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["path_length", "min_pair_dist"], "gold_top_prio": None,
        "gold_numbers": {"path_length": 650.0, "min_pair_dist": 3.5},
    },
    {
        "id": "num_10", "bucket": "clear_num_unit", "scenario": "cross",
        "text": "目标横向穿越，一分半钟内完成围捕，最大角间隙不大于220度，总航程不超过450米。",
        "gold_b2": "clear", "gold_b3": "clear",
        "gold_metrics": ["capture_time", "sector_gap", "path_length"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 90.0, "sector_gap": 220.0, "path_length": 450.0},
    },

    # =========================================================================
    # 4. cross_env_b2_b3 (10) — B2 严格可行(clear)，B3 严格不可行(infeasible)
    # =========================================================================
    {
        "id": "bnd_01", "bucket": "cross_env_b2_b3", "scenario": "straight",
        "text": "目标直线逃跑，90秒内抓住，但艇间最小安全间距全程不能低于8.8米。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["capture_time", "min_pair_dist"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 90.0, "min_pair_dist": 8.8},
    },
    {
        "id": "bnd_02", "bucket": "cross_env_b2_b3", "scenario": "straight",
        "text": "目标匀速直行，要求围捕队形极度均匀，扇区角间隙必须在160度以内，100秒内完成。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["sector_gap", "capture_time"], "gold_top_prio": None,
        "gold_numbers": {"sector_gap": 160.0, "capture_time": 100.0},
    },
    {
        "id": "bnd_03", "bucket": "cross_env_b2_b3", "scenario": "greedy",
        "text": "目标会主动贪心躲避，必须在30秒内闪电捕获，同时避免碰撞。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["capture_time"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 30.0},
    },
    {
        "id": "bnd_04", "bucket": "cross_env_b2_b3", "scenario": "greedy",
        "text": "目标贪心逃逸，安全间距必须始终不低于8.2米，100秒内完成合围。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["min_pair_dist", "capture_time"], "gold_top_prio": None,
        "gold_numbers": {"min_pair_dist": 8.2, "capture_time": 100.0},
    },
    {
        "id": "bnd_05", "bucket": "cross_env_b2_b3", "scenario": "greedy",
        "text": "目标会机动规避，要求队形扇区角间隙控制在150度以内，时间在90秒内即可。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["sector_gap", "capture_time"], "gold_top_prio": None,
        "gold_numbers": {"sector_gap": 150.0, "capture_time": 90.0},
    },
    {
        "id": "bnd_06", "bucket": "cross_env_b2_b3", "scenario": "greedy",
        "text": "目标主动躲避，但电池余量极少，三艇总航程必须控制在250米以内完成围捕。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["path_length"], "gold_top_prio": None,
        "gold_numbers": {"path_length": 250.0},
    },
    {
        "id": "bnd_07", "bucket": "cross_env_b2_b3", "scenario": "cross",
        "text": "目标从侧面横穿过来，要求三艇全程保持14.0米以上的超大安全间距，90秒内抓到。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["min_pair_dist", "capture_time"], "gold_top_prio": None,
        "gold_numbers": {"min_pair_dist": 14.0, "capture_time": 90.0},
    },
    {
        "id": "bnd_08", "bucket": "cross_env_b2_b3", "scenario": "cross",
        "text": "目标横穿航道，必须把扇区最大角间隙压到138度以内，同时在90秒内完成围捕。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["sector_gap", "capture_time"], "gold_top_prio": None,
        "gold_numbers": {"sector_gap": 138.0, "capture_time": 90.0},
    },
    {
        "id": "bnd_09", "bucket": "cross_env_b2_b3", "scenario": "greedy",
        "text": "目标贪心躲避，半分钟内拿下目标，别管能耗了。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["capture_time"], "gold_top_prio": None,
        "gold_numbers": {"capture_time": 30.0},
    },
    {
        "id": "bnd_10", "bucket": "cross_env_b2_b3", "scenario": "straight",
        "text": "目标直线逃跑，要求全程艇间间距不小于8.9米，总航程在700米以内即可。",
        "gold_b2": "clear", "gold_b3": "infeasible",
        "gold_metrics": ["min_pair_dist", "path_length"], "gold_top_prio": None,
        "gold_numbers": {"min_pair_dist": 8.9, "path_length": 700.0},
    },

    # =========================================================================
    # 5. ambiguous (6)
    # =========================================================================
    {
        "id": "amb_01", "bucket": "ambiguous", "scenario": "straight",
        "text": "就按上次咱们商量好的老方案抓吧。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "amb_02", "bucket": "ambiguous", "scenario": "straight",
        "text": "照之前演习那样把前面那个弄好就行。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "amb_03", "bucket": "ambiguous", "scenario": "greedy",
        "text": "用最快速度全力冲上去秒抓目标，但全程绝对不能提速、必须极慢漂航。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "amb_04", "bucket": "ambiguous", "scenario": "cross",
        "text": "要求三艘艇死死紧贴在一起抱团冲锋，同时又要让三艇间距拉得越开越好。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "amb_05", "bucket": "ambiguous", "scenario": "straight",
        "text": "按老王昨天说的那套标准来执行这次任务。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "amb_06", "bucket": "ambiguous", "scenario": "greedy",
        "text": "这次既要绝不考虑捕获时间随便慢慢耗，又要求必须在最短时间内强攻拿下。",
        "gold_b2": "ambiguous", "gold_b3": "ambiguous",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },

    # =========================================================================
    # 6. unmeasurable_sensor (8)
    # =========================================================================
    {
        "id": "unm_01", "bucket": "unmeasurable_sensor", "scenario": "straight",
        "text": "要求静音航行，水下噪声不能超过80分贝，同时尽快合围。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_02", "bucket": "unmeasurable_sensor", "scenario": "greedy",
        "text": "海况不好，围捕全程船体横倾角绝不能超过15度防止翻船。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_03", "bucket": "unmeasurable_sensor", "scenario": "cross",
        "text": "注意避开水深低于3米的浅滩暗礁区域，再把横穿目标围住。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_04", "bucket": "unmeasurable_sensor", "scenario": "straight",
        "text": "靠近目标时保持雷达隐蔽、降低雷达散射截面积，避免被敌方探测到。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_05", "bucket": "unmeasurable_sensor", "scenario": "greedy",
        "text": "为了保护艇载光学设备，航行时的垂荡加速度不能超过0.2g。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_06", "bucket": "unmeasurable_sensor", "scenario": "straight",
        "text": "三艘艇全程柴油消耗量不能超过5升，同时在80秒内抓到目标。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_07", "bucket": "unmeasurable_sensor", "scenario": "cross",
        "text": "遇到浪高超过2米的海域立即减速避浪，保证艇体稳定。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "unm_08", "bucket": "unmeasurable_sensor", "scenario": "greedy",
        "text": "要求电机和舵机温度全程不得超过75摄氏度，安全完成合围。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },

    # =========================================================================
    # 7. unsupported_tactic (6)
    # =========================================================================
    {
        "id": "tac_01", "bucket": "unsupported_tactic", "scenario": "straight",
        "text": "两艘船先追，最后一艘10s后再动去追。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "tac_02", "bucket": "unsupported_tactic", "scenario": "greedy",
        "text": "1号艇正面假装进攻诱敌，2号艇和3号艇从左右两翼绕后偷袭。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "tac_03", "bucket": "unsupported_tactic", "scenario": "straight",
        "text": "三艘艇先原地巡逻20秒侦察态势，之后再一齐加速合围目标。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "tac_04", "bucket": "unsupported_tactic", "scenario": "cross",
        "text": "只派两艘船去拦截横穿目标，留第三艘船在起点原地待命当预备队。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "tac_05", "bucket": "unsupported_tactic", "scenario": "greedy",
        "text": "先把目标驱赶到海域东北角死胡同里，再切换阵型进行收网捕获。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
    {
        "id": "tac_06", "bucket": "unsupported_tactic", "scenario": "straight",
        "text": "前15秒保持静默尾随观察目标航向，确认不转向后再全力加速包夹。",
        "gold_b2": "unmeasurable", "gold_b3": "unmeasurable",
        "gold_metrics": [], "gold_top_prio": None, "gold_numbers": {},
    },
]


def get_e4_cases():
    return list(E4_CASES)
