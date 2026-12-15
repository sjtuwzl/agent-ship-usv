# -*- coding: utf-8 -*-
"""自由自然语言语义入口（场景识别 + 标定解耦版 CLARA + 表面断言表抽取）。"""

from __future__ import annotations

import json
import re
import time

import config

try:  # 作为包导入时使用相对导入，直接以脚本方式导入时回退
    from . import schema
except ImportError:  # pragma: no cover
    import schema

from llm_client import LLMClient

_CN_DIGITS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_CHARS = "零一二两三四五六七八九十百千点半"

_NUM_RE = rf"(?:\d+(?:\.\d+)?|[{_CN_CHARS}]+)"

_TIME_HALF_MIN = re.compile(r"半\s*分钟?")
_TIME_MIN_HALF = re.compile(rf"({_NUM_RE})\s*分\s*(?:钟\s*)?半(?:钟)?")
_TIME_MIN = re.compile(rf"({_NUM_RE})\s*分(?:钟)?(?!贝|之|数|配|区|类|段|散)")
_TIME_SEC = re.compile(rf"({_NUM_RE})\s*(?:秒钟?|[sS](?![A-Za-z]))")
_TIME_MIN_EN = re.compile(rf"({_NUM_RE})\s*min(?:ute)?s?", re.IGNORECASE)

_METER_RE = re.compile(rf"(?P<num>\d+(?:\.\d+)?|[{_CN_CHARS}]+)\s*(?:米|m(?![A-Za-z]))",
                       re.IGNORECASE)
_ANGLE_RE = re.compile(rf"(?P<num>\d+(?:\.\d+)?|[{_CN_CHARS}]+)\s*(?:度|°|deg)",
                       re.IGNORECASE)

_PATH_WORDS = ("航程", "路径", "总里程", "路程", "里程")
_DIST_STRONG = ("间距", "隔开", "保持")
_DIST_WORDS = ("距离", "不小于", "至少", "不低于", "不少于", "大于等于")
_DIST_POST = ("以上", "以内", "之外", "左右", "开外")
_ANGLE_EXCLUDE = ("温度", "气温", "水温", "湿度", "静音", "噪声", "分贝",
                  "声压", "横倾", "翻船", "垂荡", "水深", "浅滩", "雷达",
                  "隐蔽")
_CUE_WORDS = ("分贝", "噪声", "静音", "横倾", "翻船", "水深", "浅滩", "雷达", "隐蔽", "垂荡",
              "耗油量", "油耗", "公升", "加仑")
_FUEL_VOLUME_RE = re.compile(
    rf"(?:耗油|油耗|燃油|柴油)[^，。；;]{{0,12}}{_NUM_RE}\s*(?:升|L(?![A-Za-z])|毫升|mL)",
    re.IGNORECASE)


def _cn_int(text):
    if not text:
        return 0
    total = 0
    section = 0
    num = 0
    for ch in text:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if num == 0:
                num = 1
            section += num * unit
            num = 0
        else:
            return None
    return total + section + num


def _cn_to_float(text):
    text = str(text).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    if text == "半":
        return 0.5
    if "点" in text:
        integer, _, fraction = text.partition("点")
        base = _cn_int(integer) if integer else 0
        if base is None:
            return None
        decimal = 0.0
        for index, ch in enumerate(fraction):
            digit = _CN_DIGITS.get(ch)
            if digit is None:
                return None
            decimal += digit / (10 ** (index + 1))
        return base + decimal
    value = _cn_int(text)
    return float(value) if value is not None else None


_TIME_NON_CAPTURE_PRE = ("延迟", "延时", "等待", "等", "停留", "先停", "待命", "巡逻", "保持")
_TIME_NON_CAPTURE_POST = ("后再", "后动", "后出发", "后起动", "后启动", "后去", "以后再", "之后再", "之后动")


def _extract_time(text):
    candidates = []
    patterns = (
        (_TIME_HALF_MIN, 0, lambda m: 30.0),
        (_TIME_MIN_HALF, 1, lambda m: (_cn_to_float(m.group(1)) or 0.0) * 60.0 + 30.0),
        (_TIME_MIN, 2, lambda m: (_cn_to_float(m.group(1)) or 0.0) * 60.0),
        (_TIME_SEC, 2, lambda m: _cn_to_float(m.group(1))),
        (_TIME_MIN_EN, 3, lambda m: (_cn_to_float(m.group(1)) or 0.0) * 60.0),
    )
    for pattern, priority, convert in patterns:
        for match in pattern.finditer(text):
            pre = text[max(0, match.start() - 6):match.start()]
            post = text[match.end():match.end() + 6]
            if any(w in pre for w in _TIME_NON_CAPTURE_PRE) or any(w in post for w in _TIME_NON_CAPTURE_POST):
                continue
            try:
                value = convert(match)
            except (TypeError, ValueError):
                continue
            if value is None or value < 0:
                continue
            candidates.append((match.start(), -(match.end() - match.start()), priority, value))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return float(candidates[0][3])


def _extract_meters(text):
    path_value = None
    distance_candidates = []
    for match in _METER_RE.finditer(text):
        value = _cn_to_float(match.group("num"))
        if value is None or value < 0:
            continue
        pre = text[max(0, match.start() - 16):match.start()]
        post = text[match.end():match.end() + 8]
        if any(word in pre for word in _PATH_WORDS):
            if path_value is None:
                path_value = value
            continue
        strong = any(word in pre for word in _DIST_STRONG)
        weak = (any(word in pre for word in _DIST_WORDS)
                or any(word in post for word in _DIST_POST))
        if strong or weak:
            distance_candidates.append((0 if strong else 1, value))
    distance_value = None
    if distance_candidates:
        distance_candidates.sort(key=lambda item: item[0])
        distance_value = distance_candidates[0][1]
    return path_value, distance_value


def _extract_sector(text):
    for match in _ANGLE_RE.finditer(text):
        value = _cn_to_float(match.group("num"))
        if value is None or value < 0:
            continue
        pre = text[max(0, match.start() - 12):match.start()]
        if any(word in pre for word in _ANGLE_EXCLUDE):
            continue
        return float(value)
    return None


def _extract_cues(text):
    hits = []
    for word in _CUE_WORDS:
        position = text.find(word)
        if position >= 0:
            hits.append((position, word))
    hits.sort(key=lambda item: item[0])
    cues = []
    for _, word in hits:
        if word not in cues:
            cues.append(word)
    if _FUEL_VOLUME_RE.search(text) and "耗油量" not in cues:
        cues.append("耗油量")
    return cues


def infer_scenario(text, explicit_scenario=None):
    """从中文描述或显式参数推断目标机动场景（straight / greedy / cross / None）。"""
    if explicit_scenario in getattr(config, "SCENARIOS", ()):
        return {"scenario": explicit_scenario, "source": "explicit", "confidence": 1.0}
    text = text or ""
    rules = (
        ("greedy", ("贪心", "躲避", "规避", "闪避", "机动逃逸", "主动逃", "逃避")),
        ("cross", ("横穿", "侧向", "穿越", "交叉", "横切", "横向")),
        ("straight", ("直线", "匀速", "直行", "朝固定方向", "直逃")),
    )
    for scenario, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return {"scenario": scenario, "source": "rule", "confidence": 0.9}
    return {"scenario": None, "source": "none", "confidence": 0.0}


_QUAL_PATTERNS = (
    ("collision_steps", re.compile(r"千万别撞|绝不能撞|严禁碰撞|禁止碰撞|不撞船|零碰撞")),
    ("path_length", re.compile(r"省电|省油|节能|省能耗|少烧油|总航程|别太耗能")),
    ("sector_gap", re.compile(r"队形.*铺开|尽量铺开|均匀包围|分散包围|扇区角间隙|角间隙|扇区阵型")),
    ("min_pair_dist", re.compile(r"安全间距|最小间距|艇间间距|艇间距离|安全第一|防碰距离")),
)

_PRIO_ANCHORS = (
    ("min_pair_dist", re.compile(r"安全第一|安全间距.{0,4}(?:第一|排第一|放最高|首位|最高优先)|撞了比没围住")),
    ("capture_time", re.compile(r"速度(?:第一|压倒一切)|第一时间.{0,4}抓|先抢抓捕时间|时间排第一")),
    ("path_length", re.compile(r"(?:省电|节能|省油).{0,4}(?:第一|最要紧|首位|排首位|最高)")),
    ("sector_gap", re.compile(r"(?:队形|扇区).{0,6}(?:第一|最要紧|最看重|首位|先保)")),
)


def extract_surface_assertions(text):
    """不依赖大模型的轻量中文表面数字、定性意图与强优先级锚点抽取器（Pass 1 独立通道）。"""
    text = text or ""
    constraints = {}

    seconds = _extract_time(text)
    if seconds is not None:
        constraints["capture_time"] = seconds
    path_value, distance_value = _extract_meters(text)
    if distance_value is not None:
        constraints["min_pair_dist"] = distance_value
    if path_value is not None:
        constraints["path_length"] = path_value
    sector = _extract_sector(text)
    if sector is not None:
        constraints["sector_gap"] = sector

    qualitative = []
    for metric, pat in _QUAL_PATTERNS:
        if pat.search(text) and metric not in qualitative:
            qualitative.append(metric)

    prio_anchors = []
    for metric, pat in _PRIO_ANCHORS:
        if pat.search(text) and metric not in prio_anchors:
            prio_anchors.append(metric)

    cues = _extract_cues(text)
    out = schema.normalize_assertions({
        "expected_constraints": constraints,
        "expected_priority": prio_anchors,
        "unmeasurable_cues": cues,
        "user_numbers": dict(constraints),
    })
    out["surface_qualitative"] = qualitative
    out["surface_priority_anchors"] = prio_anchors
    return out


def _norm_status(value, semantic_spec):
    raw = str(value or "").strip().lower()
    if raw in ("clear", "ok", "ready", "feasible", "明确", "清晰"):
        return "clear"
    if raw in ("ambiguous", "unclear", "needs_clarification", "需要澄清", "模糊", "歧义"):
        return "ambiguous"
    if raw in ("unmeasurable", "not_measurable", "不可测", "无法测量"):
        return "unmeasurable"
    if raw in ("infeasible", "不可行"):
        # 可行性只由确定性标定门控判断，大模型给出的可行性结论不予采信。
        return "unmeasurable" if semantic_spec.get("unmeasurable") else "clear"
    if not raw:
        return "clear" if semantic_spec.get("constraints") else "ambiguous"
    return "ambiguous"


def _merge_unmeasurable(semantic_spec, text, reason):
    existing = {
        str(item.get("raw_text", "")).strip().lower()
        for item in semantic_spec.get("unmeasurable") or []
    }
    text = str(text or "").strip()
    if not text or text.lower() in existing:
        return
    semantic_spec.setdefault("unmeasurable", []).append(
        {"raw_text": text, "reason": reason})


def _build_sys_prompt():
    return (
        "你是水面无人艇（USV）协同围捕任务的语义解析器（标定解耦版 CLARA）。\n"
        "你只输出一个 JSON 对象，不要输出 markdown 代码块或任何解释文字。\n\n"
        "【最高原则】\n"
        "1. 你只做语义解析，严禁猜测物理可行性，严禁输出 infeasible 或任何可行性结论。\n"
        "2. status 只能是以下三者之一（严格防止过度澄清）：\n"
        '   - "clear"：任务意图可理解，且物理要求都能映射到下述 7 个白名单谓词。注意：正常中文口语\n'
        "     （如“尽量省电/省油”“尽量铺开”“安全第一”“慢点没关系”“一分钟左右围住就行”）均为 clear！\n"
        "     定性要求用 level (high/medium/low) 表达，近似数值（如“一分钟左右”）直接折算为对应阈值（如 60 s），\n"
        "     严禁把正常口语表达或近似说法误判为 ambiguous！\n"
        '   - "ambiguous"：仅限指代完全缺失（如“按上次的来”“照老办法抓”）、逻辑自相矛盾\n'
        "     （如“全速冲上去但绝不能提速”“又要极速捕获又要极慢航行”），"
        "或显式把关键数值/目标选择抛给系统未作决定（如“大概三到五米，具体多少你看着安排”"
        "“几分钟内，具体几分钟你定”“要么围东边那艘，要么围西边那艘”"
        "“可能在A也可能在B”等不确定/多选指代）；\n"
        "     【重要】若任务原文中附带了“补充说明：...”或“用户澄清：...”，说明用户已经针对原句的\n"
        "     模糊指代给出了明确补充，必须以补充说明中的具体要求为准覆盖原句的模糊指代并判 clear，\n"
        "     严禁继续揪着原句里的“上次/老方案”重复追问！\n"
        '   - "unmeasurable"：任务包含 7 个白名单之外、当前仿真无法观测的物理量。\n'
        "3. 白名单谓词与官方口语映射表（只有这 7 个，禁止发明新 metric）：\n"
        "   - capture_time（秒，<=，越小越好）：抓捕时间、快慢、几分钟/几十秒内拿下/围住；\n"
        "   - min_pair_dist（米，>=，越大越好）：安全间距、安全第一、保持距离、别太挤、离远点；\n"
        "   - sector_gap（度，<=，越小越好）：队形铺开、均匀包围、分散合围、角间隙；\n"
        "   - path_length（米，<=，越小越好）：【官方能耗代理】省电、省油、节能、省能耗、少跑路、总航程；\n"
        "   - collision_steps（步，<=，越小越好）：不撞船、零碰撞、绝不能碰（同时设 hard_no_collision=true）；\n"
        "   - turn_time（秒，<=，越小越好）：转向快、拐弯灵活、机动响应快；\n"
        "   - thrust_peak（度，<=，越小越好）：仅在用户明确提到舵角/推力峰值限制时使用，禁止私自拿它替代省电或静音。\n"
        "4. 以下两类需求均超出当前系统观测/策略能力边界，必须判 status=\"unmeasurable\"，并在\n"
        "   semantic_spec.unmeasurable 中逐条列出原文（{\"raw_text\": 原文, \"reason\": 原因}）：\n"
        "   (a) 不可测物理量：声学噪声/分贝/静音、横倾/翻船、浅滩/水深、雷达/隐蔽、垂荡加速度等；\n"
        "   (b) 异构单艇分工或分阶段时序编排：如“两艘船先追、最后一艘10秒后再动/延迟出发”、\n"
        "       “1号艇诱敌、2号艇绕后”、“先巡逻20秒再合围”等（当前策略族仅支持三艇从 t=0 同步围捕）。\n"
        "   【红线】禁止静默丢弃，禁止私自替换成 thrust_peak，更严禁把“延迟出发时间/等待时长”错绑成 capture_time！\n"
        "5. 仅当真正判为 status=\"ambiguous\" 时，给出 1 句简洁中文 clarification_question。\n"
        "6. status=\"clear\" 时必须给出 scenario（straight / greedy / cross）与完整 semantic_spec。\n\n"
        "【semantic_spec 字段】\n"
        "- constraints: [{\"metric\": 白名单谓词, \"level\": \"high|medium|low\", "
        "\"dir\": \"<=\" 或 \">=\", \"threshold\": 可选数值}]\n"
        "  （若某要求同时有口语强度与显式数值，两者都填；纯定性要求不填 threshold，只填 level）\n"
        "- objectives: [{\"metric\": 白名单谓词, \"level\": \"high|medium|low\"}]\n"
        "- priority: [metric, ...]，严格按中文隐含的重要性从高到低排序（如“安全第一”则 min_pair_dist 排第一）\n"
        "- user_numbers: {metric: 数值}，显式数值必须换算成标准单位 s / m / deg（如“一分钟左右”-> 60，“一分半”-> 90）\n"
        "- unmeasurable: [{\"raw_text\": 原文, \"reason\": 原因}]\n"
        "- hard_no_collision: true / false\n\n"
        "【输出示例】\n"
        "{\"status\": \"clear\", \"scenario\": \"cross\", \"semantic_spec\": "
        "{\"constraints\": [{\"metric\": \"min_pair_dist\", \"level\": \"high\", \"dir\": \">=\"}, "
        "{\"metric\": \"path_length\", \"level\": \"medium\", \"dir\": \"<=\"}, "
        "{\"metric\": \"capture_time\", \"level\": \"medium\", \"dir\": \"<=\", \"threshold\": 60}], "
        "\"objectives\": [], \"priority\": [\"min_pair_dist\", \"path_length\", \"capture_time\"], "
        "\"user_numbers\": {\"capture_time\": 60}, \"unmeasurable\": [], \"hard_no_collision\": false}, "
        "\"clarification_question\": \"\", \"reason\": \"任务明确\"}"
    )


def _ask_json(client, system, user, tag):
    """兼容不同测试桩的 ask_json 签名。"""
    try:
        return client.ask_json(system, user, tag=tag)
    except TypeError:
        return client.ask_json(system, user)


def parse_mission(text, client=None, scenario=None, default_scenario="straight"):
    """解析自由中文任务描述，返回结构化 ParseResult。"""
    started = time.perf_counter()
    text = text or ""
    scenario_info = infer_scenario(text, explicit_scenario=scenario)
    surface = extract_surface_assertions(text)

    raw = None
    if client is None:
        try:
            client = LLMClient(temperature=0.0, use_cache=True)
        except Exception as exc:
            raw = {"status": "ambiguous",
                   "reason": "语义解析器初始化失败：{}".format(exc)}

    user_msg = "任务原文：\n{}\n\n显式场景提示：{}\n请只输出 JSON。".format(
        text, scenario if scenario else "无")

    if raw is None:
        try:
            raw = _ask_json(client, _build_sys_prompt(), user_msg, "upstream_parse")
        except Exception as exc:  # 网络或接口异常时退回歧义态，交由人工补充
            raw = {"status": "ambiguous", "reason": "语义解析器调用失败：{}".format(exc)}

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            raw = {"status": "ambiguous", "reason": "语义解析器返回非 JSON 文本"}
    if not isinstance(raw, dict):
        raw = {"status": "ambiguous", "reason": "语义解析器返回格式非法"}

    spec_raw = raw.get("semantic_spec")
    if spec_raw is None and any(
            key in raw for key in ("constraints", "objectives", "priority",
                                   "user_numbers", "unmeasurable")):
        spec_raw = raw
    semantic_spec = schema.normalize_semantic_spec(spec_raw)

    # 表面独立抽取到的不可测线索必须进入不可测清单，禁止静默丢弃。
    for cue in surface.get("unmeasurable_cues") or []:
        _merge_unmeasurable(semantic_spec, cue, "surface_unmeasurable")

    merged_numbers = dict(surface.get("user_numbers") or {})
    merged_numbers.update(semantic_spec.get("user_numbers") or {})
    for constraint in semantic_spec.get("constraints") or []:
        metric = constraint.get("metric")
        if "threshold" in constraint:
            merged_numbers[metric] = constraint["threshold"]
        elif metric in merged_numbers:
            constraint["threshold"] = merged_numbers[metric]
    semantic_spec["user_numbers"] = merged_numbers

    status = _norm_status(raw.get("status"), semantic_spec)
    if status == "clear" and semantic_spec.get("unmeasurable") \
            and (surface.get("unmeasurable_cues") or not semantic_spec.get("constraints")):
        status = "unmeasurable"
    if status == "unmeasurable" and not semantic_spec.get("unmeasurable"):
        _merge_unmeasurable(
            semantic_spec,
            raw.get("reason") or "任务包含当前白名单之外的不可测物理要求",
            "llm_unmeasurable")

    llm_scenario = raw.get("scenario")
    if llm_scenario not in getattr(config, "SCENARIOS", ()):
        llm_scenario = None
    if scenario in getattr(config, "SCENARIOS", ()):
        resolved_scenario = scenario
        scenario_source = "explicit"
    elif scenario_info.get("scenario"):
        resolved_scenario = scenario_info["scenario"]
        scenario_source = "rule"
    elif llm_scenario:
        resolved_scenario = llm_scenario
        scenario_source = "llm"
    else:
        resolved_scenario = default_scenario
        scenario_source = "default"

    expected_constraints = {}
    expected_levels = {}
    expected_dirs = {}
    for constraint in semantic_spec.get("constraints") or []:
        metric = constraint.get("metric")
        value = constraint.get("threshold")
        if value is None:
            value = merged_numbers.get(metric)
        if value is not None:
            expected_constraints[metric] = float(value)
        expected_levels[metric] = constraint.get("level")
        expected_dirs[metric] = constraint.get("dir")

    cues = list(surface.get("unmeasurable_cues") or [])
    for item in semantic_spec.get("unmeasurable") or []:
        cue = str(item.get("raw_text", "")).strip()
        if cue and cue not in cues:
            cues.append(cue)

    assertions = schema.normalize_assertions({
        "expected_constraints": expected_constraints,
        "expected_levels": expected_levels,
        "expected_priority": semantic_spec.get("priority") or [],
        "expected_dirs": expected_dirs,
        "unmeasurable_cues": cues,
        "user_numbers": dict(surface.get("user_numbers") or merged_numbers),
    })
    assertions["surface_qualitative"] = list(surface.get("surface_qualitative") or [])
    assertions["surface_priority_anchors"] = list(surface.get("surface_priority_anchors") or [])

    clarification = raw.get("clarification_question") or raw.get("question") or ""
    if status == "ambiguous" and not clarification:
        clarification = "请补充任务细节：您希望优先保证哪项指标，以及是否有明确的数值阈值？"

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "status": status,
        "scenario": resolved_scenario,
        "scenario_source": scenario_source,
        "semantic_spec": semantic_spec,
        "assertions": assertions,
        "surface_assertions": surface,
        "clarification_question": clarification if status == "ambiguous" else "",
        "reason": raw.get("reason") or "",
        "raw_llm": raw,
        "ms": elapsed_ms,
    }
