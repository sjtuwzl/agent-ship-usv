# -*- coding: utf-8 -*-
"""自定义地图端到端战术规划管线（决策 3A + 4A + 5A）。

3A：纯确定性正则 + 地理方位解析（零 LLM 成本、毫秒级、零幻觉），再把干净文本
    送入 ``upstream.parser``，并对“多目标编组句被上游误判为不可测”做定向兜底。
4A：``micro_calibrate_map`` 在当前地图/编组上对 4 类策略各做 LHS rollout，实时构造
    与 ``downstream.calibrate`` 100% 兼容的 ``calib`` 档案（场景名 "custom"）。
5A：静态门控 + Tier-1 证伪 + 分组解耦 BO + 全图联合闭环验证 + 前端可播 replay。
"""
import copy
import math
import re
import time

import numpy as np

import config

from downstream import calibrate as calib_mod
from downstream import solver as solver_mod
from downstream import spec_eval, strategies
from downstream.sim_core.model import wrap_pi
from upstream import grounding_gate, parser, schema, verifier

from . import allocator, sim_multi
from .map_spec import normalize_map_spec

_STRATEGIES = ("apf", "sector_lock", "intercept", "wide_spread")
_PREDICATES = tuple(config.PREDICATE_CATALOG.keys())
_UM_WORDS = ("分贝", "噪声", "噪音", "静音", "声压", "红外", "隐身", "隐蔽", "雷达",
             "横倾", "翻船", "水深", "浅滩", "垂荡", "电池", "无人机", "电磁",
             "磁场", "热信号", "尾迹")
_AMBIG_RE = re.compile(
    r"(?:按|照|依照).{0,6}?(?:上次|老|之前|原来|旧|先前)|老方案|老办法|老规矩|"
    r"照旧|你看着办|随便你|都行")
_ORDER_LEAD = r"(?:先|首先|优先|第一|然后|再|接着|最后|其次)"
_ORDER_RE = re.compile(
    _ORDER_LEAD + r"\s*(?:去|抓|追|围捕|合围|围|拦截|截击|对付|解决|拿下|控制|攻击|打)?"
    r"\s*(?:目标|target|那艘|这艘|该)?\s*(?:T|t)?\s*(\d+)"
    r"(?!\s*(?:号|号艇|号船))")
_DIR_WORDS = ("东北", "东南", "西北", "西南", "东边", "东面", "东侧", "西边", "西面",
              "西侧", "北边", "北面", "北侧", "南边", "南面", "南侧", "东", "西",
              "北", "南", "最近", "最远", "最快", "最慢")
_DIR_RE = re.compile(
    _ORDER_LEAD + r"\s*(?:去|抓|追|围捕|合围|围|拦截|对付|解决|拿下|控制|攻击|打)?"
    r"\s*(?:目标|那艘|这艘|该)?\s*(" + "|".join(_DIR_WORDS) + r")")
_HINT_KEYWORDS = (
    ("wide_spread", ("宽阵面", "宽阵", "铺开", "展开", "散开", "拉开")),
    ("intercept", ("拦截", "截击", "抢先", "预判", "提前量", "截住", "前出")),
    ("apf", ("人工势场", "势场", "APF", "apf")),
    ("sector_lock", ("固定扇区", "扇区", "轮盘")),
)
_HINT_SPECIFIC_RE = re.compile(
    r"(?:对|针对|给)?\s*(?:目标|T|t)\s*(\d+)\s*[^，。；;！？\n]{0,10}?"
    r"(?:用|采用|使用|走|按|换成|改成|改为)\s*([^，。；;！？\n]{1,10})")
_ASSIGN_RE = re.compile(
    r"(?:(?:U|USV|usv)\s*(?P<uid1>\d+)"
    r"|(?<![A-Za-z])(?P<uids>(?:\d+\s*(?:号|号艇|号船)?\s*[、和及与]\s*)*\d+)\s*(?:号|号艇|号船))"
    r"\s*(?:都|一起|共同|分别|全部|各自|请|要|必须|一定|务必|专门|优先|先)*\s*"
    r"(?P<neg>不要|不许|不准|禁止|别|不能|不可|不得)?\s*(?:去\s*)?"
    r"(?:追捕|追击|追|围捕|合围|围|拦截|截击|盯住|盯|抓|攻击|打|负责|盯防|防守)"
    r"\s*(?:目标|target|那艘|这艘)?\s*(?:T|t)?\s*(?P<tid>\d+)")
_SOFT_CUES = (
    ("capture_time", r"尽快|快速|迅速|第一时间|速战速决|别拖|尽快围住", "low"),
    ("sector_gap", r"铺开|均匀包围|分散|包围圈|阵型|队形", "medium"),
    ("path_length", r"省电|省油|节能|航程|少跑|省能耗", "medium"),
    ("collision_steps", r"别撞|不要撞|不能撞|零碰撞|禁止碰撞|绝不碰撞|防撞", "high"),
    ("turn_time", r"转向快|拐弯|灵活", "low"),
)


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
def _dedupe(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out


def _text_clauses(text):
    return [c.strip() for c in re.split(r"[，。；;！？\n]", text or "") if c.strip()]


def _clause_at(text, pos):
    for clause in _text_clauses(text):
        if clause and clause in text:
            start = text.find(clause)
            if start <= pos < start + len(clause):
                return clause
    return ""


def _strategy_of_token(token):
    token = str(token or "")
    for name, words in _HINT_KEYWORDS:
        if any(w in token for w in words):
            return name
    return None


def _safe_score(fn, metrics):
    try:
        value = float(fn(metrics))
    except Exception:  # noqa: BLE001 - 评分失败按无穷差处理
        value = 1e12
    return value if math.isfinite(value) else 1e12


def _target_ref(number):
    return "T%d" % int(number)


def _target_by_word(spec, word):
    """按方位/距离/速度词在当前地图上选一个目标。"""
    targets = list(spec.get("targets") or [])
    if not targets:
        return None
    usvs = list(spec.get("usvs") or [])
    cx = sum(float(u["x"]) for u in usvs) / max(1, len(usvs))
    cy = sum(float(u["y"]) for u in usvs) / max(1, len(usvs))

    def key(t):
        x, y, v = float(t["x"]), float(t["y"]), float(t.get("v", 0.0))
        if "东北" in word:
            return x + y
        if "西北" in word:
            return -x + y
        if "东南" in word:
            return x - y
        if "西南" in word:
            return -x - y
        if word.startswith("东"):
            return x
        if word.startswith("西"):
            return -x
        if word.startswith("北"):
            return y
        if word.startswith("南"):
            return -y
        dist = math.hypot(x - cx, y - cy)
        if word == "最近":
            return -dist
        if word == "最远":
            return dist
        if word == "最快":
            return v
        if word == "最慢":
            return -v
        return -dist

    return str(max(targets, key=key)["id"])


def _target_priority(text, spec):
    ids = [str(t["id"]) for t in spec["targets"]]
    order = []
    for m in _ORDER_RE.finditer(text):
        tid = _target_ref(m.group(1))
        if tid in ids and tid not in order:
            order.append(tid)
    for m in _DIR_RE.finditer(text):
        tid = _target_by_word(spec, m.group(1))
        if tid in ids and tid not in order:
            order.append(tid)
    if not order:
        return []
    for tid in ids:
        if tid not in order:
            order.append(tid)
    return order


def _strategy_hints(text, spec):
    target_ids = {str(t["id"]) for t in spec["targets"]}
    specific = {}
    for m in _HINT_SPECIFIC_RE.finditer(text):
        tid = _target_ref(m.group(1))
        name = _strategy_of_token(m.group(2))
        if tid in target_ids and name:
            specific[tid] = name
    if specific:
        hints = dict(specific)
        for name, words in _HINT_KEYWORDS:
            for word in words:
                for m in re.finditer(re.escape(word), text):
                    pre = text[max(0, m.start() - 14):m.start()]
                    if any(k in pre for k in ("都", "全部", "整体", "所有", "统一", "一律", "全程")):
                        hints.setdefault("*", name)
                        break
        return hints
    name = _strategy_of_token(text)
    return {"*": name} if name else {}


def _clauses_with(text, words):
    hits = []
    for clause in _text_clauses(text):
        if any(w in clause for w in words):
            hits.append({"raw_text": clause, "reason": "not_measurable"})
    return hits


def _ambiguous_of(text):
    out = []
    for m in _AMBIG_RE.finditer(text):
        clause = _clause_at(text, m.start())
        if clause and clause not in out:
            out.append(clause)
    return out


def _clean_text(text, tactical):
    """剥离纯指派/目标顺序子句，避免上游把编组句误判为“异构分工”。

    同时把沙盘原生障碍物防撞表述归一为上游白名单防撞词：上游
    ``parser.parse_mission`` 面向空旷水域，会把“礁石/岛礁/暗礁/障碍物”
    当成不可测物理概念而拒识；但沙盘模式里障碍物碰撞完全可测（已统一计入
    ``collision_steps`` / ``obstacle_collision_steps``），故在送入上游前先
    做轻量归一化。障碍物词表不含“分贝/静音/红外/声呐”等真正的不可测词。
    """
    out = str(text or "")
    spans = sorted(set(tactical.get("spans") or []), reverse=True)
    for start, end in spans:
        if 0 <= start < end <= len(out):
            out = out[:start] + " " + out[end:]

    # —— 沙盘障碍物防撞表述 → 上游白名单防撞词（沙盘内碰撞完全可测）——
    obst = r"(?:岛礁|礁石|暗礁|礁盘|障碍物|碍航物|礁)"
    neg = (r"(?:千万别|千万|别|不要|不能|不可|不得|禁止|严禁|避免|防止|"
           r"切勿|勿|避开|躲开|绕开|绕行|避让|远离|提防|小心|注意|当心|留神)")
    hit = r"(?:撞|碰|擦|蹭|触)"
    ship = r"(?:船只|船舶|舰船|船)"
    # “别撞礁石和船” / “避开船和礁石” → “别撞船”
    out = re.sub(neg + r"\s*(?:去)?\s*(?:" + hit + r"(?:上|到|着|了)?)?\s*"
                 + obst + r"\s*(?:和|与|及|、|跟)\s*" + ship, "别撞船", out)
    out = re.sub(neg + r"\s*(?:去)?\s*(?:" + hit + r"(?:上|到|着|了)?)?\s*"
                 + ship + r"\s*(?:和|与|及|、|跟)\s*" + obst, "别撞船", out)
    # “避开礁石” / “绕开岛礁” / “撞上礁石” → “安全第一”
    out = re.sub(neg + r"\s*(?:去)?\s*(?:" + hit + r"(?:上|到|着|了)?)?\s*"
                 + obst, "安全第一", out)
    out = re.sub(hit + r"(?:上|到|着|了)?\s*" + obst, "安全第一", out)
    # “横穿海峡” → “横穿”（海峡本身不是不可测物理量）
    out = re.sub(r"(横穿|穿越|横跨|穿过|通过)\s*(?:海峡|水道|航道|狭水道)",
                 r"\1", out)
    # 其余裸障碍物词中性化，避免上游误判为不可测概念
    out = re.sub(obst, " ", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"[，,、；;]{2,}", "，", out).strip(" ，,、；;")
    if len(re.sub(r"[\s，,。；;、！？!?]", "", out)) < 2:
        out = "围捕全部目标 " + out
    return out.strip() or "围捕全部目标"


# ----------------------------------------------------------------------
# 3A：分层混合自然语言解析
# ----------------------------------------------------------------------
def extract_tactical_directives(text, map_spec):
    """从自由中文里确定性抽取硬指派、禁止指派、目标顺序与策略偏好。"""
    text = str(text or "")
    spec = normalize_map_spec(map_spec)
    usv_ids = {int(u["id"]) for u in spec["usvs"]}
    target_ids = {str(t["id"]) for t in spec["targets"]}

    fixed, forbidden, spans = [], [], []
    for m in _ASSIGN_RE.finditer(text):
        tid = _target_ref(m.group("tid"))
        if tid not in target_ids:
            continue
        raw = m.group("uids") or m.group("uid1") or ""
        ids = [int(x) for x in re.findall(r"\d+", raw)]
        ids = [uid for uid in _dedupe(ids) if uid in usv_ids]
        if not ids:
            continue
        spans.append((m.start(), m.end()))
        for uid in ids:
            (forbidden if m.group("neg") else fixed).append((int(uid), tid))

    for m in _ORDER_RE.finditer(text):
        spans.append((m.start(), m.end()))
    for m in _DIR_RE.finditer(text):
        spans.append((m.start(), m.end()))

    forbidden = _dedupe(forbidden)
    fixed = [p for p in _dedupe(fixed) if p not in set(forbidden)]
    used, final_fixed = set(), []
    for uid, tid in fixed:
        if uid not in used:
            used.add(uid)
            final_fixed.append((uid, tid))

    priority = _target_priority(text, spec)
    hints = _strategy_hints(text, spec)
    return {
        "fixed_assignments": final_fixed,
        "forbidden_assignments": forbidden,
        "target_priority": priority,
        "strategy_hints": hints,
        "has_group_phrases": bool(final_fixed or forbidden or priority),
        "ambiguous": _ambiguous_of(text),
        "unmeasurable": _clauses_with(text, _UM_WORDS),
        "spans": spans,
    }


def _rule_parse(text, tactical=None):
    """不依赖大模型的轻量规约解析；输出结构与 ``parser.parse_mission`` 一致。"""
    started = time.perf_counter()
    text = str(text or "")
    tactical = tactical or {}
    surface = parser.extract_surface_assertions(text)

    constraints, seen = [], set()

    def add(metric, level="medium", threshold=None):
        if metric not in config.PREDICATE_CATALOG or metric in seen:
            return
        seen.add(metric)
        item = {"metric": metric, "level": level,
                "dir": schema.default_dir(metric)}
        if threshold is not None:
            item["threshold"] = float(threshold)
        constraints.append(item)

    numbers = dict(surface.get("user_numbers") or {})
    for metric, value in (surface.get("expected_constraints") or {}).items():
        add(metric, "medium", value)
    for metric in surface.get("surface_qualitative") or []:
        add(metric, "medium")
    for metric, pattern, level in _SOFT_CUES:
        if re.search(pattern, text):
            add(metric, level)
    # 明确防撞语义：强制落地 collision_steps 约束（阈值 0、方向 <=），
    # 与 surface 独立通道及 hard_no_collision 对齐，避免 Tier-1 误报 U-A3。
    if any(word in text for word in
           ("防撞", "别撞", "不撞", "禁止碰撞", "严禁碰撞", "零碰撞")):
        add("collision_steps", "high", 0.0)
        for item in constraints:
            if item.get("metric") == "collision_steps":
                item["threshold"] = 0.0
                item["dir"] = "<="
    # 默认优化捕获时间（低档，仅作软引导；用户显式数值/等级会覆盖）
    add("capture_time", "low")

    unmeasurable = tactical.get("unmeasurable") or _clauses_with(text, _UM_WORDS)
    ambiguous = tactical.get("ambiguous") or _ambiguous_of(text)
    priority = list(surface.get("surface_priority_anchors") or [])
    priority += [c["metric"] for c in constraints if c["metric"] not in priority]

    semantic = schema.normalize_semantic_spec({
        "constraints": constraints,
        "priority": priority,
        "user_numbers": numbers,
        "unmeasurable": unmeasurable,
        "hard_no_collision": True,
    })
    assertions = schema.normalize_assertions({
        "expected_constraints": surface.get("expected_constraints") or {},
        "expected_priority": priority,
        "unmeasurable_cues": [u["raw_text"] for u in unmeasurable],
        "user_numbers": numbers,
    })
    assertions["surface_qualitative"] = list(surface.get("surface_qualitative") or [])
    assertions["surface_priority_anchors"] = list(
        surface.get("surface_priority_anchors") or [])

    if unmeasurable:
        status = "unmeasurable"
    elif ambiguous:
        status = "ambiguous"
    else:
        status = "clear"
    scenario = parser.infer_scenario(text).get("scenario") or "straight"
    return {
        "status": status,
        "scenario": scenario,
        "scenario_source": "rule",
        "semantic_spec": semantic,
        "assertions": assertions,
        "surface_assertions": surface,
        "clarification_question": (
            "任务描述存在歧义（如“按老方案/上次方案”），请补充明确的围捕目标、"
            "优先级与约束。" if status == "ambiguous" else ""),
        "reason": "本地确定性规则解析（零 LLM）",
        "raw_llm": None,
        "ms": round((time.perf_counter() - started) * 1000.0, 3),
    }


def _should_fallback(parsed, tactical):
    if not tactical.get("has_group_phrases") or tactical.get("unmeasurable"):
        return False
    status = str(parsed.get("status"))
    if status not in ("unmeasurable", "ambiguous"):
        return False
    if status == "ambiguous" and tactical.get("ambiguous"):
        return False
    for item in (parsed.get("semantic_spec") or {}).get("unmeasurable") or []:
        cue = str(item.get("raw_text", "")) if isinstance(item, dict) else str(item)
        if any(w in cue for w in _UM_WORDS):
            return False
    return True


def _merge_parse(parsed, fallback):
    """把上游误拒识的编组句替换为本地轻量规约（保留真正不可测线索）。"""
    merged = copy.deepcopy(fallback)
    sem = merged["semantic_spec"]
    src = (parsed or {}).get("semantic_spec") or {}
    by_metric = {c["metric"]: c for c in sem.get("constraints") or []}
    for clause in src.get("constraints") or []:
        metric = str(clause.get("metric"))
        if metric in config.PREDICATE_CATALOG and metric not in by_metric:
            by_metric[metric] = dict(clause)
    sem["constraints"] = list(by_metric.values())
    priority = _dedupe(list(sem.get("priority") or []) +
                       [c["metric"] for c in sem["constraints"]])
    sem["priority"] = priority
    numbers = dict(sem.get("user_numbers") or {})
    numbers.update(src.get("user_numbers") or {})
    sem["user_numbers"] = numbers
    real_um = [u for u in (src.get("unmeasurable") or [])
               if any(w in str(u.get("raw_text", "")) for w in _UM_WORDS)]
    sem["unmeasurable"] = real_um

    assertions = merged["assertions"]
    for key in ("expected_constraints", "user_numbers"):
        data = dict(assertions.get(key) or {})
        data.update((parsed.get("assertions") or {}).get(key) or {})
        assertions[key] = data
    assertions["expected_priority"] = _dedupe(
        list(assertions.get("expected_priority") or []) + priority)
    assertions["unmeasurable_cues"] = [u["raw_text"] for u in real_um]
    merged["status"] = "unmeasurable" if real_um else "clear"
    merged["clarification_question"] = ""
    merged["reason"] = "上游将多目标编组句误判，已用本地确定性规约兜底"
    merged["ms"] = round(float(merged.get("ms", 0.0)) +
                         float((parsed or {}).get("ms", 0.0)), 3)
    return merged


# ----------------------------------------------------------------------
# 4A：在线极速微标定
# ----------------------------------------------------------------------
def _otter_capture_hold():
    return float((getattr(config, "SIM", {}) or {}).get("capture_hold", 3.0))


def estimate_otter_time_lower_bound(map_spec, allocation, v_max=3.0864,
                                    v_current=0.25, beta_current_deg=45.0):
    """估计 Otter 执行器下全部活跃编组的最短捕获时间下界（秒）。

    对每个活跃编组，取组内 USV 的最小接近时间：
    ``(距离 + 绕障惩罚) / max(0.6, v_max + v_current * cos(方位 - 流))``
    ``+ 1.5 * 转向角``，再统一叠加 ``capture_hold``（3 s）的持续捕获保持；
    返回各编组下界的最大值（0.0 表示分配为空，便于上游把下界当作硬约束）。
    """
    if not allocation or not allocation.get("groups"):
        return 0.0
    spec = normalize_map_spec(map_spec)
    usv_by_id = {int(u["id"]): u for u in spec.get("usvs") or []}
    target_by_id = {str(t["id"]): t for t in spec.get("targets") or []}
    obstacles = list(spec.get("obstacles") or [])

    capture_hold = _otter_capture_hold()
    beta_rad = math.radians(float(beta_current_deg))
    bounds = []
    for group in allocation.get("groups") or []:
        if not isinstance(group, dict):
            continue
        tid = str(group.get("target_id"))
        target = target_by_id.get(tid)
        if target is None:
            continue
        tx, ty = float(target.get("x", 0.0)), float(target.get("y", 0.0))
        best = None
        for raw_uid in (group.get("usv_ids") or []):
            try:
                uid = int(raw_uid)
            except (TypeError, ValueError):
                continue
            u = usv_by_id.get(uid)
            if u is None:
                continue
            ux, uy = float(u.get("x", 0.0)), float(u.get("y", 0.0))
            dist = math.hypot(tx - ux, ty - uy)
            bearing = math.atan2(ty - uy, tx - ux)
            heading = math.radians(float(u.get("heading", 0.0)))
            turn = abs(wrap_pi(heading - bearing))
            eff_dist = float(dist) + allocator._segment_blocked_penalty(
                ux, uy, tx, ty, obstacles)
            v_eff = max(0.6, float(v_max) + float(v_current) *
                        math.cos(bearing - beta_rad))
            t_lb = float(eff_dist / v_eff + 1.5 * turn)
            if best is None or t_lb < best:
                best = t_lb
        if best is not None:
            bounds.append(float(best) + capture_hold)
    if not bounds:
        return 0.0
    return max(0.0, float(max(bounds)))


def micro_calibrate_map(map_spec, allocation, fidelity="B2", executor="ideal",
                        n_per_strategy=None, seed=0, T=150.0, alloc_method="milp",
                        target_priority=None, fixed_assignments=None,
                        forbidden_assignments=None):
    """在当前地图/编组上对 4 类策略做 LHS rollout，返回标准 calib 字典。

    ``n_per_strategy=None`` 时按执行器自适应：Otter 动力学单次 rollout
    更贵，默认每策略 2 点；其余执行器沿用 6 点。显式整数始终被尊重。
    """
    started = time.perf_counter()
    spec = normalize_map_spec(map_spec)
    if allocation is None:
        allocation = allocator.allocate_tasks(
            spec, method=alloc_method, target_priority=target_priority,
            fixed_assignments=fixed_assignments,
            forbidden_assignments=forbidden_assignments,
            dynamics_aware=(str(executor) == "otter"))
    if n_per_strategy is None:
        n_per_strategy = 2 if str(executor) == "otter" else 6
    n_per = max(0, int(n_per_strategy))
    n_samples = n_per * len(_STRATEGIES)

    def empty_block():
        return {
            "capture_rate": 0.0,
            "quantiles": {m: {k: 0.0 for k in
                              ("p10", "p25", "p50", "p75", "p90", "min", "max")}
                          for m in _PREDICATES},
            "by_strategy": {},
            "feasible_samples": [],
            "n_samples": 0,
            "ms": 0.0,
        }

    if not allocation or not allocation.get("feasible"):
        calib = {
            "fidelity": str(fidelity), "executor": str(executor),
            "n_samples": 0, "n_samples_per_strategy": n_per,
            "seeds": [int(seed)], "strategies": list(_STRATEGIES),
            "scenarios": ["custom"], "predicates": list(_PREDICATES),
            "by_scenario": {"custom": empty_block()},
            "best_by_strategy": {}, "source": "custom_micro",
        }
        if str(executor) == "otter":
            calib["analytic_lower_bound_s"] = estimate_otter_time_lower_bound(
                spec, allocation)
        return calib

    all_samples, by_strategy, best_by = [], {}, {}
    for gi, name in enumerate(_STRATEGIES):
        st = strategies.get_strategy(name)
        rng = np.random.default_rng(0xC0FFEE + 1009 * gi + 97 * int(seed))
        points = solver_mod.lhs(n_per, st.dim, rng)
        samples = []
        for pi, unit in enumerate(points):
            params = st.clip({
                key: float(st.params[key][0] + float(unit[i]) *
                           (st.params[key][1] - st.params[key][0]))
                for i, key in enumerate(st.names)})
            rec = sim_multi.rollout_map(
                spec, allocation, {"strategy": name, "params": params},
                fidelity=fidelity, executor=executor, T=T, seed=seed,
                alloc_method=alloc_method, target_priority=target_priority)
            row = {"captured": bool(rec.get("captured", False)),
                   "strategy": name, "seed": int(seed), "param_idx": int(pi)}
            for metric in _PREDICATES:
                row[metric] = calib_mod._safe_float(rec.get(metric, 0.0))
            row["min_target_dist"] = calib_mod._safe_float(
                rec.get("min_target_dist", 0.0))
            row["target_collision_steps"] = calib_mod._safe_float(
                rec.get("target_collision_steps", 0.0))
            row["params"] = dict(params)
            row["max_sideslip_deg"] = calib_mod._safe_float(
                rec.get("max_sideslip_deg", 0.0))
            samples.append(row)
            all_samples.append(row)

        by_strategy[name] = {
            "capture_rate": calib_mod._capture_rate(samples),
            "quantiles": calib_mod._build_quantiles(samples),
            "n_samples": len(samples),
        }
        if samples:
            best = min(samples, key=lambda r: (
                0 if r["captured"] else 1,
                float(r["capture_time"]) if r["captured"] else 1e9,
                -float(r["min_pair_dist"]), float(r["collision_steps"])))
            best_by[name] = {
                "params": dict(best["params"]),
                "metrics": {k: best[k] for k in _PREDICATES},
                "captured": bool(best["captured"]),
                "param_idx": int(best["param_idx"]),
            }
        else:
            best_by[name] = {"params": st.default(), "metrics": {},
                             "captured": False, "param_idx": -1}

    feasible = []
    for row in all_samples:
        if not row["captured"]:
            continue
        item = {"strategy": row["strategy"]}
        for metric in _PREDICATES:
            item[metric] = row[metric]
        item["param_idx"] = int(row["param_idx"])
        item["seed"] = int(row["seed"])
        item["params"] = dict(row.get("params") or {})
        item["max_sideslip_deg"] = calib_mod._safe_float(
            row.get("max_sideslip_deg", 0.0))
        feasible.append(item)

    block = {
        "capture_rate": calib_mod._capture_rate(all_samples),
        "quantiles": calib_mod._build_quantiles(all_samples),
        "by_strategy": by_strategy,
        "feasible_samples": feasible,
        "n_samples": len(all_samples),
        "ms": round((time.perf_counter() - started) * 1000.0, 3),
    }
    calib = {
        "fidelity": str(fidelity), "executor": str(executor),
        "n_samples": int(n_samples), "n_samples_per_strategy": n_per,
        "seeds": [int(seed)], "strategies": list(_STRATEGIES),
        "scenarios": ["custom"], "predicates": list(_PREDICATES),
        "by_scenario": {"custom": block},
        "best_by_strategy": best_by, "source": "custom_micro",
    }
    if str(executor) == "otter":
        calib["analytic_lower_bound_s"] = estimate_otter_time_lower_bound(
            spec, allocation)
    return calib


# ----------------------------------------------------------------------
# 5A：分组解耦优化 + 全图联合闭环验证
# ----------------------------------------------------------------------
def _rank_strategy_names(by_strategy):
    names = [n for n in _STRATEGIES if isinstance(by_strategy.get(n), dict)]
    names = names or list(_STRATEGIES)

    def key(name):
        item = by_strategy.get(name) or {}
        q = (item.get("quantiles") or {}).get("capture_time") or {}
        try:
            p50 = float(q.get("p50", 1e9))
        except (TypeError, ValueError):
            p50 = 1e9
        return (-float(item.get("capture_rate", 0.0)), p50, _STRATEGIES.index(name))

    return sorted(names, key=key)


def _metrics_from_rollout(rec):
    metrics = {k: calib_mod._safe_float(rec.get(k, 0.0)) for k in _PREDICATES}
    metrics["captured"] = bool(rec.get("captured", False))
    for key, default in (("captured_count", 0), ("total_targets", 0)):
        metrics[key] = int(rec.get(key, default) or 0)
    metrics["capture_times"] = dict(rec.get("capture_times") or {})
    metrics["min_target_dist"] = calib_mod._safe_float(
        rec.get("min_target_dist", 999.0))
    metrics["min_obstacle_dist"] = calib_mod._safe_float(
        rec.get("min_obstacle_dist", 999.0))
    metrics["obstacle_collision_steps"] = int(
        rec.get("obstacle_collision_steps", 0) or 0)
    metrics["target_collision_steps"] = int(
        rec.get("target_collision_steps", 0) or 0)
    metrics["switch_events"] = copy.deepcopy(rec.get("switch_events") or [])
    return metrics


def _summarize_bo_trace(trace, searcher_name):
    """从沙盘 BO 轨迹汇总紧凑的 BO 健康度摘要。"""
    entries = [t for t in (trace or []) if isinstance(t, dict)]
    if not entries:
        return None
    n_safe = 0
    first_safe_eval = None
    n_eic_steps = 0
    p_safe_vals = []
    ls_vals = []
    for idx, item in enumerate(entries):
        if bool(item.get("is_safe")):
            n_safe += 1
            if first_safe_eval is None:
                first_safe_eval = idx + 1
        dbg = item.get("bo_debug") if isinstance(item.get("bo_debug"), dict) else {}
        if str(dbg.get("phase", "")) == "gp_eic":
            n_eic_steps += 1
        if dbg.get("p_safe") is not None:
            try:
                ps = float(dbg.get("p_safe"))
                if math.isfinite(ps):
                    p_safe_vals.append(ps)
            except (TypeError, ValueError):
                pass
        if dbg.get("ls_mean") is not None:
            try:
                lsv = float(dbg.get("ls_mean"))
                if math.isfinite(lsv):
                    ls_vals.append(lsv)
            except (TypeError, ValueError):
                pass
    return {
        "searcher": str(searcher_name),
        "n_evals": int(len(entries)),
        "n_safe": int(n_safe),
        "first_safe_eval": first_safe_eval,
        "n_eic_steps": int(n_eic_steps),
        "mean_p_safe": (float(sum(p_safe_vals) / len(p_safe_vals))
                        if p_safe_vals else None),
        "mean_ls": (float(sum(ls_vals) / len(ls_vals))
                    if ls_vals else None),
    }


def solve_custom_map(map_spec, allocation, grounded_spec, live_calib,
                     tactical=None, fidelity="B2", executor="ideal",
                     bo_budget=10, T=150.0, seed=0, alloc_method="milp"):
    """给定已认证规约，做分组解耦 BO，并跑一次全图联合闭环验证。"""
    spec = normalize_map_spec(map_spec)
    tactical = tactical or {}
    groups = list((allocation or {}).get("groups") or [])
    target_ids = [str(g["target_id"]) for g in groups]
    hints = tactical.get("strategy_hints") or {}
    custom_block = ((live_calib or {}).get("by_scenario") or {}).get("custom") or {}
    by = custom_block.get("by_strategy") or {}
    best_by = (live_calib or {}).get("best_by_strategy") or {}
    feasible_samples = custom_block.get("feasible_samples") or []
    ranked = _rank_strategy_names(by)
    score_fn = spec_eval.compile_score(grounded_spec or {})
    priority = tactical.get("target_priority") or None
    state = {"evals": 0, "best": {"score": float("inf"), "metrics": {}, "cfg": None}}
    bo_trace = []
    searcher_name = "cbo" if str(executor) == "otter" else "bo"

    def warm_params(name):
        st = strategies.get_strategy(name)
        params = (best_by.get(name) or {}).get("params")
        return st.clip(params) if isinstance(params, dict) else st.default()

    def warm_init_points(name):
        limit = max(0, min(2, int(bo_budget)))
        points = []
        if limit <= 0:
            return points
        best_params = (best_by.get(name) or {}).get("params")
        if isinstance(best_params, dict) and best_params:
            points.append(dict(best_params))
        if len(points) < limit:
            for sample in feasible_samples:
                if not isinstance(sample, dict):
                    continue
                if sample.get("strategy") != name:
                    continue
                params = sample.get("params")
                if not isinstance(params, dict) or not params:
                    continue
                if params in points:
                    continue
                points.append(dict(params))
                break
        return points[:limit]

    def evaluate(cfg):
        rec = sim_multi.rollout_map(
            spec, allocation, cfg, fidelity=fidelity, executor=executor,
            T=T, seed=seed, alloc_method=alloc_method, target_priority=priority)
        metrics = _metrics_from_rollout(rec)
        state["evals"] += 1
        return _safe_score(score_fn, metrics), metrics, rec

    def consider(cfg):
        score, metrics, rec = evaluate(cfg)
        if score < state["best"]["score"]:
            state["best"] = {"score": float(score), "metrics": metrics,
                             "cfg": copy.deepcopy(cfg)}
        state["last_rec"] = rec
        return score

    per_hint = {tid: hints[tid] for tid in target_ids if hints.get(tid)}
    global_hint = hints.get("*") or hints.get("*")
    shared = bool(global_hint)
    if not shared and per_hint and len(per_hint) == len(target_ids):
        shared = len(set(per_hint.values())) == 1
    if not shared and len(groups) <= 1:
        shared = True

    def search_shared(names):
        for idx, name in enumerate(names):
            st = strategies.get_strategy(name)
            rounds = max(0, int(bo_budget))
            warm_pts = warm_init_points(name)
            searcher = solver_mod.BOSearcher(
                st, budget=rounds, seed=int(seed) + 37 * (idx + 1),
                n_init=min(4, max(1, rounds)), init_points=warm_pts,
                constrained=(str(executor) == "otter"))
            warm = warm_params(name)
            for it in range(rounds):
                params = warm if it == 0 else st.clip(searcher.ask())
                bo_debug = dict(getattr(searcher, "last_debug", {}) or {})
                score = consider({"strategy": name, "params": params})
                rec = state.get("last_rec") or {}
                is_safe = (bool(rec.get("captured")) and
                           float(rec.get("collision_steps", 0.0)) <= 0.0)
                searcher.tell(params, score, is_safe=is_safe)
                bo_trace.append({
                    "strategy": str(name),
                    "iteration": int(it),
                    "score": float(score),
                    "is_safe": bool(is_safe),
                    "bo_debug": bo_debug,
                })

    if shared:
        names = [global_hint] if global_hint else (
            [list(per_hint.values())[0]] if per_hint else ranked[:3])
        search_shared(names)
    else:
        # 多编组坐标交替：锁定其他编组当前最优，单组 5~6 维 BO
        base = {}
        for tid in target_ids:
            name = per_hint.get(tid) or ranked[0]
            base[tid] = {"strategy": name, "params": warm_params(name)}
        consider(base)
        rounds = max(6, int(bo_budget) // max(1, len(target_ids)))
        for tid in target_ids:
            names = [per_hint[tid]] if per_hint.get(tid) else ranked[:2]
            for idx, name in enumerate(names):
                st = strategies.get_strategy(name)
                warm_pts = warm_init_points(name)
                searcher = solver_mod.BOSearcher(
                    st, budget=rounds, seed=int(seed) + 97 * (idx + 1),
                    n_init=min(3, max(1, rounds)), init_points=warm_pts,
                    constrained=(str(executor) == "otter"))
                current = base[tid]
                warm = (current["params"] if current.get("strategy") == name
                        else warm_params(name))
                for it in range(rounds):
                    params = warm if it == 0 else st.clip(searcher.ask())
                    bo_debug = dict(getattr(searcher, "last_debug", {}) or {})
                    cfg = copy.deepcopy(base)
                    cfg[tid] = {"strategy": name, "params": params}
                    score = consider(cfg)
                    rec = state.get("last_rec") or {}
                    is_safe = (bool(rec.get("captured")) and
                               float(rec.get("collision_steps", 0.0)) <= 0.0)
                    searcher.tell(params, score, is_safe=is_safe)
                    bo_trace.append({
                        "target_id": str(tid),
                        "strategy": str(name),
                        "iteration": int(it),
                        "score": float(score),
                        "is_safe": bool(is_safe),
                        "bo_debug": bo_debug,
                    })
                base = copy.deepcopy(state["best"]["cfg"] or base)

    final_cfg = state["best"]["cfg"] or {
        "strategy": ranked[0], "params": warm_params(ranked[0])}
    rec = sim_multi.rollout_map(
        spec, allocation, final_cfg, fidelity=fidelity, executor=executor,
        T=T, seed=seed, alloc_method=alloc_method, target_priority=priority,
        record_frames=True)
    metrics = _metrics_from_rollout(rec)
    passed, violations = spec_eval.check_satisfied(metrics, grounded_spec or {})

    if isinstance(final_cfg.get("strategy"), str):
        group_strategies = {tid: copy.deepcopy(final_cfg) for tid in target_ids}
        best_strategy = str(final_cfg["strategy"])
        best_params = copy.deepcopy(final_cfg.get("params") or {})
    else:
        group_strategies = {tid: copy.deepcopy(final_cfg.get(tid) or {})
                            for tid in target_ids}
        names = {str(v.get("strategy")) for v in group_strategies.values()}
        best_strategy = names.pop() if len(names) == 1 else "hybrid"
        best_params = {}

    replay = {
        "seed": int(seed),
        "captured": bool(rec.get("captured", False)),
        "capture_time": calib_mod._safe_float(rec.get("capture_time", 0.0)),
        "world": list(rec.get("world") or spec["world"]),
        "obstacles": copy.deepcopy(rec.get("obstacles") or spec["obstacles"]),
        "capture_r": calib_mod._safe_float(rec.get("capture_r", 15.0)),
        "capture_sectors": int(config.SIM.get("capture_sectors", 4)),
        "target_safe_dist": calib_mod._safe_float(
            rec.get("target_safe_dist", 3.8)),
        "capture_hold": calib_mod._safe_float(rec.get("capture_hold", 3.0)),
        "switch_events": copy.deepcopy(rec.get("switch_events") or []),
        "frames": rec.get("frames") or [],
        "group_strategies": copy.deepcopy(group_strategies),
        "allocation": copy.deepcopy(allocation),
    }
    return {
        "passed": bool(passed),
        "best_strategy": best_strategy,
        "best_params": best_params,
        "group_strategies": group_strategies,
        "metrics": metrics,
        "violations": violations,
        "total_evals": int(state["evals"]),
        "best_score": float(state["best"]["score"]),
        "bo_debug_summary": _summarize_bo_trace(bo_trace, searcher_name),
        "bo_trace": bo_trace,
        "replay": replay,
    }


# ----------------------------------------------------------------------
# 统一主入口
# ----------------------------------------------------------------------
def _map_summary(spec, allocation, method):
    world = spec["world"]
    lines = [
        "【自定义地图摘要】",
        "海域：%.0f × %.0f m ｜ USV：%d ｜ 目标：%d ｜ 障碍物：%d ｜ 分配算法：%s"
        % (world[1] - world[0], world[3] - world[2], len(spec["usvs"]),
           len(spec["targets"]), len(spec["obstacles"]), method),
    ]
    for group in (allocation or {}).get("groups") or []:
        lines.append("  %s → %s：USV %s（%s）" % (
            group.get("group_id"), group.get("target_id"),
            group.get("usv_ids"), group.get("role", "encircle")))
    if (allocation or {}).get("queued_targets"):
        lines.append("  后续转火目标：%s" % ", ".join(
            allocation.get("queued_targets") or []))
    return "\n".join(lines)


_SPARSE_PROBE_MIN_SAMPLES = 3


def _user_number_value(user_numbers, metric):
    """读取 user_numbers 中的显式数值（兼容裸数值与 {value/threshold: ...} 结构）。"""
    if not isinstance(user_numbers, dict) or metric not in user_numbers:
        return None
    raw = user_numbers.get(metric)
    if isinstance(raw, dict):
        raw = next((raw[key] for key in ("value", "threshold", "thr", "limit")
                    if raw.get(key) is not None), None)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _positive_threshold(container, metric):
    """从 thresholds / constraints 中读出该 metric 的正阈值（缺失或非正返回 None）。"""
    if isinstance(container, dict):
        raw = container.get(metric)
    elif isinstance(container, (list, tuple)):
        raw = next((item for item in container
                    if isinstance(item, dict)
                    and str(item.get("metric")) == metric), None)
    else:
        return None
    if isinstance(raw, dict):
        raw = next((raw[key] for key in ("threshold", "value", "thr", "limit")
                    if raw.get(key) is not None), None)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0.0 else None


def _apply_sparse_probe_fallback(grounding, T):
    """轻量探针 feasible_samples 过少时，为 otter 补齐合理的非零回退阈值。

    这里的静态门控“不可行”来自经验标定样本不足，而不是物理上被证伪：
    otter 的可行域很窄，6 次轻量探针可能完全错过。仅当阈值缺失或非正时
    才填入回退值，绝不覆盖用户给出的有效显式阈值。
    """
    spec = grounding.get("grounded_spec")
    if not isinstance(spec, dict):
        spec = {}
        grounding["grounded_spec"] = spec
    thresholds = spec.get("thresholds")
    if not isinstance(thresholds, dict):
        thresholds = {}
        spec["thresholds"] = thresholds
    constraints = spec.get("constraints")
    if not isinstance(constraints, dict):
        constraints = {}
        spec["constraints"] = constraints

    try:
        horizon = float(T)
    except (TypeError, ValueError):
        horizon = 0.0
    fallback = {
        "capture_time": horizon * 0.9 if horizon > 0.0 else 120.0,
        "min_pair_dist": 2.5,
        "sector_gap": 260.0,
    }

    applied = {}
    for metric, value in fallback.items():
        value = float(value)
        if value <= 0.0:
            continue
        if (_positive_threshold(thresholds, metric) is not None
                or _positive_threshold(constraints, metric) is not None):
            continue
        thresholds[metric] = value
        entry = constraints.get(metric)
        entry = dict(entry) if isinstance(entry, dict) else {"metric": metric}
        entry["metric"] = metric
        entry["threshold"] = value
        entry.setdefault("dir", schema.default_dir(metric))
        constraints[metric] = entry
        applied[metric] = value

    gate_thresholds = grounding.get("thresholds")
    if isinstance(gate_thresholds, dict):
        gate_thresholds.update(applied)

    grounding["sparse_probe_bypass"] = True
    grounding["sparse_probe_fallback"] = applied
    return applied


def _base_response(spec, tactical, fidelity, executor, alloc_method):
    return {
        "status": "",
        "user_summary": "",
        "map_spec": spec,
        "tactical": tactical,
        "allocation": None,
        "alloc_comparison": None,
        "micro_calib_summary": None,
        "parse": None,
        "grounding": None,
        "verification": None,
        "confirmation_card": "",
        "downstream": None,
        "replay": None,
        "fidelity": str(fidelity),
        "executor": str(executor),
        "alloc_method": str(alloc_method),
        "timings_ms": {"parse": 0.0, "alloc": 0.0, "micro_calib": 0.0,
                       "gate": 0.0, "verify": 0.0, "solve": 0.0, "total": 0.0},
    }


def run_sandbox_mission(map_spec, mission_text, alloc_method="milp", fidelity="B2",
                        executor="ideal", bo_budget=10, micro_calib_per_strat=6,
                        T=150.0, seed=0, client=None, solve=True,
                        compare_alloc=True):
    """自定义地图模式下的端到端战术规划主入口。"""
    started = time.perf_counter()
    try:
        spec = normalize_map_spec(map_spec)
    except Exception as exc:  # noqa: BLE001 - 地图非法时返回可读状态
        return {
            "status": "infeasible", "user_summary": "地图非法：%s" % exc,
            "map_spec": map_spec, "tactical": None, "allocation": None,
            "alloc_comparison": None, "micro_calib_summary": None,
            "parse": None, "grounding": None, "verification": None,
            "confirmation_card": "", "downstream": None, "replay": None,
            "timings_ms": {"parse": 0.0, "alloc": 0.0, "micro_calib": 0.0,
                           "gate": 0.0, "verify": 0.0, "solve": 0.0,
                           "total": round((time.perf_counter() - started) * 1000.0, 3)},
        }

    text = str(mission_text or "")
    tactical = extract_tactical_directives(text, spec)
    clean = _clean_text(text, tactical)
    response = _base_response(spec, tactical, fidelity, executor, alloc_method)

    # ---- 解析：有 client 走上游；无 client 走零 LLM 确定性通道 ----
    parsed = None
    if client is not None:
        try:
            parsed = parser.parse_mission(clean, client=client)
        except Exception:  # noqa: BLE001 - 调用失败退回本地解析
            parsed = None
    if parsed is None:
        parsed = _rule_parse(clean, tactical)
    elif _should_fallback(parsed, tactical):
        parsed = _merge_parse(parsed, _rule_parse(clean, tactical))

    # 真不可测/歧义线索：无论哪条解析通道都必须保留，绝不放过
    if tactical.get("unmeasurable"):
        sem = parsed.setdefault("semantic_spec", {})
        existing = list(sem.get("unmeasurable") or [])
        seen = {str(u.get("raw_text") if isinstance(u, dict) else u)
                for u in existing}
        for item in tactical["unmeasurable"]:
            if item["raw_text"] not in seen:
                existing.append(item)
        sem["unmeasurable"] = existing
        parsed["status"] = "unmeasurable"
    if tactical.get("ambiguous") and parsed.get("status") == "clear":
        parsed["status"] = "ambiguous"
        parsed["clarification_question"] = (
            "任务描述存在歧义（如“按老方案/上次方案”），请补充明确的围捕目标、"
            "优先级与约束。")

    response["parse"] = parsed
    response["timings_ms"]["parse"] = float(parsed.get("ms", 0.0))

    if parsed.get("status") == "ambiguous":
        response["status"] = "needs_clarification"
        response["user_summary"] = "任务描述存在歧义，需要澄清：%s" % (
            parsed.get("clarification_question") or "请补充任务细节。")
        response["timings_ms"]["total"] = round(
            (time.perf_counter() - started) * 1000.0, 3)
        return response

    if parsed.get("status") == "unmeasurable":
        cues = []
        for item in (parsed.get("semantic_spec") or {}).get("unmeasurable") or []:
            cue = item.get("raw_text") if isinstance(item, dict) else item
            if cue:
                cues.append(str(cue))
        response["status"] = "unmeasurable"
        response["user_summary"] = (
            "任务包含当前 7 项白名单无法测量的物理要求，已显式拒识，未进入求解："
            + ("；".join(cues) if cues else "未提供细节"))
        response["timings_ms"]["total"] = round(
            (time.perf_counter() - started) * 1000.0, 3)
        return response

    # ---- 分配 ----
    priority = tactical.get("target_priority") or None
    allocation = allocator.allocate_tasks(
        spec, method=alloc_method, target_priority=priority,
        fixed_assignments=tactical.get("fixed_assignments"),
        forbidden_assignments=tactical.get("forbidden_assignments"),
        dynamics_aware=(str(executor) == "otter"))
    response["allocation"] = allocation
    response["timings_ms"]["alloc"] = float(allocation.get("ms", 0.0))
    if compare_alloc:
        response["alloc_comparison"] = allocator.compare_allocators(
            spec, target_priority=priority,
            fixed_assignments=tactical.get("fixed_assignments"),
            forbidden_assignments=tactical.get("forbidden_assignments"))

    if not allocation.get("feasible"):
        response["status"] = "insufficient_force"
        response["user_summary"] = "任务分配不可行，未进入求解：%s" % (
            allocation.get("reason") or "兵力或硬约束不足")
        response["timings_ms"]["total"] = round(
            (time.perf_counter() - started) * 1000.0, 3)
        return response

    # ---- 在线微标定 ----
    live_calib = micro_calibrate_map(
        spec, allocation, fidelity=fidelity, executor=executor,
        n_per_strategy=micro_calib_per_strat, seed=seed, T=T,
        alloc_method=alloc_method, target_priority=priority,
        fixed_assignments=tactical.get("fixed_assignments"),
        forbidden_assignments=tactical.get("forbidden_assignments"))
    block = (live_calib.get("by_scenario") or {}).get("custom") or {}
    response["timings_ms"]["micro_calib"] = float(block.get("ms", 0.0))
    response["micro_calib_summary"] = {
        "ms": float(block.get("ms", 0.0)),
        "n_samples": int(block.get("n_samples", 0)),
        "capture_rate": float(block.get("capture_rate", 0.0)),
        "by_strategy": {
            name: {"capture_rate": float(item.get("capture_rate", 0.0)),
                   "n_samples": int(item.get("n_samples", 0))}
            for name, item in (block.get("by_strategy") or {}).items()},
    }

    # ---- 规约落地 + 静态门控 + Tier-1 证伪 ----
    working_semantic = copy.deepcopy(parsed.get("semantic_spec") or {})
    working_semantic["hard_no_collision"] = True

    grounding = grounding_gate.ground_and_gate(working_semantic, live_calib, "custom")
    response["grounding"] = grounding
    response["timings_ms"]["gate"] = float(grounding.get("ms", 0.0))
    if grounding.get("status") == "unmeasurable":
        response["status"] = "unmeasurable"
        response["user_summary"] = "语义落地后仍存在不可测量要求，已显式拒识。"
        response["timings_ms"]["total"] = round(
            (time.perf_counter() - started) * 1000.0, 3)
        return response
    if not grounding.get("feasible"):
        sparse_bypass = False
        hard_reject = False
        if str(executor) == "otter":
            explicit_capture = _user_number_value(
                (parsed.get("semantic_spec") or {}).get("user_numbers"),
                "capture_time")
            try:
                analytic_lb = float(live_calib.get("analytic_lower_bound_s", 0.0))
            except (TypeError, ValueError):
                analytic_lb = 0.0
            if not math.isfinite(analytic_lb) or analytic_lb <= 0.0:
                analytic_lb = 0.0

            if (explicit_capture is not None and analytic_lb > 0.0
                    and explicit_capture < analytic_lb):
                # 用户硬数字低于解析时间下界：物理上不可达，保持硬拒识
                hard_reject = True
                response["status"] = "infeasible"
                response["user_summary"] = (
                    "静态可行性门控未通过：请求的捕获时间 %.1f s 低于该地图的"
                    "解析下界 %.1f s（analytic lower bound），物理上不可达。"
                    % (explicit_capture, analytic_lb))
            else:
                samples = block.get("feasible_samples") or []
                static_report = grounding.get("static_report") or {}
                n_samples = int(block.get("n_samples", 0) or 0)
                joint_hits = int(static_report.get("joint_hits", 0) or 0)
                low_sample_zero_hits = (n_samples <= 12 and joint_hits == 0)
                if (len(samples) < _SPARSE_PROBE_MIN_SAMPLES or
                        low_sample_zero_hits):
                    # 轻量探针样本过少（或小样本探针 0 联合命中），只说明没采到
                    # 窄可行域，不构成物理证伪；补非零回退阈值后继续进入验证 /
                    # BO 求解。
                    applied = _apply_sparse_probe_fallback(grounding, T)
                    response["sparse_probe_bypass"] = {
                        "reason": ("sparse_feasible_samples"
                                   if len(samples) < _SPARSE_PROBE_MIN_SAMPLES
                                   else "low_sample_zero_joint_hits"),
                        "n_feasible_samples": len(samples),
                        "n_samples": n_samples,
                        "joint_hits": joint_hits,
                        "fallback_thresholds": applied,
                    }
                    sparse_bypass = True

        if not sparse_bypass:
            if not hard_reject:
                response["status"] = "infeasible"
                response["user_summary"] = "静态可行性门控未通过，未进入求解。" + (
                    " " + grounding.get("gap_summary", "")
                    if grounding.get("gap_summary") else "")
            response["timings_ms"]["total"] = round(
                (time.perf_counter() - started) * 1000.0, 3)
            return response

    verification = verifier.verify_and_repair(
        text, working_semantic, grounding.get("grounded_spec"),
        parsed.get("assertions"), live_calib, "custom", fidelity=fidelity,
        client=client, max_repairs=1)
    response["verification"] = verification
    response["timings_ms"]["verify"] = float(verification.get("ms", 0.0))
    response["confirmation_card"] = (
        _map_summary(spec, allocation, alloc_method) + "\n" +
        str(verification.get("confirmation_card", "")))
    if not verification.get("passed_tier1"):
        classes = ((verification.get("tier1_report") or {})
                   .get("convicting_classes") or [])
        # 稀疏探针已按解析下界绕过时，U-A1（calib_envelope）只是对同一批 8 个
        # 稀疏样本的重复检出，不构成物理证伪：放行，继续进入 solve_custom_map。
        # 仅当触发类别恰好只有 U-A1 时放行；任何语义/矛盾类（U-A2、U-C1 等）
        # 或未发生稀疏绕过的路径仍照常拒识。response["sparse_probe_bypass"]
        # 记录的是绕过详情 dict，故按真值判断而非 `is True`。
        if (response.get("sparse_probe_bypass")
                and set(classes) == {"U-A1"}):
            response["sparse_probe_ua1_tolerated"] = True
        else:
            response["status"] = "infeasible"
            response["user_summary"] = (
                "Tier-1 证伪电池发现候选规约与任务不一致，未进入求解。" +
                (" 触发类别：%s。" % "、".join(classes) if classes else ""))
            response["timings_ms"]["total"] = round(
                (time.perf_counter() - started) * 1000.0, 3)
            return response

    active_semantic = verification.get("repaired_semantic_spec") or working_semantic
    active_grounded = (verification.get("repaired_grounded_spec")
                       or grounding.get("grounded_spec"))

    if not solve:
        response["status"] = "verified_ready"
        response["user_summary"] = (
            "任务解析、动态标定门控与两级验证均已通过，规约已就绪；本次未执行求解。")
        response["timings_ms"]["total"] = round(
            (time.perf_counter() - started) * 1000.0, 3)
        return response

    # ---- 分组解耦求解 + 全图联合闭环验证 ----
    solve_started = time.perf_counter()
    try:
        solved = solve_custom_map(
            spec, allocation, active_grounded, live_calib, tactical=tactical,
            fidelity=fidelity, executor=executor, bo_budget=bo_budget,
            T=T, seed=seed, alloc_method=alloc_method)
    except Exception as exc:  # noqa: BLE001 - 求解异常转为可审计失败
        solved = {"passed": False, "best_strategy": None, "best_params": {},
                  "group_strategies": {}, "metrics": {}, "violations": [],
                  "total_evals": 0, "error": str(exc), "replay": None}
    response["timings_ms"]["solve"] = round(
        (time.perf_counter() - solve_started) * 1000.0, 3)
    response["downstream"] = solved
    response["replay"] = solved.get("replay")

    if solved.get("passed"):
        response["status"] = "solved"
        m = solved.get("metrics") or {}
        response["user_summary"] = (
            "自定义地图求解通过：捕获 %s/%s，用时 %.1f s；编组策略：%s。"
            % (m.get("captured_count", 0), m.get("total_targets", 0),
               float(m.get("capture_time", 0.0)),
               ", ".join("%s→%s" % (tid, cfg.get("strategy"))
                         for tid, cfg in (solved.get("group_strategies") or {}).items())))
    else:
        response["status"] = "solve_failed"
        response["user_summary"] = (
            "上游认证已通过，但下游求解未满足全部约束；残余违约：%s。"
            % (solved.get("violations") or "未捕获/指标超界"))

    response["timings_ms"]["total"] = round(
        (time.perf_counter() - started) * 1000.0, 3)
    return response


__all__ = [
    "estimate_otter_time_lower_bound",
    "extract_tactical_directives",
    "micro_calibrate_map",
    "run_sandbox_mission",
    "solve_custom_map",
]
