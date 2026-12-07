# -*- coding: utf-8 -*-
"""自定义战术地图数据结构、规范化校验与内置复杂预设。

地图本身是一个可直接 JSON 序列化 / 反序列化的 dict::

    {
        "name": str,
        "world": [xmin, xmax, ymin, ymax],
        "usvs": [{"id": 1, "x": 25.0, "y": 40.0,
                  "heading": 0.0, "v_max": 4.0}, ...],
        "targets": [{"id": "T1", "x": 115.0, "y": 110.0,
                     "heading": 15.0, "v": 1.5,
                     "policy": "greedy"}, ...],
        "obstacles": [{"id": "O1", "x": 75.0, "y": 90.0, "r": 12.0}, ...],
    }

本模块只依赖标准库与项目根目录 ``config``，不引用任何 ship_code 之外的路径。
"""
import copy
import json
import math
import os
import re

import config

#: MapSpec 在运行时就是普通 dict，单独命名以便类型标注与文档引用。
MapSpec = dict

POLICIES = ("straight", "greedy", "patrol")
MIN_WORLD_SPAN = 80.0
DEFAULT_WORLD = [0.0, 180.0, 0.0, 180.0]
DEFAULT_USV_V_MAX = 4.0
DEFAULT_TARGET_V = 1.2
DEFAULT_OBSTACLE_R = 8.0
CLEARANCE = 3.0

_TARGET_ID_RE = re.compile(r"^T\d+$")
_OBSTACLE_ID_RE = re.compile(r"^O\d+$")
_EPS = 1e-9


# ----------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------
def _finite_float(value, default=None):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(v):
        return default
    return float(v)


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _positive_int(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return int(value) if value > 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value - round(value)) > 1e-9:
            return None
        value = int(round(value))
        return value if value > 0 else None
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit():
            v = int(s)
            return v if v > 0 else None
    return None


def _norm_heading(value, default=0.0):
    h = _finite_float(value, default)
    return float(h % 360.0)


def _world_tuple(world):
    return (float(world[0]), float(world[1]), float(world[2]), float(world[3]))


def _inside_world(x, y, world, eps=_EPS):
    xmin, xmax, ymin, ymax = _world_tuple(world)
    return (xmin - eps <= x <= xmax + eps and
            ymin - eps <= y <= ymax + eps)


def _clear_of_obstacles(x, y, obstacles, clearance=0.0, eps=1e-7):
    for obs in obstacles:
        need = float(obs["r"]) + float(clearance)
        if math.hypot(x - obs["x"], y - obs["y"]) < need - eps:
            return False
    return True


def _safe_candidate(x, y, world, obstacles, clearance, original=None):
    """候选点是否在世界内且不与任何障碍物重叠。"""
    if not _inside_world(x, y, world):
        return False
    return _clear_of_obstacles(x, y, obstacles, clearance)


def _push_out_of_obstacles(x, y, world, obstacles, clearance, label, warnings):
    """把落在障碍物内部的点沿径向推到 ``obs.r + clearance`` 外。

    优先沿当前径向推出；若推出点越界或落进另一座障碍物，则在圆周上搜索
    最近的安全点。返回 (x, y, moved)。
    """
    if not obstacles:
        return float(x), float(y), False

    x = float(x)
    y = float(y)
    xmin, xmax, ymin, ymax = _world_tuple(world)
    cxw = 0.5 * (xmin + xmax)
    cyw = 0.5 * (ymin + ymax)
    moved = False

    for _ in range(8):
        hit = None
        for obs in obstacles:
            d = math.hypot(x - obs["x"], y - obs["y"])
            if d < float(obs["r"]) + clearance - _EPS:
                hit = (obs, d)
                break
        if hit is None:
            break

        obs, d = hit
        needed = float(obs["r"]) + clearance
        if d > 1e-6:
            base = math.atan2(y - obs["y"], x - obs["x"])
        else:
            base = math.atan2(y - cyw, x - cxw)
            if abs(base) < 1e-9 and abs(x - cxw) < 1e-9 and abs(y - cyw) < 1e-9:
                base = 0.0

        best = None
        best_score = None
        # 从径向外推方向开始，左右各搜索 12 个方向，取离原位最近的安全点。
        for k in range(24):
            if k == 0:
                ang = base
            else:
                step = ((k + 1) // 2) * (2.0 * math.pi / 24.0)
                ang = base + step if (k % 2 == 1) else base - step
            px = float(obs["x"]) + (needed + 0.05) * math.cos(ang)
            py = float(obs["y"]) + (needed + 0.05) * math.sin(ang)
            if _safe_candidate(px, py, world, obstacles, clearance):
                score = math.hypot(px - x, py - y)
                if best_score is None or score < best_score:
                    best_score = score
                    best = (px, py)
        if best is None:
            # 世界太窄或障碍物贴边：退化为径向推出 + 边界裁剪。
            best = (float(obs["x"]) + needed * math.cos(base),
                    float(obs["y"]) + needed * math.sin(base))

        x = _clamp(float(best[0]), xmin, xmax)
        y = _clamp(float(best[1]), ymin, ymax)
        moved = True

    if moved:
        warnings.append("%s 初始位置落入障碍物内部，已自动外推至安全距离" % label)
    return x, y, moved


# ----------------------------------------------------------------------
# 规范化
# ----------------------------------------------------------------------
def normalize_map_spec(raw):
    """校验并规范化地图，返回新的 dict（不修改入参）。

    关键规则：
      - ``world`` 必须是 4 个有限浮点数，宽、高均 >= 80 m；
      - USV id 自动补齐为正整数，``heading`` 默认 0，``v_max`` 默认 4.0；
      - 目标 id 规范化为 ``T1`` / ``T2`` 形式，policy 限于
        straight / greedy / patrol，速度限幅 [0.2, 2.5]；
      - 障碍物 id 规范化为 ``O1`` 形式，半径限幅 [2.0, 35.0]；
      - 初始位置落入障碍物的 USV / 目标会沿径向推出，并写入 ``warnings``。
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("地图必须是 dict，实际为 %s" % type(raw).__name__)

    data = copy.deepcopy(raw)
    warnings = []

    # ---- world ----
    world_raw = data.get("world", DEFAULT_WORLD)
    if not isinstance(world_raw, (list, tuple)) or len(world_raw) != 4:
        raise ValueError("world 必须是 4 个浮点数 [xmin, xmax, ymin, ymax]")
    vals = [_finite_float(v, None) for v in world_raw]
    if any(v is None for v in vals):
        raise ValueError("world 含非法数值：%r" % (world_raw,))
    xmin, xmax, ymin, ymax = vals
    if abs(xmax - xmin) < _EPS or abs(ymax - ymin) < _EPS:
        raise ValueError("world 宽高不能为 0")
    if xmax < xmin:
        xmin, xmax = xmax, xmin
        warnings.append("world 的 x 轴范围顺序已自动纠正")
    if ymax < ymin:
        ymin, ymax = ymax, ymin
        warnings.append("world 的 y 轴范围顺序已自动纠正")
    if xmax - xmin < MIN_WORLD_SPAN or ymax - ymin < MIN_WORLD_SPAN:
        raise ValueError("world 宽/高必须均 >= %.0f m（当前 %.1f x %.1f）"
                         % (MIN_WORLD_SPAN, xmax - xmin, ymax - ymin))
    world = [float(xmin), float(xmax), float(ymin), float(ymax)]

    # ---- obstacles（先解析，供后面做位置清理） ----
    obstacles_raw = data.get("obstacles")
    if obstacles_raw is None:
        obstacles_raw = []
    if not isinstance(obstacles_raw, (list, tuple)):
        raise ValueError("obstacles 必须是列表")
    obstacles = []
    used_obs_ids = set()
    for i, item in enumerate(obstacles_raw):
        if not isinstance(item, dict):
            raise ValueError("obstacles[%d] 必须是 dict" % i)
        ox = _finite_float(item.get("x"), None)
        oy = _finite_float(item.get("y"), None)
        if ox is None or oy is None:
            raise ValueError("obstacles[%d] 缺少合法坐标 x/y" % i)
        if not _inside_world(ox, oy, world):
            warnings.append("障碍物 %d 中心在 world 外，已裁剪到边界" % (i + 1))
        ox = _clamp(ox, world[0], world[1])
        oy = _clamp(oy, world[2], world[3])

        rid = item.get("id")
        rid = str(rid).strip() if rid is not None else ""
        if not _OBSTACLE_ID_RE.match(rid) or rid in used_obs_ids:
            rid = None
            n = 1
            while ("O%d" % n) in used_obs_ids:
                n += 1
            rid = "O%d" % n
        used_obs_ids.add(rid)

        r = _finite_float(item.get("r"), DEFAULT_OBSTACLE_R)
        r_clamped = _clamp(float(r), 2.0, 35.0)
        if abs(r_clamped - float(r)) > 1e-9:
            warnings.append("障碍物 %s 半径已限幅到 [2.0, 35.0]" % rid)
        obstacles.append({"id": rid, "x": float(ox), "y": float(oy),
                          "r": float(r_clamped)})

    # ---- USVs ----
    usvs_raw = data.get("usvs")
    if usvs_raw is None:
        usvs_raw = []
    if not isinstance(usvs_raw, (list, tuple)):
        raise ValueError("usvs 必须是列表")
    if not usvs_raw:
        raise ValueError("至少需要 1 艘 USV")
    usvs = []
    explicit_ids = []
    for i, item in enumerate(usvs_raw):
        if not isinstance(item, dict):
            raise ValueError("usvs[%d] 必须是 dict" % i)
        x = _finite_float(item.get("x"), None)
        y = _finite_float(item.get("y"), None)
        if x is None or y is None:
            raise ValueError("usvs[%d] 缺少合法坐标 x/y" % i)
        uid = _positive_int(item.get("id")) if "id" in item else None
        explicit_ids.append(uid)

        heading = _norm_heading(item.get("heading", 0.0))
        v_max = _finite_float(item.get("v_max"), DEFAULT_USV_V_MAX)
        v_max = _clamp(float(v_max), 0.8, 12.0)
        if not _inside_world(x, y, world):
            warnings.append("USV %s 初始位置在 world 外，已裁剪到边界"
                            % (uid if uid is not None else i + 1))
        x = _clamp(float(x), world[0], world[1])
        y = _clamp(float(y), world[2], world[3])
        usvs.append({
            "id": uid if uid is not None else 0,
            "x": float(x), "y": float(y),
            "heading": float(heading),
            "v_max": float(v_max),
        })

    used_ids = set()
    for u, uid in zip(usvs, explicit_ids):
        if uid is not None and uid not in used_ids:
            u["id"] = int(uid)
            used_ids.add(int(uid))
        else:
            u["id"] = 0
    next_id = 1
    for u in usvs:
        if u["id"] <= 0:
            while next_id in used_ids:
                next_id += 1
            u["id"] = int(next_id)
            used_ids.add(int(next_id))
        # 允许显式 id 不连续，但保证正整数且唯一；缺省时自然得到 1..N。
        if int(u["id"]) <= 0:
            raise ValueError("USV id 必须为正整数")

    # ---- targets ----
    targets_raw = data.get("targets")
    if targets_raw is None:
        targets_raw = []
    if not isinstance(targets_raw, (list, tuple)):
        raise ValueError("targets 必须是列表")
    if not targets_raw:
        raise ValueError("至少需要 1 个目标")
    targets = []
    used_tids = set()
    for i, item in enumerate(targets_raw):
        if not isinstance(item, dict):
            raise ValueError("targets[%d] 必须是 dict" % i)
        x = _finite_float(item.get("x"), None)
        y = _finite_float(item.get("y"), None)
        if x is None or y is None:
            raise ValueError("targets[%d] 缺少合法坐标 x/y" % i)
        if not _inside_world(x, y, world):
            warnings.append("目标 %d 初始位置在 world 外，已裁剪到边界" % (i + 1))
        x = _clamp(float(x), world[0], world[1])
        y = _clamp(float(y), world[2], world[3])

        tid_raw = item.get("id")
        tid = str(tid_raw).strip() if tid_raw is not None else ""
        if not _TARGET_ID_RE.match(tid) or tid in used_tids:
            n = 1
            while ("T%d" % n) in used_tids:
                n += 1
            tid = "T%d" % n
        used_tids.add(tid)

        policy = str(item.get("policy", "straight")).strip().lower()
        if policy not in POLICIES:
            warnings.append("目标 %s 的 policy=%r 非法，已回退为 straight"
                            % (tid, item.get("policy")))
            policy = "straight"

        v = _finite_float(item.get("v"), DEFAULT_TARGET_V)
        v_clamped = _clamp(float(v), 0.2, 2.5)
        if abs(v_clamped - float(v)) > 1e-9:
            warnings.append("目标 %s 速度已限幅到 [0.2, 2.5]" % tid)

        targets.append({
            "id": tid,
            "x": float(x), "y": float(y),
            "heading": float(_norm_heading(item.get("heading", 0.0))),
            "v": float(v_clamped),
            "policy": policy,
        })

    # ---- 清理初始位置：不能落在障碍物内部 ----
    for u in usvs:
        ux, uy, _m = _push_out_of_obstacles(
            u["x"], u["y"], world, obstacles, CLEARANCE,
            "USV %s" % u["id"], warnings)
        u["x"], u["y"] = float(ux), float(uy)
    for tg in targets:
        tx, ty, _m = _push_out_of_obstacles(
            tg["x"], tg["y"], world, obstacles, CLEARANCE,
            "目标 %s" % tg["id"], warnings)
        tg["x"], tg["y"] = float(tx), float(ty)

    name = str(data.get("name") or "自定义战术地图").strip() or "自定义战术地图"
    return {
        "name": name,
        "world": [float(v) for v in world],
        "usvs": usvs,
        "targets": targets,
        "obstacles": obstacles,
        "warnings": warnings,
    }


def validate_map_spec(map_spec):
    """返回 ``{"valid": bool, "errors": [...], "warnings": [...]}``。

    该函数不会抛异常：所有结构性错误都会被收集到 ``errors``，自动修正项
    会出现在 ``warnings`` 中。
    """
    errors = []
    warnings = []
    try:
        norm = normalize_map_spec(map_spec)
    except Exception as exc:  # noqa: BLE001 - 校验函数必须吞掉所有异常
        return {"valid": False, "errors": [str(exc)], "warnings": warnings}

    warnings = list(norm.get("warnings") or [])
    usv_ids = [u["id"] for u in norm["usvs"]]
    target_ids = [t["id"] for t in norm["targets"]]
    if len(set(usv_ids)) != len(usv_ids):
        errors.append("USV id 存在重复")
    if len(set(target_ids)) != len(target_ids):
        errors.append("目标 id 存在重复")
    for ent in norm["usvs"] + norm["targets"]:
        if not _inside_world(ent["x"], ent["y"], norm["world"]):
            errors.append("%s 不在 world 内" % ent.get("id"))
        if not _clear_of_obstacles(ent["x"], ent["y"], norm["obstacles"],
                                   CLEARANCE - 1e-6):
            errors.append("%s 仍与障碍物重叠" % ent.get("id"))
    return {"valid": not errors, "errors": errors, "warnings": warnings}


# ----------------------------------------------------------------------
# 文件读写
# ----------------------------------------------------------------------
def load_map_file(path):
    """从 JSON 文件读取地图并规范化。"""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return normalize_map_spec(raw)


def save_map_file(map_spec, path):
    """规范化后写入 JSON 文件（UTF-8，可读缩进），返回保存路径。"""
    norm = normalize_map_spec(map_spec)
    payload = {k: v for k, v in norm.items() if k != "warnings"}
    parent = os.path.dirname(os.path.abspath(str(path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


# ----------------------------------------------------------------------
# 三套内置复杂预设
# ----------------------------------------------------------------------
def _preset_island_dual():
    """岛礁双目标协同围捕：6 艇西侧南北两翼，2 目标东侧，3 岛礁中部走廊。"""
    return {
        "name": "岛礁双目标协同围捕",
        "world": [0.0, 180.0, 0.0, 180.0],
        "usvs": [
            {"id": 1, "x": 28.0, "y": 42.0, "heading": 0.0, "v_max": 4.0},
            {"id": 2, "x": 24.0, "y": 62.0, "heading": 0.0, "v_max": 4.0},
            {"id": 3, "x": 34.0, "y": 82.0, "heading": 0.0, "v_max": 4.0},
            {"id": 4, "x": 28.0, "y": 138.0, "heading": 0.0, "v_max": 4.0},
            {"id": 5, "x": 24.0, "y": 118.0, "heading": 0.0, "v_max": 4.0},
            {"id": 6, "x": 34.0, "y": 98.0, "heading": 0.0, "v_max": 4.0},
        ],
        "targets": [
            {"id": "T1", "x": 142.0, "y": 132.0, "heading": 205.0,
             "v": 1.5, "policy": "greedy"},
            {"id": "T2", "x": 142.0, "y": 48.0, "heading": 160.0,
             "v": 1.4, "policy": "straight"},
        ],
        "obstacles": [
            {"id": "O1", "x": 72.0, "y": 62.0, "r": 13.0},
            {"id": "O2", "x": 92.0, "y": 92.0, "r": 16.0},
            {"id": "O3", "x": 72.0, "y": 122.0, "r": 13.0},
        ],
    }


def _preset_strait_blockade():
    """海峡通道拦截围捕：4 艇西侧，1 高速横穿目标，4 岛礁留 32 m 航道。"""
    return {
        "name": "海峡通道拦截围捕",
        "world": [0.0, 180.0, 0.0, 180.0],
        "usvs": [
            {"id": 1, "x": 24.0, "y": 50.0, "heading": 0.0, "v_max": 4.0},
            {"id": 2, "x": 24.0, "y": 75.0, "heading": 0.0, "v_max": 4.0},
            {"id": 3, "x": 24.0, "y": 105.0, "heading": 0.0, "v_max": 4.0},
            {"id": 4, "x": 24.0, "y": 130.0, "heading": 0.0, "v_max": 4.0},
        ],
        "targets": [
            {"id": "T1", "x": 150.0, "y": 90.0, "heading": 180.0,
             "v": 1.8, "policy": "straight"},
        ],
        "obstacles": [
            {"id": "O1", "x": 70.0, "y": 60.0, "r": 14.0},
            {"id": "O2", "x": 70.0, "y": 120.0, "r": 14.0},
            {"id": "O3", "x": 112.0, "y": 60.0, "r": 14.0},
            {"id": "O4", "x": 112.0, "y": 120.0, "r": 14.0},
        ],
    }


def _preset_force_limited_seq():
    """兵力受限序贯转火：4 艇对 2 目标（N < 3M），先围近目标再转火远目标。"""
    return {
        "name": "兵力受限序贯转火",
        "world": [0.0, 180.0, 0.0, 180.0],
        "usvs": [
            {"id": 1, "x": 30.0, "y": 55.0, "heading": 0.0, "v_max": 4.0},
            {"id": 2, "x": 30.0, "y": 90.0, "heading": 0.0, "v_max": 4.0},
            {"id": 3, "x": 30.0, "y": 125.0, "heading": 0.0, "v_max": 4.0},
            {"id": 4, "x": 45.0, "y": 72.0, "heading": 0.0, "v_max": 4.0},
        ],
        "targets": [
            {"id": "T1", "x": 108.0, "y": 104.0, "heading": 215.0,
             "v": 1.35, "policy": "greedy"},
            {"id": "T2", "x": 152.0, "y": 42.0, "heading": 150.0,
             "v": 1.2, "policy": "straight"},
        ],
        "obstacles": [
            {"id": "O1", "x": 80.0, "y": 72.0, "r": 14.0},
            {"id": "O2", "x": 118.0, "y": 44.0, "r": 12.0},
        ],
    }


PRESET_MAPS = {
    "island_dual": normalize_map_spec(_preset_island_dual()),
    "strait_blockade": normalize_map_spec(_preset_strait_blockade()),
    "force_limited_seq": normalize_map_spec(_preset_force_limited_seq()),
}


def list_preset_maps():
    """返回全部内置预设键名（用于 UI 下拉框）。"""
    return list(PRESET_MAPS.keys())


def get_preset_map(name):
    """按名称取内置预设地图的深拷贝。"""
    key = str(name)
    if key not in PRESET_MAPS:
        raise KeyError("unknown preset map: %r (可选: %s)"
                       % (name, ", ".join(PRESET_MAPS.keys())))
    return copy.deepcopy(PRESET_MAPS[key])


# 便于外部按统一入口构造新地图
def make_map_spec(raw):
    """``normalize_map_spec`` 的语义化别名。"""
    return normalize_map_spec(raw)


__all__ = [
    "MapSpec",
    "POLICIES",
    "PRESET_MAPS",
    "get_preset_map",
    "list_preset_maps",
    "load_map_file",
    "make_map_spec",
    "normalize_map_spec",
    "save_map_file",
    "validate_map_spec",
]
