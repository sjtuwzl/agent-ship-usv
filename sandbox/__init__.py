# -*- coding: utf-8 -*-
"""sandbox：自定义战术地图、多目标任务分配与多 USV 闭环仿真实验包。

本包 100% 自包含在 ``ship_code/`` 内，仅复用项目根目录 ``config``、下游
``downstream.sim_core`` / ``downstream.controller`` / ``downstream.strategies``
与标准科学计算库，不引用任何 ship_code 之外的目录。
"""
from . import map_spec
from . import allocator
from . import sim_multi

from .map_spec import (
    MapSpec,
    PRESET_MAPS,
    POLICIES,
    get_preset_map,
    list_preset_maps,
    load_map_file,
    make_map_spec,
    normalize_map_spec,
    save_map_file,
    validate_map_spec,
)
from .allocator import allocate_tasks, compare_allocators
from .sim_multi import (
    detour_waypoint,
    obstacle_guard_command,
    rollout_map,
    _update_targets,
)
# 兼容旧名称（sim_multi 内保留别名；若被移除则回退到新名称）
_update_targets_with_obstacles = getattr(
    sim_multi, "_update_targets_with_obstacles", _update_targets)

# planner 为可选上层模块：尚未落地或依赖缺失时不影响本包其余功能
try:  # pragma: no cover - 取决于部署环境
    from . import planner
except ImportError:  # noqa: BLE001
    planner = None

__all__ = [
    "MapSpec",
    "POLICIES",
    "PRESET_MAPS",
    "allocate_tasks",
    "allocator",
    "compare_allocators",
    "detour_waypoint",
    "get_preset_map",
    "list_preset_maps",
    "load_map_file",
    "make_map_spec",
    "map_spec",
    "normalize_map_spec",
    "obstacle_guard_command",
    "planner",
    "rollout_map",
    "save_map_file",
    "sim_multi",
    "validate_map_spec",
    "_update_targets",
    "_update_targets_with_obstacles",
]
