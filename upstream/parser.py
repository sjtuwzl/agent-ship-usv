# -*- coding: utf-8 -*-
"""自由自然语言语义入口（场景识别 + 标定解耦版 CLARA + 表面断言表抽取）。"""


def infer_scenario(text, explicit_scenario=None):
    """从中文描述或显式参数推断目标机动场景（straight / greedy / cross / None）。"""
    raise NotImplementedError


def extract_surface_assertions(text):
    """不依赖 Pass 2 的轻量独立表面抽取（中英文数字+单位、方向与不可测线索）。"""
    raise NotImplementedError


def parse_mission(text, client=None, scenario=None, default_scenario="straight"):
    """解析自由中文任务描述，返回结构化 ParseResult（绝不让 LLM 猜测物理可行性）。"""
    raise NotImplementedError
