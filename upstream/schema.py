# -*- coding: utf-8 -*-
"""上游统一数据契约与 SpecState 容器（预留后续多轮增量修改扩展位）。"""


def normalize_semantic_spec(raw):
    """规范化上游语义规约，保证字段齐全、过滤白名单外谓词至 unmeasurable。"""
    raise NotImplementedError


def normalize_assertions(raw):
    """规范化 Pass 1/Pass 2 表面断言表，供 Binding-Consistent Gate 与 Tier-1 电池使用。"""
    raise NotImplementedError


def make_spec_state(mission_text, scenario, fidelity, executor,
                    semantic_spec, grounded_spec, assertions,
                    revision=1, history=None):
    """构造持久化 SpecState（为后续多轮增量编辑预留 revision/history 接口）。"""
    raise NotImplementedError
