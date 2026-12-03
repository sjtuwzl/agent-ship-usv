# -*- coding: utf-8 -*-
"""确定性标定落地与物理边界门控（封装 downstream.grounder 与 downstream.diagnose）。"""


def load_calib(fidelity="B2", executor="ideal"):
    """加载并缓存 ship_code/data/ 下的官方标定档案。"""
    raise NotImplementedError


def ground_and_gate(semantic_spec, calib, scenario):
    """按当前环境标定档案落地语义规约，并执行单维/联合静态物理可行域门控。"""
    raise NotImplementedError
