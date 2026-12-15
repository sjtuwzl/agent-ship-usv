# -*- coding: utf-8 -*-
"""可视化交互演示入口（纯标准库，零额外依赖，自动弹出浏览器界面）。

支持两种演示方式：
  1. 交互式 Web 演示台（推荐）：
       python demo_visual.py
     自动启动本地服务并在浏览器打开深海雷达演示台：输入自由中文 -> 实时生成策略 -> 播放 2D 围捕动画 + 4 阶段审计卡片 + 支持澄清续接与 B2/B3 切换。

  2. 单次一键生成并弹窗回放（同时导出离线可双击回放的 HTML）：
       python demo_visual.py "目标横穿过来，尽量省电，一分钟左右围住就行，安全第一" --fidelity B2 --budget 12
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config
from downstream import sim_env
from sandbox import allocator as sb_allocator
from sandbox import map_spec as sb_map_spec
from sandbox import planner as sb_planner
from upstream.mid_replan import run_mid_replan_case
from upstream.pipeline import run_mission
from upstream.refiner import refine_mission, rollback_spec_state

_PRESETS = [
    ("B2 贪心躲避 + 多目标 + 防撞", "B2", "ideal",
     "目标会主动贪心躲避，要求七十秒内抓住，队形尽量铺开，安全间距第一，千万别撞船"),
    ("B2 横穿 + 省电 + 一分钟左右", "B2", "ideal",
     "目标横穿过来，尽量省电，一分钟左右围住就行，安全第一"),
    ("B3 跨环境物理越界拦截", "B3", "ideal",
     "目标直线逃跑，90秒内抓住，但艇间最小安全间距全程不能低于8.5米"),
    ("不可测要求显式拒识（80分贝）", "B2", "ideal",
     "要求静音航行，水下噪声不能超过80分贝，同时尽快合围"),
    ("歧义指令主动追问澄清", "B2", "ideal",
     "就按上次咱们商量好的老方案抓吧"),
]


def _parse_seeds(text):
    out = []
    for piece in str(text or "").replace(";", ",").split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            out.append(int(piece))
        except ValueError:
            continue
    return tuple(out) if out else (0, 1, 2)


def _record_replays(resp, fidelity, executor, eval_seeds):
    replays = []
    dn = resp.get("downstream") or {}
    best_strat = dn.get("best_strategy")
    best_params = dn.get("best_params")
    resolved_scn = resp.get("scenario") or "straight"
    if best_strat and isinstance(best_params, dict):
        for sd in tuple(eval_seeds):
            rec = sim_env.rollout(
                resolved_scn,
                int(sd),
                best_params,
                strategy=best_strat,
                fidelity=fidelity,
                executor=executor,
                record_frames=True,
                frame_every_s=0.2,
            )
            replays.append({
                "seed": int(sd),
                "captured": bool(rec.get("captured")),
                "capture_time": round(float(rec.get("capture_time", 0.0)), 2),
                "min_pair_dist": round(float(rec.get("min_pair_dist", 0.0)), 2),
                "min_target_dist": round(float(rec.get("min_target_dist", 0.0)), 2),
                "target_collision_steps": int(rec.get("target_collision_steps", 0)),
                "target_safe_dist": float(rec.get("target_safe_dist", 3.8)),
                "sector_gap": round(float(rec.get("sector_gap", 0.0)), 1),
                "path_length": round(float(rec.get("path_length", 0.0)), 1),
                "collision_steps": int(rec.get("collision_steps", 0)),
                "world": rec.get("world", [0, 150, 0, 150]),
                "capture_r": float(rec.get("capture_r", 15.0)),
                "capture_sectors": int(rec.get("capture_sectors", 4)),
                "capture_hold": float(rec.get("capture_hold", 3.0)),
                "frames": rec.get("frames", []),
            })
    return replays


def _log_bo_debug(tag, summary):
    """在服务端日志打印一行紧凑的 BO 健康度摘要（不影响 UI JSON 契约）。"""
    if not isinstance(summary, dict):
        return

    def _val(key):
        val = summary.get(key)
        return "-" if val is None else str(val)

    def _num(key):
        val = summary.get(key)
        if val is None:
            return "-"
        try:
            return format(float(val), ".3f")
        except (TypeError, ValueError):
            return str(val)

    print(
        f"[{tag}] BO Debug: searcher={_val('searcher')} "
        f"first_safe_eval={_val('first_safe_eval')} "
        f"n_safe={_val('n_safe')} n_evals={_val('n_evals')} "
        f"n_eic_steps={_val('n_eic_steps')} "
        f"mean_p_safe={_num('mean_p_safe')} mean_ls={_num('mean_ls')}"
    )


def run_with_replay(text, fidelity="B2", executor="ideal", scenario=None,
                    bo_budget=12, eval_seeds=(0, 1, 2), solve=True):
    """运行完整主干，并为胜出策略录制逐帧 2D 闭环围捕轨迹。"""
    resp = run_mission(
        text,
        fidelity=fidelity,
        executor=executor,
        scenario=scenario,
        solve=solve,
        bo_budget=int(bo_budget),
        eval_seeds=tuple(eval_seeds),
        enable_tier2_judge=False,
        default_scenario="straight",
    )
    replays = _record_replays(resp, fidelity, executor, eval_seeds)
    return {
        "mission_text": text,
        "response": resp,
        "replays": replays,
        "config": {
            "fidelity": fidelity,
            "executor": executor,
            "scenario": scenario or "auto",
            "budget": int(bo_budget),
            "seeds": list(eval_seeds),
            "solve": bool(solve),
        },
    }


def _mid_replan_payload(res, fidelity="B2"):
    """把 run_mid_replan_case 的结果包装成前端标准可播放 payload（双 replay 槽位 + 重规划摘要）。"""
    t_switch = float(res.get("t_switch", 16.0))
    seed = int(res.get("seed", 0))
    frames_r = res.get("frames_replan") or []
    frames_b = res.get("frames_baseline") or []
    seg1 = res.get("seg1_metrics") or {}
    m_r = res.get("replan_seg2_metrics") or {}
    m_b = res.get("baseline_seg2_metrics") or {}
    new_thr = dict(res.get("new_thresholds") or {})
    safe_dist = float(config.SIM.get("target_safe_dist", 3.8))
    world = list(config.SIM.get("world", (0.0, 150.0, 0.0, 150.0)))

    def _seg_val(metrics, key):
        try:
            return float(metrics.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _mk_replay(label, frames, seg2):
        last = frames[-1] if frames else {}
        captured = bool(last.get("captured", seg2.get("captured", False)))
        mp = min(_seg_val(seg1, "min_pair_dist"), _seg_val(seg2, "min_pair_dist"))
        mt = min(_seg_val(seg1, "min_target_dist"), _seg_val(seg2, "min_target_dist"))
        return {
            "seed": seed,
            "label": label,
            "t_switch": t_switch,
            "captured": captured,
            "capture_time": round(float(last.get("t", seg2.get("capture_time", 0.0)) or 0.0), 2),
            "min_pair_dist": round(mp, 2),
            "min_target_dist": round(mt, 2),
            "target_collision_steps": int(seg2.get("target_collision_steps", 0) or 0),
            "target_safe_dist": safe_dist,
            "sector_gap": round(_seg_val(seg2, "sector_gap"), 1),
            "path_length": round(_seg_val(seg1, "path_length") + _seg_val(seg2, "path_length"), 1),
            "collision_steps": (int(seg1.get("collision_steps", 0) or 0)
                                + int(seg2.get("collision_steps", 0) or 0)),
            "world": world,
            "capture_r": float(config.SIM.get("capture_r", 15.0)),
            "capture_sectors": int(config.SIM.get("capture_sectors", 4)),
            "capture_hold": float(config.SIM.get("capture_hold", 3.0)),
            "frames": frames,
        }

    replays = [
        _mk_replay(f"Seed {seed} · 重规划路线", frames_r, m_r),
        _mk_replay(f"Seed {seed} · 不重规划反事实基线", frames_b, m_b),
    ]

    min_pair_r = _seg_val(m_r, "min_pair_dist")
    min_pair_b = _seg_val(m_b, "min_pair_dist")
    min_tg_r = _seg_val(m_r, "min_target_dist")
    min_tg_b = _seg_val(m_b, "min_target_dist")
    gain = min_pair_r - min_pair_b
    new_pair_thr = new_thr.get("min_pair_dist")

    warnings = []
    if int(m_r.get("collision_steps", 0) or 0) > 0:
        warnings.append("后半程存在 {} 步碰撞".format(int(m_r.get("collision_steps", 0))))
    if min_tg_r < 2.0 - 1e-6:
        warnings.append("后半程距目标最近 {:.2f} m，低于 2.0 m 安全线".format(min_tg_r))
    if new_pair_thr is not None and min_pair_r < float(new_pair_thr) - 1e-6:
        warnings.append("后半程最小间距 {:.2f} m 低于新规约阈值 {:.2f} m".format(
            min_pair_r, float(new_pair_thr)))
    if not res.get("replan_passed_new_spec", False):
        warnings.append("在线重规划结果未完全满足中途新规约")

    worst_ok = (
        int(m_r.get("collision_steps", 0) or 0) == 0
        and min_tg_r >= 2.0 - 1e-6
        and bool(res.get("replan_passed_new_spec", False))
    )
    worst = {
        "captured": bool(m_r.get("captured", False)),
        "min_pair_dist": round(min_pair_r, 2),
        "min_target_dist": round(min_tg_r, 2),
        "collision_steps": int(m_r.get("collision_steps", 0) or 0),
        "target_collision_steps": int(m_r.get("target_collision_steps", 0) or 0),
    }

    summary = {
        "scenario": res.get("scenario"),
        "fidelity": res.get("fidelity", fidelity),
        "seed": seed,
        "t_switch": t_switch,
        "mission_initial": res.get("mission_initial", ""),
        "mission_mid": res.get("mission_mid", ""),
        "diff_summary": res.get("diff_summary", ""),
        "initial_strategy": res.get("initial_strategy"),
        "replan_strategy": res.get("replan_strategy"),
        "replan_ms": res.get("replan_ms"),
        "replan_passed_new_spec": bool(res.get("replan_passed_new_spec", False)),
        "new_thresholds": new_thr,
        "seg1_metrics": seg1,
        "replan_seg2_metrics": m_r,
        "baseline_seg2_metrics": m_b,
        "min_pair_gain": round(gain, 2),
    }

    solved = bool(m_r.get("captured", False)) and bool(res.get("replan_passed_new_spec", False))
    confirm = (
        "【中途动态重规划演练】\n"
        f"初始任务：{res.get('mission_initial', '')}\n"
        f"中途新指令：{res.get('mission_mid', '')}\n"
        f"切换时刻：{t_switch:.1f} s ｜ 前段策略：{res.get('initial_strategy') or '-'} → 后段策略：{res.get('replan_strategy') or '-'}\n"
        f"在线重规划耗时：{float(res.get('replan_ms', 0.0) or 0.0):.1f} ms ｜ 新规约判定：{'PASS' if res.get('replan_passed_new_spec') else 'FAIL'}\n"
        f"后半程最小间距：基线 {min_pair_b:.2f} m → 重规划 {min_pair_r:.2f} m（{gain:+.2f} m）"
    )

    return {
        "mission_text": "{} → {}".format(res.get("mission_initial", ""), res.get("mission_mid", "")),
        "response": {
            "status": "solved" if solved else "solve_failed",
            "user_summary": "中途重规划演练：{} → {}，切换时刻 {:.1f} s。".format(
                res.get("initial_strategy") or "-", res.get("replan_strategy") or "-", t_switch),
            "parse": {
                "status": "mid_replan",
                "scenario": res.get("scenario"),
                "scenario_source": "中途动态重规划演练",
                "reason": "跳过 t=0 全量求解，在 s(t_switch) 快照上做在线残余时间重规划。",
                "semantic_spec": {"constraints": [], "priority": [], "unmeasurable": []},
            },
            "grounding": None,
            "verification": None,
            "confirmation_card": confirm,
            "timings_ms": {
                "total": res.get("replan_ms", 0.0),
                "parse": 0.0,
                "grounding": 0.0,
                "verification": 0.0,
                "solve": res.get("replan_ms", 0.0),
            },
            "downstream": {
                "best_strategy": res.get("replan_strategy"),
                "best_params": {},
                "metrics": dict(m_r),
                "thresholds": new_thr,
                "worst_seed_metrics": worst,
                "worst_seed_passed": bool(worst_ok),
                "safety_warnings": warnings,
                "total_evals": "-",
                "attribution": None,
            },
        },
        "replays": replays,
        "mid_replan_summary": summary,
        "config": {
            "fidelity": fidelity,
            "executor": "ideal",
            "scenario": res.get("scenario") or "greedy",
            "budget": 10,
            "seeds": [seed],
            "solve": True,
        },
    }


def _sandbox_view_html():
    return """
<div class="layout" id="sandboxView" style="display:none;">
  <div class="left-col">
    <div class="card">
      <h2>
        <span>🗺️ 自定义地图预设与导入导出</span>
        <span class="pill" id="sbCountBadge">6 USV · 2 目标 · 3 障碍</span>
      </h2>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
        <button class="btn-secondary active" onclick="sbLoadPreset('island_dual')">岛礁双目标 (6v2)</button>
        <button class="btn-secondary" onclick="sbLoadPreset('strait_blockade')">海峡通道拦截 (4v1)</button>
        <button class="btn-secondary" onclick="sbLoadPreset('force_limited_seq')">兵力受限转火 (4v2)</button>
        <button class="btn-secondary" onclick="sbClearMap()">清空画布</button>
      </div>
      <div style="display:flex;gap:6px;margin-top:8px;">
        <button class="btn-secondary" style="flex:1;" onclick="sbExportJson()">导出地图 JSON</button>
        <button class="btn-secondary" style="flex:1;" onclick="document.getElementById('sbImportFile').click()">导入地图 JSON</button>
        <input id="sbImportFile" type="file" accept=".json" style="display:none;" onchange="sbImportJson(event)" />
      </div>
    </div>

    <div class="card">
      <h2>✏️ 画布交互编辑工具（直接点选/拖拽右侧画布）</h2>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;" id="sbToolBar">
        <button class="btn-secondary active" data-tool="usv" onclick="sbSetTool('usv')">+ 放置 USV</button>
        <button class="btn-secondary" data-tool="target" onclick="sbSetTool('target')">+ 放置目标船</button>
        <button class="btn-secondary" data-tool="obs" onclick="sbSetTool('obs')">+ 拖拽画障碍</button>
        <button class="btn-secondary" data-tool="del" onclick="sbSetTool('del')">× 删除元素</button>
      </div>
      <div class="controls-grid" style="margin-top:8px;">
        <label class="field">新目标逃逸模式
          <select id="sbTgPolicy">
            <option value="greedy">greedy（主动躲避）</option>
            <option value="straight">straight（直线航行）</option>
            <option value="patrol">patrol（大圆巡航）</option>
          </select>
        </label>
        <label class="field">新目标航速 (m/s)
          <input id="sbTgSpeed" type="number" step="0.1" min="0.4" max="2.4" value="1.5" />
        </label>
      </div>
      <div style="font-size:11px;color:var(--muted);margin-top:6px;" id="sbToolHint">
        当前工具：点击画布空白处放置我方 USV（自动递增编号）。
      </div>
    </div>

    <div class="card">
      <h2>🎯 自由自然语言围捕指令与分配引擎</h2>
      <textarea id="sbMissionInput" placeholder="输入围捕指令，例如：1号必须追T1，120秒内把两个目标都围住，安全第一，别撞船">1号必须追T1，120秒内把两个目标都围住，安全第一，别撞船</textarea>
      <div style="display:flex;flex-direction:column;gap:4px;margin-top:6px;">
        <button class="preset-btn" onclick="sbPickSample('island_dual','1号必须追T1，120秒内把两个目标都围住，安全第一，别撞船')">
          <span class="pt">示例 1：岛礁双目标 + 局部硬指派 (1号→T1)</span>
          <span class="pq">「1号必须追T1，120秒内把两个目标都围住，安全第一，别撞船」</span>
        </button>
        <button class="preset-btn" onclick="sbPickSample('force_limited_seq','先抓东边那艘，140秒内全部围住，保持安全间距，千万别撞礁石')">
          <span class="pt">示例 2：4 艇追 2 目标 · 优先级序贯自动转火</span>
          <span class="pq">「先抓东边那艘，140秒内全部围住，保持安全间距，千万别撞礁石」</span>
        </button>
        <button class="preset-btn" onclick="sbPickSample('strait_blockade','要求静音航行，水下噪声不超过80分贝，尽快合围')">
          <span class="pt">示例 3：自定义地形下的不可测概念显式拒识</span>
          <span class="pq">「要求静音航行，水下噪声不超过80分贝，尽快合围」</span>
        </button>
      </div>
      <div class="controls-grid">
        <label class="field">传统分配算法（谁追谁）
          <select id="sbAllocSel">
            <option value="milp">MILP 全局最优（支持硬指派）</option>
            <option value="hungarian">Hungarian 槽位防交叉</option>
            <option value="greedy">Greedy 就近贪心对照</option>
          </select>
        </label>
        <label class="field">物理保真度
          <select id="sbFidelitySel">
            <option value="B2">B2（名义运动学）</option>
            <option value="B3">B3（延迟+丢包+噪声）</option>
          </select>
        </label>
        <label class="field">底层执行器
          <select id="sbExecutorSel" onchange="sbOnExecChange()">
            <option value="ideal">ideal（一阶运动学）</option>
            <option value="pid_aw_lpf">pid_aw_lpf（Nomoto 抗饱和）</option>
            <option value="otter">otter（Fossen 6-DOF 欠驱动 + 海流）</option>
          </select>
        </label>
        <label class="field">BO 预算（每策略）
          <input id="sbBudgetInp" type="number" min="4" max="25" value="8" />
        </label>
      </div>
      <div id="sbExecNote" style="display:none;margin-top:6px;font-size:11px;color:var(--amber);">
        提示：二阶 Nomoto 执行器下微标定 + 分组优化约需 20~35 秒，请耐心等待。
      </div>
      <div style="display:flex;gap:8px;margin-top:10px;">
        <button class="btn-secondary" style="flex:1;padding:9px;" onclick="sbPreviewAlloc()">预览任务分配</button>
        <button class="btn-primary" id="sbRunBtn" style="flex:1.6;margin-top:0;" onclick="sbRunMission()">微标定并生成方案</button>
      </div>
      <div class="spinner" id="sbSpinner">正在执行在线微标定 → 静态门控 → Tier-1 证伪 → 多目标闭环求解（约 6~12 秒）...</div>
    </div>
  </div>

  <div class="right-col">
    <div class="card">
      <h2>
        <span id="sbStageTitle">自定义战术沙盘 · 编辑态（点击画布添加/删除元素）</span>
        <span id="sbBadge" class="badge b-info">地图编辑中</span>
      </h2>
      <div class="stage-wrap">
        <div class="canvas-box">
          <canvas id="sbCanvas" width="600" height="600" style="width:100%;height:auto;aspect-ratio:1/1;display:block;border-radius:6px;cursor:crosshair;"></canvas>
          <div class="hud-row">
            <div class="hud"><div class="k">仿真时间</div><div class="v" id="sbHudT">0.0 s</div></div>
            <div class="hud"><div class="k">捕获进度</div><div class="v" id="sbHudCap">0 / 0</div></div>
            <div class="hud"><div class="k">最小艇间距</div><div class="v" id="sbHudSep">-</div></div>
            <div class="hud"><div class="k">距目标最近</div><div class="v" id="sbHudTg">-</div></div>
            <div class="hud"><div class="k">距障碍净空</div><div class="v" id="sbHudObs">-</div></div>
          </div>
          <div class="player-bar" id="sbPlayerBar" style="display:none;">
            <button class="btn-secondary active" id="sbPlayBtn" onclick="sbTogglePlay()">暂停</button>
            <button class="btn-secondary" onclick="sbRestartAnim()">重播</button>
            <input type="range" id="sbScrubber" min="0" max="0" value="0" oninput="sbScrubTo(this.value)" />
            <span id="sbSpeedBtns" style="display:flex;gap:4px;">
              <button class="btn-secondary" data-spd="1" onclick="sbSetSpeed(1)">1×</button>
              <button class="btn-secondary active" data-spd="2" onclick="sbSetSpeed(2)">2×</button>
              <button class="btn-secondary" data-spd="4" onclick="sbSetSpeed(4)">4×</button>
              <button class="btn-secondary" data-spd="8" onclick="sbSetSpeed(8)">8×</button>
            </span>
            <button class="btn-secondary" style="border-color:var(--amber);color:var(--amber);" onclick="sbBackToEdit()">返回编辑地图</button>
          </div>
          <div class="legend">
            <span><i class="lg-dot" style="background:#38bdf8;"></i>我方 USV</span>
            <span><i class="lg-dot" style="background:#f87171;"></i>目标船（红虚圈=15m捕获圈）</span>
            <span><i class="lg-dot" style="background:#64748b;"></i>圆形岛礁（橙虚圈=避障缓冲）</span>
            <span><i class="lg-dot" style="background:#34d399;"></i>虚线=当前任务分配编组</span>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:12px;">
          <div class="card" style="background:#0a1829;">
            <h2>① 传统分配引擎对比（MILP vs Hungarian vs Greedy）</h2>
            <div class="kv-list" id="sbAllocSummary" style="margin-bottom:6px;font-size:12px;">点击「预览任务分配」或「生成方案」查看。</div>
            <table class="mtbl" id="sbAllocTable">
              <thead><tr><th>算法</th><th>模式</th><th>总代价</th><th>航线交叉</th><th>耗时</th></tr></thead>
              <tbody><tr><td colspan="5" style="color:var(--muted);">暂无分配结果</td></tr></tbody>
            </table>
          </div>

          <div class="card" style="background:#0a1829;">
            <h2>② 在线微标定 + 静态门控 + Tier-1 证伪确认卡</h2>
            <div class="kv-list" id="sbGateBox" style="margin-bottom:6px;font-size:12px;">等待运行</div>
            <pre class="card-pre" id="sbConfirmCard">暂无规约确认卡</pre>
          </div>

          <div class="card" style="background:#0a1829;">
            <h2>③ 多目标避障闭环指标明细</h2>
            <div class="kv-list" id="sbMetricsBox" style="font-size:12px;">等待求解</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>
"""


def _sandbox_view_script():
    return """
// ==================== 自定义战术沙盘前端控制器 ====================
let sbInitialized = false;
let sbMap = null;
let sbTool = "usv";
let sbDraggingObs = null;
let sbPreviewAllocation = null;
let sbReplay = null;
let sbMode = "edit"; // "edit" | "play"
let sbPlaying = false;
let sbFrameIdx = 0;
let sbSpeedMult = 2;
let sbLastTs = 0;
let sbAccMs = 0;
const SB_COLORS = ["#38bdf8", "#34d399", "#a78bfa", "#f472b6", "#facc15", "#2dd4bf", "#fb923c", "#60a5fa"];

function switchAppMode(mode) {
  const isSb = (mode === "sandbox");
  document.getElementById("standardView").style.display = isSb ? "none" : "grid";
  document.getElementById("sandboxView").style.display = isSb ? "grid" : "none";
  document.getElementById("btnModeStd").classList.toggle("active", !isSb);
  document.getElementById("btnModeSb").classList.toggle("active", isSb);
  document.getElementById("modePill").textContent = isSb ? "自定义多目标战术沙盘" : "自包含主干 ship_code";
  if (isSb && !sbInitialized) {
    sbInitialized = true;
    sbInitCanvasEvents();
    sbLoadPreset("island_dual");
    requestAnimationFrame(sbAnimLoop);
  }
}

function sbClone(x) { return JSON.parse(JSON.stringify(x)); }

function sbWorld() { return (sbMap && sbMap.world) || [0, 180, 0, 180]; }

function sbToPx(x, y, world) {
  const c = document.getElementById("sbCanvas");
  const pad = 26, W = c.width - 2 * pad, H = c.height - 2 * pad;
  const [x0, x1, y0, y1] = world;
  return [pad + ((x - x0) / (x1 - x0)) * W, c.height - pad - ((y - y0) / (y1 - y0)) * H];
}

function sbFromPx(clientX, clientY) {
  const c = document.getElementById("sbCanvas");
  const rect = c.getBoundingClientRect();
  const px = (clientX - rect.left) * (c.width / rect.width);
  const py = (clientY - rect.top) * (c.height / rect.height);
  const pad = 26, W = c.width - 2 * pad, H = c.height - 2 * pad;
  const [x0, x1, y0, y1] = sbWorld();
  const wx = x0 + ((px - pad) / W) * (x1 - x0);
  const wy = y0 + ((c.height - pad - py) / H) * (y1 - y0);
  return [Math.max(x0 + 4, Math.min(x1 - 4, wx)), Math.max(y0 + 4, Math.min(y1 - 4, wy))];
}

function sbUpdateCountBadge() {
  if (!sbMap) return;
  document.getElementById("sbCountBadge").textContent =
    `${sbMap.usvs.length} USV · ${sbMap.targets.length} 目标 · ${sbMap.obstacles.length} 障碍`;
}

function sbLoadPreset(name) {
  const src = (SB_PRESETS && SB_PRESETS[name]) ? SB_PRESETS[name] : null;
  if (!src) return;
  sbMap = sbClone(src);
  sbPreviewAllocation = null;
  sbReplay = null;
  sbBackToEdit();
  sbUpdateCountBadge();
  sbDrawEdit();
  if (SERVER_MODE) sbPreviewAlloc();
}

function sbClearMap() {
  sbMap = { name: "custom_empty", world: [0, 180, 0, 180], usvs: [], targets: [], obstacles: [] };
  sbPreviewAllocation = null;
  sbReplay = null;
  sbBackToEdit();
  sbUpdateCountBadge();
  sbDrawEdit();
}

function sbSetTool(t) {
  sbTool = t;
  document.querySelectorAll("#sbToolBar button").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
  const hints = {
    usv: "当前工具：点击画布空白处放置我方 USV（自动递增编号）。",
    target: "当前工具：点击画布放置敌方目标船（使用下方逃逸模式与航速）。",
    obs: "当前工具：在画布上按下定圆心、拖动拉出半径后松手，生成圆形岛礁。",
    del: "当前工具：点击画布上任意 USV / 目标船 / 障碍物将其删除。",
  };
  document.getElementById("sbToolHint").textContent = hints[t] || "";
}

function sbPickSample(presetName, text) {
  sbLoadPreset(presetName);
  document.getElementById("sbMissionInput").value = text;
}

function sbOnExecChange() {
  const ex = document.getElementById("sbExecutorSel").value;
  const note = document.getElementById("sbExecNote");
  if (ex === "otter") {
    note.textContent = "提示：Fossen Otter 6-DOF 欠驱动 + 海流模型已启用动力学感知分配与轻量在线探针（约 25~50 秒），请耐心等待。";
    note.style.display = "block";
  } else if (ex === "pid_aw_lpf") {
    note.textContent = "提示：二阶 Nomoto 执行器下微标定 + 分组优化约需 20~35 秒，请耐心等待。";
    note.style.display = "block";
  } else {
    note.style.display = "none";
  }
}

function sbBackToEdit() {
  sbMode = "edit";
  sbPlaying = false;
  document.getElementById("sbPlayerBar").style.display = "none";
  document.getElementById("sbStageTitle").textContent = "自定义战术沙盘 · 编辑态（点击画布添加/删除元素）";
  sbDrawEdit();
}

function sbExportJson() {
  if (!sbMap) return;
  const blob = new Blob([JSON.stringify(sbMap, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = (sbMap.name || "custom_map") + ".json";
  a.click();
}

function sbImportJson(ev) {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = () => {
    try {
      const obj = JSON.parse(r.result);
      if (!obj || !Array.isArray(obj.usvs) || !Array.isArray(obj.targets)) throw new Error("缺少 usvs/targets 字段");
      sbMap = obj;
      if (!Array.isArray(sbMap.obstacles)) sbMap.obstacles = [];
      if (!Array.isArray(sbMap.world)) sbMap.world = [0, 180, 0, 180];
      sbPreviewAllocation = null;
      sbBackToEdit();
      sbUpdateCountBadge();
      sbDrawEdit();
      if (SERVER_MODE) sbPreviewAlloc();
    } catch (e) { alert("导入地图 JSON 失败：" + e.message); }
  };
  r.readAsText(f);
  ev.target.value = "";
}

function sbInitCanvasEvents() {
  const c = document.getElementById("sbCanvas");
  c.addEventListener("mousedown", e => {
    if (sbMode !== "edit" || !sbMap) return;
    const [wx, wy] = sbFromPx(e.clientX, e.clientY);
    if (sbTool === "obs") {
      sbDraggingObs = { x: wx, y: wy, r: 5.0 };
      sbDrawEdit();
    } else if (sbTool === "usv") {
      const nextId = sbMap.usvs.reduce((m, u) => Math.max(m, Number(u.id) || 0), 0) + 1;
      sbMap.usvs.push({ id: nextId, x: Math.round(wx * 10) / 10, y: Math.round(wy * 10) / 10, heading: 0.0, v_max: 4.0 });
      sbPreviewAllocation = null; sbUpdateCountBadge(); sbDrawEdit();
    } else if (sbTool === "target") {
      const used = new Set(sbMap.targets.map(t => String(t.id)));
      let k = 1; while (used.has("T" + k)) k++;
      const pol = document.getElementById("sbTgPolicy").value || "greedy";
      const spd = Math.max(0.4, Math.min(2.4, parseFloat(document.getElementById("sbTgSpeed").value || "1.5") || 1.5));
      sbMap.targets.push({ id: "T" + k, x: Math.round(wx * 10) / 10, y: Math.round(wy * 10) / 10, heading: 0.0, v: spd, policy: pol });
      sbPreviewAllocation = null; sbUpdateCountBadge(); sbDrawEdit();
    } else if (sbTool === "del") {
      let bestType = null, bestIdx = -1, bestD = 9.0;
      sbMap.usvs.forEach((u, i) => { const d = Math.hypot(u.x - wx, u.y - wy); if (d < bestD) { bestD = d; bestType = "u"; bestIdx = i; } });
      sbMap.targets.forEach((t, i) => { const d = Math.hypot(t.x - wx, t.y - wy); if (d < bestD) { bestD = d; bestType = "t"; bestIdx = i; } });
      sbMap.obstacles.forEach((o, i) => { const d = Math.hypot(o.x - wx, o.y - wy); if (d < Math.max(o.r + 2, 8)) { bestD = 0; bestType = "o"; bestIdx = i; } });
      if (bestType === "u") sbMap.usvs.splice(bestIdx, 1);
      else if (bestType === "t") sbMap.targets.splice(bestIdx, 1);
      else if (bestType === "o") sbMap.obstacles.splice(bestIdx, 1);
      if (bestType) { sbPreviewAllocation = null; sbUpdateCountBadge(); sbDrawEdit(); }
    }
  });
  c.addEventListener("mousemove", e => {
    if (!sbDraggingObs) return;
    const [wx, wy] = sbFromPx(e.clientX, e.clientY);
    sbDraggingObs.r = Math.max(4.0, Math.min(32.0, Math.hypot(wx - sbDraggingObs.x, wy - sbDraggingObs.y)));
    sbDrawEdit();
  });
  window.addEventListener("mouseup", () => {
    if (!sbDraggingObs) return;
    const used = new Set(sbMap.obstacles.map(o => String(o.id)));
    let k = 1; while (used.has("O" + k)) k++;
    sbMap.obstacles.push({
      id: "O" + k,
      x: Math.round(sbDraggingObs.x * 10) / 10,
      y: Math.round(sbDraggingObs.y * 10) / 10,
      r: Math.round(sbDraggingObs.r * 10) / 10,
    });
    sbDraggingObs = null;
    sbPreviewAllocation = null;
    sbUpdateCountBadge();
    sbDrawEdit();
  });
}

function sbDrawGridAndObstacles(ctx, world, obstacles, extraObs) {
  const c = document.getElementById("sbCanvas");
  const W = c.width, H = c.height;
  const scale = (W - 52) / (world[1] - world[0]);
  ctx.fillStyle = "#06101b";
  ctx.fillRect(0, 0, W, H);
  const [bx0, by1] = sbToPx(world[0], world[2], world);
  const [bx1, by0] = sbToPx(world[1], world[3], world);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.10)";
  ctx.lineWidth = 1;
  const step = Math.round((world[1] - world[0]) / 9);
  for (let g = world[0]; g <= world[1] + 1e-6; g += step) {
    const [gx] = sbToPx(g, world[2], world);
    const [, gy] = sbToPx(world[0], g, world);
    ctx.beginPath(); ctx.moveTo(gx, by0); ctx.lineTo(gx, by1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(bx0, gy); ctx.lineTo(bx1, gy); ctx.stroke();
  }
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);

  const allObs = (obstacles || []).concat(extraObs ? [extraObs] : []);
  allObs.forEach(o => {
    const [ox, oy] = sbToPx(o.x, o.y, world);
    const rr = o.r * scale;
    const bufR = (o.r + 3.2) * scale;
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.arc(ox, oy, bufR, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(251, 146, 60, 0.48)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();

    ctx.beginPath(); ctx.arc(ox, oy, rr, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(71, 85, 105, 0.72)";
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(o.id || "Obs", ox, oy + 4);
    ctx.textAlign = "left";
  });
  return scale;
}

function sbDrawVessel(ctx, px, py, headingRad, color, label, isTarget) {
  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(-headingRad);
  ctx.beginPath();
  if (isTarget) {
    ctx.moveTo(11, 0); ctx.lineTo(-8, -7); ctx.lineTo(-5, 0); ctx.lineTo(-8, 7);
  } else {
    ctx.moveTo(9, 0); ctx.lineTo(-6, -5); ctx.lineTo(-3.5, 0); ctx.lineTo(-6, 5);
  }
  ctx.closePath();
  ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.1; ctx.stroke();
  ctx.restore();
  ctx.fillStyle = color; ctx.font = "bold 11px sans-serif";
  ctx.fillText(label, px + 9, py - 7);
}

function sbDrawEdit() {
  if (!sbMap) return;
  const c = document.getElementById("sbCanvas");
  const ctx = c.getContext("2d");
  const world = sbWorld();
  const scale = sbDrawGridAndObstacles(ctx, world, sbMap.obstacles, sbDraggingObs);

  // Preview allocation links
  if (sbPreviewAllocation && sbPreviewAllocation.groups) {
    const uById = {}; sbMap.usvs.forEach(u => { uById[u.id] = u; });
    const tById = {}; sbMap.targets.forEach(t => { tById[t.id] = t; });
    sbPreviewAllocation.groups.forEach((g, gi) => {
      const tg = tById[g.target_id];
      if (!tg) return;
      const [tx, ty] = sbToPx(tg.x, tg.y, world);
      (g.usv_ids || []).forEach(uid => {
        const u = uById[uid];
        if (!u) return;
        const [ux, uy] = sbToPx(u.x, u.y, world);
        ctx.save();
        ctx.setLineDash(g.role === "shadow" ? [2, 4] : [5, 4]);
        ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(tx, ty);
        ctx.strokeStyle = g.role === "shadow" ? "rgba(251,191,36,0.55)" : "rgba(52,211,153,0.55)";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      });
    });
  }

  sbMap.targets.forEach(t => {
    const [tx, ty] = sbToPx(t.x, t.y, world);
    ctx.save(); ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc(tx, ty, 15.0 * scale, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(248, 113, 113, 0.5)"; ctx.lineWidth = 1.2; ctx.stroke();
    ctx.restore();
    sbDrawVessel(ctx, tx, ty, (t.heading || 0) * Math.PI / 180, "#f87171", `${t.id}(${t.policy})`, true);
  });
  sbMap.usvs.forEach((u, i) => {
    const [ux, uy] = sbToPx(u.x, u.y, world);
    sbDrawVessel(ctx, ux, uy, (u.heading || 0) * Math.PI / 180, SB_COLORS[i % SB_COLORS.length], `U${u.id}`, false);
  });
}

function sbRenderAllocPanel(alloc, cmp) {
  const sumEl = document.getElementById("sbAllocSummary");
  const tbody = document.querySelector("#sbAllocTable tbody");
  if (!alloc) { sumEl.textContent = "暂无分配结果"; return; }
  if (!alloc.feasible) {
    sumEl.innerHTML = `<span style="color:var(--red);font-weight:700;">${alloc.reason || "兵力不足"}</span>`;
  } else {
    const gStr = (alloc.groups || []).map(g =>
      `<b>${g.target_id}</b> ← U[${(g.usv_ids || []).join(",")}] (${g.role === "shadow" ? "牵制" : "合围"})`
    ).join(" ｜ ");
    const qStr = (alloc.queued_targets && alloc.queued_targets.length)
      ? ` ｜ 待转火队列：${alloc.queued_targets.join(" → ")}` : "";
    sumEl.innerHTML = `模式：<b>${alloc.mode}</b> ｜ 方法：<b>${alloc.method}</b> ｜ ${gStr}${qStr}`;
  }
  const rows = (cmp && cmp.rows) || [];
  if (rows.length) {
    tbody.innerHTML = rows.map(r => {
      const hi = (alloc && r.method === alloc.method) ? ' style="background:rgba(56,189,248,0.12);"' : "";
      return `<tr${hi}><td><b>${r.method}</b></td><td>${r.mode || "-"}</td><td>${fmtNum(r.total_cost, 1)}</td><td>${r.path_crossings ?? "-"}</td><td>${fmtNum(r.ms, 2)} ms</td></tr>`;
    }).join("");
  }
}

async function sbPreviewAlloc() {
  if (!SERVER_MODE || !sbMap) return;
  try {
    const res = await fetch("/api/sandbox/allocate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        map_spec: sbMap,
        method: document.getElementById("sbAllocSel").value,
        mission: document.getElementById("sbMissionInput").value.trim(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "分配失败");
    sbPreviewAllocation = data.allocation;
    sbRenderAllocPanel(data.allocation, data.alloc_comparison);
    if (sbMode === "edit") sbDrawEdit();
  } catch (err) {
    document.getElementById("sbAllocSummary").textContent = "分配预览失败：" + err.message;
  }
}

async function sbRunMission() {
  if (!SERVER_MODE || !sbMap) return;
  const mission = document.getElementById("sbMissionInput").value.trim();
  if (!mission) { alert("请先输入自然语言围捕指令"); return; }
  const btn = document.getElementById("sbRunBtn");
  const sp = document.getElementById("sbSpinner");
  btn.disabled = true; sp.classList.add("show");
  try {
    const res = await fetch("/api/sandbox/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        map_spec: sbMap,
        mission: mission,
        alloc_method: document.getElementById("sbAllocSel").value,
        fidelity: document.getElementById("sbFidelitySel").value,
        executor: document.getElementById("sbExecutorSel").value,
        budget: parseInt(document.getElementById("sbBudgetInp").value || "8", 10),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "沙盘求解失败");
    sbRenderResult(data);
  } catch (err) {
    alert("沙盘运行出错：" + err.message);
  } finally {
    btn.disabled = false; sp.classList.remove("show");
  }
}

function sbRenderResult(data) {
  const st = data.status || "unknown";
  const badge = document.getElementById("sbBadge");
  const mapBadge = {
    solved: ["求解通过 · 多目标围捕达标", "b-ok"],
    solve_failed: ["上游通过 · 闭环部分未达标", "b-warn"],
    infeasible: ["物理不可行 · 门控拦截", "b-err"],
    unmeasurable: ["不可测要求 · 显式拒识", "b-err"],
    needs_clarification: ["任务歧义 · 需澄清", "b-warn"],
    insufficient_force: ["兵力不足 · 无法合围", "b-err"],
  };
  const [bt, bc] = mapBadge[st] || [st, "b-info"];
  badge.textContent = bt; badge.className = "badge " + bc;

  sbPreviewAllocation = data.allocation;
  sbRenderAllocPanel(data.allocation, data.alloc_comparison);

  // Gate & micro-calib & card
  const mc = data.micro_calib_summary || {};
  const g = data.grounding || {};
  const v = data.verification || {};
  const tm = data.timings_ms || {};
  let gHtml = "";
  if (mc.n_samples) {
    gHtml += `<div class="kv-item"><b>在线微标定：</b>捕获率 ${fmtNum((mc.capture_rate || 0) * 100, 1)}%（${mc.n_samples} 样本，${fmtNum((mc.ms || 0) / 1000, 2)} s）</div>`;
  }
  gHtml += `<div class="kv-item"><b>静态门控：</b>${g.status || "-"} ｜ <b>Tier-1 证伪：</b>${v.passed_tier1 === true ? "0 违约通过" : (v.passed_tier1 === false ? "拦截" : "-")}</div>`;
  if (g.gap_summary) gHtml += `<div class="kv-item" style="color:var(--red);">${g.gap_summary}</div>`;
  if (data.user_summary) gHtml += `<div class="kv-item" style="color:var(--muted);">${data.user_summary}</div>`;
  document.getElementById("sbGateBox").innerHTML = gHtml;
  document.getElementById("sbConfirmCard").textContent = data.confirmation_card || "（未生成规约确认卡）";

  // Downstream metrics
  const dn = data.downstream || {};
  const m = dn.metrics || null;
  if (m) {
    const ctStr = m.capture_times ? Object.entries(m.capture_times).map(([k, val]) => `${k}:${fmtNum(val, 1)}s`).join("，") : "-";
    const swStr = (m.switch_events && m.switch_events.length) ? `${m.switch_events.length} 次（t=${m.switch_events.map(s => s.t + "s").join(",")}）` : "0 次";
    document.getElementById("sbMetricsBox").innerHTML = `
      <div class="kv-item"><b>捕获结果：</b>${m.captured_count}/${m.total_targets} 目标（总耗时 ${fmtNum(m.capture_time, 1)} s；分项：${ctStr}）</div>
      <div class="kv-item"><b>安全净空：</b>最小艇间距 <b>${fmtNum(m.min_pair_dist, 2)} m</b> ｜ 最近距目标 <b>${fmtNum(m.min_target_dist, 2)} m</b> ｜ 最近距障碍 <b>${fmtNum(m.min_obstacle_dist, 2)} m</b></div>
      <div class="kv-item"><b>碰撞步数：</b>总计 <b>${m.collision_steps}</b>（友艇 ${m.pair_collision_steps ?? 0} / 目标 ${m.target_collision_steps ?? 0} / 障碍 ${m.obstacle_collision_steps ?? 0}）｜ <b>序贯转火：</b>${swStr}</div>
      <div class="kv-item"><b>阶段耗时：</b>总计 ${fmtNum((tm.total || 0) / 1000, 2)} s（分配 ${fmtNum(tm.alloc, 1)} ms | 微标定 ${fmtNum((tm.micro_calib || 0) / 1000, 2)} s | 求解 ${fmtNum((tm.solve || 0) / 1000, 2)} s）</div>
    `;
  } else {
    document.getElementById("sbMetricsBox").innerHTML = `<div class="kv-item" style="color:var(--muted);">未进入下游闭环求解（${bt}）</div>`;
  }

  // Playback
  const rp = data.replay;
  if (rp && rp.frames && rp.frames.length > 0) {
    sbReplay = rp;
    sbMode = "play";
    sbFrameIdx = 0;
    sbAccMs = 0;
    sbPlaying = true;
    document.getElementById("sbPlayBtn").textContent = "暂停";
    document.getElementById("sbPlayerBar").style.display = "flex";
    document.getElementById("sbStageTitle").textContent = "自定义战术沙盘 · 多目标避障闭环回放";
    const sc = document.getElementById("sbScrubber");
    sc.max = Math.max(0, rp.frames.length - 1);
    sc.value = 0;
    sbDrawPlayFrame();
  } else {
    sbBackToEdit();
  }
}

function sbTogglePlay() {
  if (!sbReplay) return;
  if (!sbPlaying && sbFrameIdx >= sbReplay.frames.length - 1) sbFrameIdx = 0;
  sbPlaying = !sbPlaying;
  document.getElementById("sbPlayBtn").textContent = sbPlaying ? "暂停" : "播放";
}
function sbRestartAnim() {
  if (!sbReplay) return;
  sbFrameIdx = 0; sbAccMs = 0; sbPlaying = true;
  document.getElementById("sbPlayBtn").textContent = "暂停";
  sbDrawPlayFrame();
}
function sbScrubTo(val) {
  if (!sbReplay) return;
  sbFrameIdx = Math.max(0, Math.min(parseInt(val, 10) || 0, sbReplay.frames.length - 1));
  sbDrawPlayFrame();
}
function sbSetSpeed(s) {
  sbSpeedMult = s;
  document.querySelectorAll("#sbSpeedBtns button").forEach(b => b.classList.toggle("active", Number(b.dataset.spd) === s));
}

function sbAnimLoop(ts) {
  if (!sbLastTs) sbLastTs = ts;
  const dtMs = Math.min(100, ts - sbLastTs);
  sbLastTs = ts;
  if (sbMode === "play" && sbPlaying && sbReplay && sbReplay.frames.length) {
    const stepMs = 220 / sbSpeedMult;
    sbAccMs += dtMs;
    while (sbAccMs >= stepMs) {
      sbAccMs -= stepMs;
      if (sbFrameIdx < sbReplay.frames.length - 1) sbFrameIdx++;
      else { sbPlaying = false; document.getElementById("sbPlayBtn").textContent = "重播"; break; }
    }
    document.getElementById("sbScrubber").value = sbFrameIdx;
    sbDrawPlayFrame();
  }
  requestAnimationFrame(sbAnimLoop);
}

function sbDrawPlayFrame() {
  if (!sbReplay || !sbReplay.frames.length) return;
  const c = document.getElementById("sbCanvas");
  const ctx = c.getContext("2d");
  const frames = sbReplay.frames;
  const fr = frames[sbFrameIdx];
  const world = sbReplay.world || sbWorld();
  const scale = sbDrawGridAndObstacles(ctx, world, sbReplay.obstacles || [], null);
  const capR = (sbReplay.capture_r || 15.0) * scale;
  const safeR = (sbReplay.target_safe_dist || 3.8) * scale;

  // Target trails & capture sectors
  (fr.targets || []).forEach((tg, ti) => {
    const [tx, ty] = sbToPx(tg.x, tg.y, world);
    const occSet = new Set(tg.occ || []);
    for (let s = 0; s < 4; s++) {
      const a0 = -Math.PI + (s * 2 * Math.PI) / 4;
      const a1 = -Math.PI + ((s + 1) * 2 * Math.PI) / 4;
      ctx.beginPath(); ctx.moveTo(tx, ty); ctx.arc(tx, ty, capR, -a0, -a1, true); ctx.closePath();
      ctx.fillStyle = tg.captured ? "rgba(52,211,153,0.28)" : (occSet.has(s) ? "rgba(52,211,153,0.18)" : "rgba(248,113,113,0.05)");
      ctx.fill();
      ctx.strokeStyle = occSet.has(s) ? "rgba(52,211,153,0.45)" : "rgba(248,113,113,0.18)";
      ctx.lineWidth = 1; ctx.stroke();
    }
    ctx.save(); ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.arc(tx, ty, safeR, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(251,146,60,0.65)"; ctx.lineWidth = 1.1; ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    for (let i = 0; i <= sbFrameIdx; i++) {
      const ft = frames[i].targets[ti];
      if (!ft) continue;
      const [px, py] = sbToPx(ft.x, ft.y, world);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "rgba(248,113,113,0.5)"; ctx.lineWidth = 1.8; ctx.stroke();
  });

  // USV trails
  (fr.usvs || []).forEach((u, ui) => {
    ctx.beginPath();
    for (let i = 0; i <= sbFrameIdx; i++) {
      const fu = frames[i].usvs[ui];
      if (!fu) continue;
      const [px, py] = sbToPx(fu.x, fu.y, world);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = SB_COLORS[ui % SB_COLORS.length] + "88";
    ctx.lineWidth = 1.8; ctx.stroke();
  });

  // Dynamic group assignment links
  const links = fr.groups || fr.links || {};
  const tMap = {}; (fr.targets || []).forEach(t => { tMap[t.id] = t; });
  (fr.usvs || []).forEach(u => {
    const tid = links[String(u.id)] || links[u.id];
    const tg = tid ? tMap[tid] : null;
    if (!tg || tg.captured) return;
    const [ux, uy] = sbToPx(u.x, u.y, world);
    const [tx, ty] = sbToPx(tg.x, tg.y, world);
    ctx.save(); ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(tx, ty);
    ctx.strokeStyle = "rgba(52,211,153,0.35)"; ctx.lineWidth = 1.1; ctx.stroke();
    ctx.restore();
  });

  // Draw vessels
  (fr.targets || []).forEach(tg => {
    const [tx, ty] = sbToPx(tg.x, tg.y, world);
    sbDrawVessel(ctx, tx, ty, tg.h || 0, tg.captured ? "#34d399" : "#f87171", tg.captured ? `${tg.id}✓` : tg.id, true);
  });
  (fr.usvs || []).forEach((u, ui) => {
    const [ux, uy] = sbToPx(u.x, u.y, world);
    sbDrawVessel(ctx, ux, uy, u.h || 0, SB_COLORS[ui % SB_COLORS.length], `U${u.id}`, false);
  });

  // Switch event banner / capture banner
  const sws = sbReplay.switch_events || [];
  const capCount = (fr.targets || []).filter(t => t.captured).length;
  const totT = (fr.targets || []).length;
  if (capCount === totT && totT > 0) {
    ctx.fillStyle = "rgba(16,185,129,0.90)";
    ctx.fillRect(c.width / 2 - 125, 30, 250, 28);
    ctx.fillStyle = "#042f2e"; ctx.font = "bold 13px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`全部 ${totT} 个目标围捕完成！(${fr.t.toFixed(1)} s)`, c.width / 2, 49);
    ctx.textAlign = "left";
  } else if (sws.length && fr.t >= sws[0].t) {
    const sw = sws[sws.length - 1];
    ctx.fillStyle = "rgba(56,189,248,0.88)";
    ctx.fillRect(c.width / 2 - 145, 8, 290, 24);
    ctx.fillStyle = "#06263a"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`t=${sw.t}s 已捕获 ${sw.captured_target}，自动转火剩余目标`, c.width / 2, 24);
    ctx.textAlign = "left";
  }

  // Update 5 HUDs
  document.getElementById("sbHudT").textContent = (fr.t || 0).toFixed(1) + " s";
  document.getElementById("sbHudCap").textContent = `${capCount} / ${totT}`;
  document.getElementById("sbHudCap").style.color = (capCount === totT && totT > 0) ? "var(--green)" : "var(--amber)";
  const sep = Number(fr.min_sep ?? 0), tgD = Number(fr.min_tg ?? 0), obsD = Number(fr.min_obs ?? 99);
  document.getElementById("sbHudSep").textContent = sep.toFixed(2) + " m";
  document.getElementById("sbHudSep").style.color = sep < 2.2 ? "var(--red)" : "var(--text)";
  document.getElementById("sbHudTg").textContent = tgD.toFixed(2) + " m";
  document.getElementById("sbHudTg").style.color = tgD < 2.5 ? "var(--red)" : (tgD < 4.0 ? "var(--amber)" : "var(--text)");
  document.getElementById("sbHudObs").textContent = obsD > 90 ? "无障碍" : (obsD.toFixed(2) + " m");
  document.getElementById("sbHudObs").style.color = obsD < 1.5 ? "var(--red)" : (obsD < 3.2 ? "var(--amber)" : "var(--text)");
}
"""


def _sandbox_panel_html():
    """自定义地图沙盘的左侧控制面板（复用右侧 radar 画布与审计卡片）。"""
    return """
<div class="left-col" id="sandboxLeftPanel" style="display:none;">
  <div class="card">
    <h2>
      <span>🗺️ 地图构建与画布工具</span>
      <span class="pill" id="sbCountBadge">6 USV · 2 目标 · 3 障碍</span>
    </h2>
    <div class="sb-preset-grid">
      <button class="btn-secondary" onclick="sbLoadPreset('island_dual')">岛礁双目标 (6艇2目标)</button>
      <button class="btn-secondary" onclick="sbLoadPreset('strait_blockade')">海峡拦截 (4艇1目标)</button>
      <button class="btn-secondary" onclick="sbLoadPreset('force_limited_seq')">兵力受限转火 (4艇2目标)</button>
      <button class="btn-secondary" onclick="sbClearMap()">清空画布</button>
    </div>
    <div style="display:flex;gap:6px;margin-top:8px;">
      <button class="btn-secondary" style="flex:1;" onclick="sbExportJson()">导出地图 JSON</button>
      <button class="btn-secondary" style="flex:1;" onclick="document.getElementById('sbImportFile').click()">导入地图 JSON</button>
      <input id="sbImportFile" type="file" accept=".json" style="display:none;" onchange="sbImportJson(event)" />
    </div>
    <div class="sb-tool-grid" id="sbToolBar">
      <button class="btn-secondary active" data-tool="place_usv" onclick="sbSetTool('place_usv')">✚ 放 USV</button>
      <button class="btn-secondary" data-tool="place_target" onclick="sbSetTool('place_target')">✚ 放目标船</button>
      <button class="btn-secondary" data-tool="draw_obs" onclick="sbSetTool('draw_obs')">◯ 拖拽画岛礁</button>
      <button class="btn-secondary" data-tool="delete" onclick="sbSetTool('delete')">✕ 删除元素</button>
      <button class="btn-secondary" data-tool="move" onclick="sbSetTool('move')">✋ 拖拽微调</button>
      <button class="btn-secondary" data-tool="view" onclick="sbSetTool('view')">👁 仅浏览</button>
    </div>
    <label class="field" style="margin-top:8px;">放置目标时的逃逸模式
      <select id="sbTgPolicy">
        <option value="greedy">greedy（主动躲避）</option>
        <option value="straight">straight（直线航行）</option>
        <option value="patrol">patrol（大圆巡航）</option>
      </select>
    </label>
    <div class="sb-stat" id="sbMapStat">USV: 6 | 目标: 2 | 障碍物: 3</div>
    <button class="btn-secondary" id="sbBackToEditBtn" style="width:100%;margin-top:6px;" onclick="sbBackToEdit()">⟲ 返回编辑地图</button>
    <div class="sb-hint" id="sbToolHint">当前工具：点击画布放置我方 USV（自动递增编号）。</div>
  </div>

  <div class="card">
    <h2>🎯 传统任务分配（谁追谁）与环境配置</h2>
    <label class="field">分配算法
      <select id="sbAllocSel" onchange="sbOnAllocChange()">
        <option value="milp">milp（MILP 全局最优 + 硬约束）</option>
        <option value="hungarian">hungarian（匈牙利槽位防交叉）</option>
        <option value="greedy">greedy（就近贪心基线）</option>
      </select>
    </label>
    <div class="controls-grid" style="margin-top:8px;">
      <label class="field">物理保真度
        <select id="sbFidelitySel">
          <option value="B2">B2（名义运动学）</option>
          <option value="B3">B3（延迟+丢包+噪声）</option>
        </select>
      </label>
      <label class="field">底层执行器
        <select id="sbExecutorSel" onchange="sbOnExecChange()">
          <option value="ideal">ideal（一阶运动学）</option>
          <option value="pid_aw_lpf">pid_aw_lpf（Nomoto 抗饱和）</option>
          <option value="otter">otter（Fossen 6-DOF 欠驱动 + 海流）</option>
        </select>
      </label>
    </div>
    <label class="field" style="margin-top:8px;">BO 预算（每策略）
      <input id="sbBudgetInp" type="number" min="4" max="25" value="8" />
    </label>
    <div id="sbExecNote" class="sb-note" style="display:none;">提示：二阶执行器耗时较长约 20~35s，请耐心等待。</div>
    <div class="sb-mini-title">三算法对比（总代价 / 航线交叉）</div>
    <table class="mtbl sb-mini-tbl" id="sbAllocMini">
      <thead><tr><th>算法</th><th>总代价</th><th>交叉</th><th>耗时</th></tr></thead>
      <tbody><tr><td colspan="4" style="color:var(--muted);">等待分配预览</td></tr></tbody>
    </table>
    <div class="sb-hint" id="sbAllocHint">切换算法或编辑地图后，自动刷新「谁追谁」彩色虚线预览。</div>
  </div>

  <div class="card">
    <h2>🧠 自然语言战术指令（咋追 + 优先级 + 局部硬指派）</h2>
    <textarea id="sbMissionInput" style="min-height:88px;">先抓T2，1号追T1，要求110秒内全部合围，安全间距第一，千万别撞船和礁石</textarea>
    <div class="clarify-box" id="sbClarifyBox">
      <div style="color:var(--amber);font-weight:700;margin-bottom:4px;">需要补充澄清：</div>
      <div id="sbClarifyQ"></div>
      <div style="margin-top:8px;display:flex;gap:6px;">
        <input id="sbClarifyReply" type="text" placeholder="输入你的补充回答..." style="flex:1;background:#091524;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:12px;" />
        <button class="btn-secondary active" onclick="sbSubmitClarify()">补充并重跑</button>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:4px;margin-top:6px;">
      <button class="preset-btn" onclick="sbPickSample('island_dual','先抓T2，1号追T1，要求110秒内全部合围，安全间距第一，千万别撞船和礁石')">
        <span class="pt">示例 1：岛礁双目标 + 优先级 + 硬指派 (1号→T1)</span>
        <span class="pq">「先抓T2，1号追T1，要求110秒内全部合围，安全间距第一，千万别撞船和礁石」</span>
      </button>
      <button class="preset-btn" onclick="sbPickSample(null,'要求静音低于80分贝，同时110秒内全部合围')">
        <span class="pt">示例 2：不可测拒识（80 分贝）</span>
        <span class="pq">「要求静音低于80分贝，同时110秒内全部合围」</span>
      </button>
    </div>
    <button class="btn-primary" id="sbRunBtn" onclick="sbRunMission()">在线微标定 + 生成多目标围捕方案并演示</button>
    <div class="spinner" id="sbSpinner"><div class="dot"></div><span>正在在线微标定 → 静态门控 → Tier-1 证伪 → 多目标闭环求解（约 6~12 秒；二阶执行器 20~35 秒）...</span></div>
  </div>
</div>
"""


def _sandbox_panel_script():
    """自定义地图沙盘前端控制器：编辑/预览/回放全部复用 radar 画布与标准审计卡片。"""
    return """
// ==================== 自定义地图沙盘（复用 radar 画布 + 右侧审计卡片） ====================
let sbInitialized = false;
let sbActive = false;
let sbMap = null;
let sbTool = "place_usv";
let sbDraggingObs = null;
let sbPreviewAllocation = null;
let sbAllocComparison = null;
let sbMode = "edit";            // edit | play | result
let sbLastPayload = null;
let sbPlayPayload = null;
let sbServerPresets = null;
let sbStdBackup = null;
let sbPreviewSeq = 0;
let sbDraggingItem = null;       // {kind: "usv" | "target", idx}：拖拽微调已放置实体
let sbPendingClarifyText = null; // 沙盘歧义澄清的原始指令

function sbClone(x) { return JSON.parse(JSON.stringify(x)); }
function sbWorld() { return (sbMap && sbMap.world) || [0, 180, 0, 180]; }

function sbToPx(x, y, world) {
  world = world || sbWorld();
  const pad = 26, W = canvas.width - 2 * pad, H = canvas.height - 2 * pad;
  const [x0, x1, y0, y1] = world;
  return [pad + ((x - x0) / (x1 - x0)) * W, canvas.height - pad - ((y - y0) / (y1 - y0)) * H];
}

function sbFromPx(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const px = (clientX - rect.left) * (canvas.width / rect.width);
  const py = (clientY - rect.top) * (canvas.height / rect.height);
  const pad = 26, W = canvas.width - 2 * pad, H = canvas.height - 2 * pad;
  const [x0, x1, y0, y1] = sbWorld();
  const wx = x0 + ((px - pad) / W) * (x1 - x0);
  const wy = y0 + ((canvas.height - pad - py) / H) * (y1 - y0);
  return [Math.max(x0 + 2, Math.min(x1 - 2, wx)), Math.max(y0 + 2, Math.min(y1 - 2, wy))];
}

function sbUpdateCounts() {
  const nU = sbMap ? (sbMap.usvs || []).length : 0;
  const nT = sbMap ? (sbMap.targets || []).length : 0;
  const nO = sbMap ? (sbMap.obstacles || []).length : 0;
  const badge = document.getElementById("sbCountBadge");
  if (badge) badge.textContent = `${nU} USV · ${nT} 目标 · ${nO} 障碍`;
  const stat = document.getElementById("sbMapStat");
  if (stat) stat.textContent = `USV: ${nU} | 目标: ${nT} | 障碍物: ${nO}`;
}

function sbResetPlayer() {
  playing = false;
  currentPayload = null;
  const seedBar = document.getElementById("seedBar");
  if (seedBar) seedBar.innerHTML = "";
  const sc = document.getElementById("scrubber");
  if (sc) { sc.max = 0; sc.value = 0; }
  const pb = document.getElementById("playBtn");
  if (pb) pb.textContent = "暂停";
}

function sbFetchPresets() {
  return fetch("/api/sandbox/presets").then(r => r.json()).then(d => {
    sbServerPresets = (d && d.presets) || null;
  });
}

function switchAppMode(mode) {
  const isSb = (mode === "sandbox");
  if (isSb === sbActive) return;
  const stdPanel = document.getElementById("stdLeftPanel");
  const sbPanel = document.getElementById("sandboxLeftPanel");
  const tabStd = document.getElementById("tabStd");
  const tabSb = document.getElementById("tabSandbox");
  const overlay = document.getElementById("emptyOverlay");
  if (isSb) {
    sbStdBackup = { payload: currentPayload, frameIdx: frameIdx, playing: playing, seedIdx: currentSeedIdx };
    sbActive = true;
    sbResetPlayer();
    stdPanel.style.display = "none";
    sbPanel.style.display = "flex";
    tabStd.classList.remove("active");
    tabSb.classList.add("active");
    document.getElementById("modePill").textContent = "自定义地图沙盘 · 多目标 + 障碍物";
    overlay.classList.add("hidden");
    if (!sbInitialized) {
      sbInitialized = true;
      sbInitCanvasEvents();
      const sbOfflineSnapshot = !!(INITIAL_PAYLOAD && INITIAL_PAYLOAD.mode === "sandbox" && INITIAL_PAYLOAD.sandbox_result);
      if (!sbOfflineSnapshot) {
        sbFetchPresets().then(() => { if (sbActive) sbLoadPreset("island_dual"); })
          .catch(() => { if (sbActive) sbLoadPreset("island_dual"); });
      }
    } else if (sbMode === "play" && sbPlayPayload) {
      const keepFrame = frameIdx;
      currentPayload = sbPlayPayload;
      renderPayload(sbPlayPayload);
      const playFrames = (sbPlayPayload.replays[0] || {}).frames || [];
      frameIdx = Math.max(0, Math.min(keepFrame, playFrames.length - 1));
      playing = true;
      document.getElementById("playBtn").textContent = "暂停";
      overlay.classList.add("hidden");
      drawCurrentFrame();
    } else {
      sbDrawEdit();
      if (SERVER_MODE) sbPreviewAlloc();
    }
  } else {
    sbActive = false;
    stdPanel.style.display = "flex";
    sbPanel.style.display = "none";
    tabStd.classList.add("active");
    tabSb.classList.remove("active");
    document.getElementById("modePill").textContent = "自包含主干 ship_code";
    if (sbStdBackup && sbStdBackup.payload) {
      currentPayload = sbStdBackup.payload;
      renderPayload(currentPayload);
      currentSeedIdx = sbStdBackup.seedIdx || 0;
      frameIdx = sbStdBackup.frameIdx || 0;
      playing = !!sbStdBackup.playing;
      document.getElementById("playBtn").textContent = playing ? "暂停" : "播放";
      if ((currentPayload.replays || []).length) {
        overlay.classList.add("hidden");
        drawCurrentFrame();
      }
    } else {
      currentPayload = null;
      playing = false;
      drawBlankGrid();
      overlay.classList.remove("hidden");
      document.getElementById("overlayTitle").textContent = "准备就绪";
      document.getElementById("overlayDesc").textContent = "在左侧输入自由中文围捕任务或点击内置示例，点击「生成围捕策略并可视化演示」即可自动播放围捕过程。";
    }
    const rb = document.getElementById("refineBox");
    if (rb) rb.style.display = (currentPayload && currentPayload.response && currentPayload.response.spec_state) ? "block" : "none";
  }
}

function sbLoadPreset(name) {
  if (!sbActive) return;
  const src = (sbServerPresets && sbServerPresets[name]) || (SB_PRESETS && SB_PRESETS[name]);
  if (!src) { alert("未找到预设地图：" + name); return; }
  sbMap = sbClone(src);
  sbPreviewAllocation = null;
  sbAllocComparison = null;
  sbMode = "edit";
  sbResetPlayer();
  const overlay = document.getElementById("emptyOverlay");
  if (overlay) overlay.classList.add("hidden");
  sbUpdateCounts();
  sbDrawEdit();
  if (SERVER_MODE) sbPreviewAlloc();
}

function sbClearMap() {
  sbMap = { name: "custom_empty", world: [0, 180, 0, 180], usvs: [], targets: [], obstacles: [] };
  sbPreviewAllocation = null;
  sbAllocComparison = null;
  sbMode = "edit";
  sbResetPlayer();
  const overlay = document.getElementById("emptyOverlay");
  if (overlay) overlay.classList.add("hidden");
  sbUpdateCounts();
  sbDrawEdit();
  if (SERVER_MODE) sbPreviewAlloc();
}

function sbSetTool(t) {
  sbTool = t;
  document.querySelectorAll("#sbToolBar button").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
  const hints = {
    place_usv: "当前工具：点击画布空白处放置我方 USV（自动递增编号）。",
    place_target: "当前工具：点击画布放置敌方目标船（逃逸模式取上方下拉）。",
    draw_obs: "当前工具：在画布上按下定圆心、拖动拉半径、松手生成圆形岛礁。",
    delete: "当前工具：点击画布上的 USV / 目标船 / 障碍物将其删除。",
    move: "当前工具：按住 15px 内已放置的 USV / 目标船直接拖拽微调位置，松手后自动刷新分配连线与三算法对照表。",
    view: "当前工具：仅浏览，不修改地图；按住 15px 内实体也可拖拽微调。",
  };
  document.getElementById("sbToolHint").textContent = hints[t] || "";
  canvas.style.cursor = (t === "move") ? "grab" : (t === "view" ? "default" : "crosshair");
}

function sbPickSample(presetName, text) {
  if (presetName) sbLoadPreset(presetName);
  document.getElementById("sbMissionInput").value = text;
  document.getElementById("sbSpinner").classList.remove("show");
  sbPendingClarifyText = null;
  document.getElementById("sbClarifyBox").classList.remove("show");
}

function sbOnExecChange() {
  const ex = document.getElementById("sbExecutorSel").value;
  const note = document.getElementById("sbExecNote");
  if (ex === "otter") {
    note.textContent = "提示：Fossen Otter 6-DOF 欠驱动 + 海流模型已启用动力学感知分配与轻量在线探针（约 25~50 秒），请耐心等待。";
    note.style.display = "block";
  } else if (ex === "pid_aw_lpf") {
    note.textContent = "提示：二阶 Nomoto 执行器下微标定 + 分组优化约需 20~35 秒，请耐心等待。";
    note.style.display = "block";
  } else {
    note.style.display = "none";
  }
}

function sbOnAllocChange() {
  if (SERVER_MODE) sbPreviewAlloc();
}

function sbExportJson() {
  if (!sbMap) return;
  const blob = new Blob([JSON.stringify(sbMap, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = (sbMap.name || "custom_map") + ".json";
  a.click();
}

function sbImportJson(ev) {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = () => {
    try {
      const obj = JSON.parse(r.result);
      if (!obj || !Array.isArray(obj.usvs) || !Array.isArray(obj.targets)) throw new Error("缺少 usvs/targets 字段");
      sbMap = obj;
      if (!Array.isArray(sbMap.obstacles)) sbMap.obstacles = [];
      if (!Array.isArray(sbMap.world)) sbMap.world = [0, 180, 0, 180];
      sbPreviewAllocation = null;
      sbAllocComparison = null;
      sbMode = "edit";
      sbResetPlayer();
      const overlay = document.getElementById("emptyOverlay");
      if (overlay) overlay.classList.add("hidden");
      sbUpdateCounts();
      sbDrawEdit();
      if (SERVER_MODE) sbPreviewAlloc();
    } catch (e) { alert("导入地图 JSON 失败：" + e.message); }
  };
  r.readAsText(f);
  ev.target.value = "";
}

function sbAfterMapEdit() {
  sbUpdateCounts();
  sbDrawEdit();
  if (SERVER_MODE) sbPreviewAlloc();
}

// 拖拽微调结束后的统一刷新入口：重算「谁追谁」虚线 + 三算法对照表
function sbRefreshAllocPreview() {
  if (!sbActive || !SERVER_MODE || !sbMap) return;
  sbPreviewAlloc();
}

// 命中距离 < 15px 的已放置 USV / 目标船（换算到世界坐标距离做判定）
function sbHitEntity(wx, wy) {
  if (!sbMap) return null;
  const world = sbWorld();
  const pxPerM = (canvas.width - 52) / Math.max(1e-6, world[1] - world[0]);
  const hitR = 15.0 / Math.max(1e-6, pxPerM);
  let best = null, bestD = hitR;
  (sbMap.usvs || []).forEach((u, idx) => {
    const d = Math.hypot((Number(u.x) || 0) - wx, (Number(u.y) || 0) - wy);
    if (d < bestD) { bestD = d; best = { kind: "usv", idx: idx }; }
  });
  (sbMap.targets || []).forEach((t, idx) => {
    const d = Math.hypot((Number(t.x) || 0) - wx, (Number(t.y) || 0) - wy);
    if (d < bestD) { bestD = d; best = { kind: "target", idx: idx }; }
  });
  return best;
}

function sbSubmitClarify() {
  const reply = document.getElementById("sbClarifyReply").value.trim();
  if (!reply || !sbPendingClarifyText) return;
  const baseText = sbPendingClarifyText.split("\\n【用户澄清】")[0].split("（补充说明：")[0].trim();
  const merged = baseText + "\\n【用户澄清】：以本补充说明为准——" + reply;
  document.getElementById("sbMissionInput").value = merged;
  document.getElementById("sbClarifyReply").value = "";
  sbPendingClarifyText = null;
  document.getElementById("sbClarifyBox").classList.remove("show");
  sbRunMission();
}

function sbInitCanvasEvents() {
  canvas.addEventListener("mousedown", e => {
    if (!sbActive || sbMode !== "edit" || !sbMap) return;
    e.preventDefault();
    const [wx, wy] = sbFromPx(e.clientX, e.clientY);
    if (sbTool === "move" || sbTool === "view") {
      const hit = sbHitEntity(wx, wy);
      if (hit) {
        sbDraggingItem = hit;
        canvas.style.cursor = "grabbing";
      }
      return;
    }
    if (sbTool === "place_usv") {
      const nextId = sbMap.usvs.reduce((m, u) => Math.max(m, Number(u.id) || 0), 0) + 1;
      sbMap.usvs.push({ id: nextId, x: Math.round(wx * 10) / 10, y: Math.round(wy * 10) / 10, heading: 0.0, v_max: 4.0 });
      sbAfterMapEdit();
    } else if (sbTool === "place_target") {
      const used = new Set(sbMap.targets.map(t => String(t.id)));
      let k = 1;
      while (used.has("T" + k)) k++;
      const pol = document.getElementById("sbTgPolicy").value || "greedy";
      sbMap.targets.push({ id: "T" + k, x: Math.round(wx * 10) / 10, y: Math.round(wy * 10) / 10, heading: 0.0, v: 1.5, policy: pol });
      sbAfterMapEdit();
    } else if (sbTool === "draw_obs") {
      sbDraggingObs = { x: wx, y: wy, r: 5.0 };
      sbDrawEdit();
    } else if (sbTool === "delete") {
      let bestType = null, bestIdx = -1, bestD = 9.0;
      sbMap.usvs.forEach((u, i) => {
        const d = Math.hypot(u.x - wx, u.y - wy);
        if (d < bestD) { bestD = d; bestType = "u"; bestIdx = i; }
      });
      sbMap.targets.forEach((t, i) => {
        const d = Math.hypot(t.x - wx, t.y - wy);
        if (d < bestD) { bestD = d; bestType = "t"; bestIdx = i; }
      });
      sbMap.obstacles.forEach((o, i) => {
        const d = Math.hypot(o.x - wx, o.y - wy);
        if (d <= Number(o.r || 0) + 3.0) { bestD = 0; bestType = "o"; bestIdx = i; }
      });
      if (bestType === "u") sbMap.usvs.splice(bestIdx, 1);
      else if (bestType === "t") sbMap.targets.splice(bestIdx, 1);
      else if (bestType === "o") sbMap.obstacles.splice(bestIdx, 1);
      if (bestType) sbAfterMapEdit();
    }
  });
  canvas.addEventListener("mousemove", e => {
    if (!sbActive || sbMode !== "edit") return;
    if (sbDraggingItem && sbMap) {
      const [wx, wy] = sbFromPx(e.clientX, e.clientY);
      const world = sbWorld();
      const x = Math.max(world[0] + 2, Math.min(world[1] - 2, wx));
      const y = Math.max(world[2] + 2, Math.min(world[3] - 2, wy));
      const list = (sbDraggingItem.kind === "usv") ? sbMap.usvs : sbMap.targets;
      const item = list && list[sbDraggingItem.idx];
      if (item) {
        item.x = Math.round(x * 10) / 10;
        item.y = Math.round(y * 10) / 10;
        sbDrawEdit();
      }
      return;
    }
    if (!sbDraggingObs) return;
    const [wx, wy] = sbFromPx(e.clientX, e.clientY);
    sbDraggingObs.r = Math.max(3.0, Math.min(40.0, Math.hypot(wx - sbDraggingObs.x, wy - sbDraggingObs.y)));
    sbDrawEdit();
  });
  window.addEventListener("mouseup", () => {
    if (!sbActive || sbMode !== "edit") return;
    if (sbDraggingItem) {
      sbDraggingItem = null;
      canvas.style.cursor = (sbTool === "move") ? "grab" : "default";
      sbUpdateCounts();
      sbDrawEdit();
      sbRefreshAllocPreview();
      return;
    }
    if (!sbDraggingObs || !sbMap) return;
    const used = new Set(sbMap.obstacles.map(o => String(o.id)));
    let k = 1;
    while (used.has("O" + k)) k++;
    sbMap.obstacles.push({
      id: "O" + k,
      x: Math.round(sbDraggingObs.x * 10) / 10,
      y: Math.round(sbDraggingObs.y * 10) / 10,
      r: Math.round(sbDraggingObs.r * 10) / 10,
    });
    sbDraggingObs = null;
    sbAfterMapEdit();
  });
}

function sbDrawBase(world) {
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#06101b";
  ctx.fillRect(0, 0, W, H);
  const [bx0, by1] = sbToPx(world[0], world[2], world);
  const [bx1, by0] = sbToPx(world[1], world[3], world);
  const span = Math.max(1e-6, world[1] - world[0]);
  const step = Math.max(10, span / 12);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.10)";
  ctx.lineWidth = 1;
  for (let g = world[0]; g <= world[1] + 1e-6; g += step) {
    const [gx] = sbToPx(g, world[2], world);
    const [, gy] = sbToPx(world[0], g, world);
    ctx.beginPath(); ctx.moveTo(gx, by0); ctx.lineTo(gx, by1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(bx0, gy); ctx.lineTo(bx1, gy); ctx.stroke();
  }
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);
  return (canvas.width - 52) / span;
}

function sbDrawObstacles(obstacles, preview, world, scale) {
  const list = (obstacles || []).slice();
  list.forEach((o, i) => {
    const [ox, oy] = sbToPx(o.x, o.y, world);
    const rr = Math.max(2, Number(o.r || 0) * scale);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.arc(ox, oy, rr + 3.2 * scale, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(251, 146, 60, 0.48)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
    ctx.beginPath(); ctx.arc(ox, oy, rr, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(71, 85, 105, 0.82)";
    ctx.fill();
    ctx.strokeStyle = "#fb923c";
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.fillStyle = "#fde68a";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(o.id || ("O" + (i + 1)), ox, oy + 4);
    ctx.textAlign = "left";
  });
  if (preview) {
    const [ox, oy] = sbToPx(preview.x, preview.y, world);
    const rr = Math.max(3, preview.r * scale);
    ctx.beginPath(); ctx.arc(ox, oy, rr, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(251, 146, 60, 0.22)";
    ctx.fill();
    ctx.strokeStyle = "rgba(251, 146, 60, 0.95)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function sbDrawEdit() {
  if (!sbMap) return;
  const world = sbWorld();
  const scale = sbDrawBase(world);
  sbDrawObstacles(sbMap.obstacles, sbDraggingObs, world, scale);

  if (sbPreviewAllocation && Array.isArray(sbPreviewAllocation.groups)) {
    const uById = {};
    sbMap.usvs.forEach(u => { uById[Number(u.id)] = u; });
    const tById = {};
    sbMap.targets.forEach(t => { tById[String(t.id)] = t; });
    sbPreviewAllocation.groups.forEach((g, gi) => {
      const tg = tById[String(g.target_id)];
      if (!tg) return;
      const [ttx, tty] = sbToPx(tg.x, tg.y, world);
      (g.usv_ids || []).forEach(uid => {
        const u = uById[Number(uid)];
        if (!u) return;
        const [ux, uy] = sbToPx(u.x, u.y, world);
        ctx.save();
        ctx.setLineDash(g.role === "shadow" ? [2, 4] : [5, 4]);
        ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(ttx, tty);
        ctx.strokeStyle = g.role === "shadow" ? "rgba(251, 191, 36, 0.72)" : (SB_COLORS[gi % SB_COLORS.length] + "cc");
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      });
    });
  }

  sbMap.targets.forEach(t => {
    const [ttx, tty] = sbToPx(t.x, t.y, world);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc(ttx, tty, 15.0 * scale, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(248, 113, 113, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
    drawBoat(ttx, tty, ((Number(t.heading) || 0) * Math.PI / 180), "#f87171", `${t.id} (${t.policy || "greedy"})`, true);
  });
  sbMap.usvs.forEach((u, i) => {
    const [ux, uy] = sbToPx(u.x, u.y, world);
    drawBoat(ux, uy, ((Number(u.heading) || 0) * Math.PI / 180), SB_COLORS[i % SB_COLORS.length], `U${u.id}`, false);
  });

  document.getElementById("hudT").textContent = "0.0 s";
  document.getElementById("hudSep").textContent = "-";
  document.getElementById("hudSep").style.color = "var(--text)";
  document.getElementById("hudGap").textContent = "-";
  document.getElementById("hudGap").style.color = "var(--text)";
  const tot = sbMap.targets.length;
  const holdEl = document.getElementById("hudHold");
  holdEl.textContent = `已捕获 0 / ${tot}`;
  holdEl.style.color = "var(--amber)";
  const tgEl = document.getElementById("hudTg");
  tgEl.textContent = "-";
  tgEl.style.color = "var(--text)";
}

function sbRenderAllocMini(alloc, cmp, validation) {
  const tbody = document.querySelector("#sbAllocMini tbody");
  const hint = document.getElementById("sbAllocHint");
  if (!tbody) return;
  if (validation && validation.valid === false) {
    const errs = (validation.errors || []).join("；") || "地图非法";
    tbody.innerHTML = `<tr><td colspan="4" style="color:var(--red);">${errs}</td></tr>`;
    if (hint) hint.innerHTML = `<span style="color:var(--red);">${errs}</span>`;
    return;
  }
  const rows = (cmp && (cmp.rows || cmp.table)) || [];
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="4" style="color:var(--muted);">暂无对比数据</td></tr>`;
    return;
  }
  const order = ["greedy", "hungarian", "milp"];
  const byMethod = {};
  rows.forEach(r => { byMethod[r.method] = r; });
  const label = { greedy: "Greedy", hungarian: "Hungarian", milp: "MILP" };
  tbody.innerHTML = order.map(name => {
    const r = byMethod[name];
    if (!r) return "";
    const active = (alloc && (alloc.method === name || alloc.requested_method === name))
      || (cmp && cmp.best_method === name);
    const style = active ? ' style="background:rgba(56,189,248,0.12);"' : "";
    return `<tr${style}><td><b>${label[name]}</b></td><td>${r.feasible ? fmtNum(r.total_cost, 1) : "不可行"}</td><td>${r.path_crossings ?? "-"}</td><td>${fmtNum(r.ms, 1)} ms</td></tr>`;
  }).join("");
  if (hint && alloc) {
    if (alloc.feasible === false) {
      hint.innerHTML = `<span style="color:var(--red);">${alloc.reason || "分配不可行"}</span>`;
    } else {
      const gs = (alloc.groups || []).map(g => `<b>${g.target_id}</b>←U[${(g.usv_ids || []).join(",")}]`).join(" ｜ ");
      const q = (alloc.queued_targets || []).length ? ` ｜ 转火队列 ${alloc.queued_targets.join("→")}` : "";
      hint.innerHTML = `当前 <b>${String(alloc.method || "").toUpperCase()}</b>：${gs || "-"}${q}`;
    }
  }
}

async function sbPreviewAlloc() {
  if (!sbActive || !SERVER_MODE || !sbMap) return;
  const seq = ++sbPreviewSeq;
  try {
    const method = document.getElementById("sbAllocSel").value || "milp";
    const res = await fetch("/api/sandbox/alloc_preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ map_spec: sbMap, alloc_method: method }),
    });
    const data = await res.json();
    if (seq !== sbPreviewSeq || !sbActive) return;
    if (!res.ok) throw new Error(data.error || "分配预览失败");
    const val = data.validation || {};
    sbAllocComparison = data.comparison || null;
    if (val.valid === false) {
      sbPreviewAllocation = null;
      sbRenderAllocMini(null, sbAllocComparison, val);
    } else {
      sbPreviewAllocation = data.allocation || null;
      sbRenderAllocMini(sbPreviewAllocation, sbAllocComparison, val);
    }
    if (sbMode === "edit") sbDrawEdit();
  } catch (err) {
    if (seq !== sbPreviewSeq || !sbActive) return;
    const hint = document.getElementById("sbAllocHint");
    if (hint) hint.innerHTML = `<span style="color:var(--red);">分配预览失败：${err.message}</span>`;
  }
}

async function sbRunMission() {
  if (!sbActive || !SERVER_MODE || !sbMap) return;
  const mission = document.getElementById("sbMissionInput").value.trim();
  if (!mission) { alert("请先输入自然语言战术指令"); return; }
  document.getElementById("sbClarifyBox").classList.remove("show");
  const btn = document.getElementById("sbRunBtn");
  const sp = document.getElementById("sbSpinner");
  btn.disabled = true;
  sp.classList.add("show");
  try {
    const res = await fetch("/api/sandbox/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        map_spec: sbMap,
        mission: mission,
        alloc_method: document.getElementById("sbAllocSel").value,
        fidelity: document.getElementById("sbFidelitySel").value,
        executor: document.getElementById("sbExecutorSel").value,
        budget: parseInt(document.getElementById("sbBudgetInp").value || "8", 10),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "沙盘求解失败");
    if (!sbActive) return;
    sbLastPayload = data;
    sbRenderResult(data);
  } catch (err) {
    if (sbActive) alert("沙盘运行出错：" + err.message);
  } finally {
    btn.disabled = false;
    sp.classList.remove("show");
  }
}

function sbRenderResult(data) {
  if (!sbMap && data.map_spec) {
    sbMap = sbClone(data.map_spec);
    sbUpdateCounts();
  }
  const sbClarifyBox = document.getElementById("sbClarifyBox");
  if (data.status === "needs_clarification") {
    sbPendingClarifyText = (document.getElementById("sbMissionInput").value || "").trim();
    const parse = data.parse || {};
    document.getElementById("sbClarifyQ").textContent =
      parse.clarification_question || data.user_summary || "请补充具体要求。";
    if (sbClarifyBox) sbClarifyBox.classList.add("show");
  } else {
    sbPendingClarifyText = null;
    if (sbClarifyBox) sbClarifyBox.classList.remove("show");
  }
  sbPreviewAllocation = data.allocation || sbPreviewAllocation;
  sbAllocComparison = data.alloc_comparison || sbAllocComparison;
  sbRenderAllocMini(sbPreviewAllocation, sbAllocComparison, null);

  const tm = data.timings_ms || {};
  const stdResp = {
    status: data.status || "unknown",
    user_summary: data.user_summary || "",
    parse: data.parse || null,
    grounding: data.grounding || null,
    verification: data.verification || null,
    confirmation_card: data.confirmation_card || "",
    downstream: data.downstream || null,
    timings_ms: {
      total: tm.total || 0,
      parse: tm.parse || 0,
      grounding: tm.gate || 0,
      verification: tm.verify || 0,
      solve: tm.solve || 0,
    },
  };
  const rp = data.replay;
  const hasReplay = !!(rp && Array.isArray(rp.frames) && rp.frames.length);
  const payload = {
    mission_text: "自定义沙盘 · " + ((data.map_spec && data.map_spec.name) || (sbMap && sbMap.name) || "custom"),
    response: stdResp,
    replays: hasReplay ? [rp] : [],
    config: {
      fidelity: document.getElementById("sbFidelitySel").value,
      executor: document.getElementById("sbExecutorSel").value,
      scenario: "custom",
      budget: parseInt(document.getElementById("sbBudgetInp").value || "8", 10),
      seeds: [0],
      solve: true,
    },
  };
  sbPlayPayload = payload;
  sbMode = hasReplay ? "play" : "result";
  renderPayload(payload);
  sbAppendSandboxAudit(data);
  const overlay = document.getElementById("emptyOverlay");
  if (hasReplay) {
    overlay.classList.add("hidden");
    playing = true;
    document.getElementById("playBtn").textContent = "暂停";
  } else {
    overlay.classList.remove("hidden");
  }
}

function sbAppendSandboxAudit(data) {
  const dn = data.downstream || {};
  const m = dn.metrics || {};
  const mc = data.micro_calib_summary || {};
  const gv = document.getElementById("gateVerifPanel");
  if (gv) {
    let extra = "";
    if (mc && (mc.n_samples || mc.capture_rate !== undefined)) {
      extra += `<div class="kv-item"><b>在线微标定：</b>${mc.n_samples ?? 0} 样本 ｜ 捕获率 <b>${fmtNum((mc.capture_rate || 0) * 100, 1)}%</b> ｜ 耗时 ${fmtNum((mc.ms || 0) / 1000, 2)} s</div>`;
    }
    if (data.allocation) {
      const groups = (data.allocation.groups || []).map(gp => `${gp.target_id}←U[${(gp.usv_ids || []).join(",")}]`).join("；");
      const q = (data.allocation.queued_targets || []).length ? ` ｜ 转火队列 ${data.allocation.queued_targets.join("→")}` : "";
      extra += `<div class="kv-item"><b>传统分配（${String(data.allocation.method || "").toUpperCase()}）：</b>${groups || "-"}${q}</div>`;
    }
    if (extra) gv.insertAdjacentHTML("beforeend", extra);
  }

  const tbody = document.querySelector("#metricsTable tbody");
  if (tbody && m && Object.keys(m).length) {
    const capTimes = m.capture_times
      ? Object.keys(m.capture_times).map(k => `${k}: ${m.capture_times[k] === null ? "未捕获" : fmtNum(m.capture_times[k], 1) + " s"}`).join("，")
      : "-";
    const sws = Array.isArray(m.switch_events) ? m.switch_events : [];
    const swStr = sws.length
      ? `${sws.length} 次（${sws.map(e => "t=" + fmtNum(e.t, 1) + "s→" + (e.captured_target || "-")).join("，")}）`
      : "0 次";
    const gsMap = dn.group_strategies || {};
    const gsStr = Object.keys(gsMap).map(k => `${k}: ${(gsMap[k] || {}).strategy || "-"}`).join("，") || "-";
    const rows = [
      ["捕获进度", `${m.captured_count ?? 0} / ${m.total_targets ?? 0}`, "全部目标", (m.captured_count === m.total_targets && m.total_targets > 0) ? "PASS" : "FAIL"],
      ["各目标捕获耗时", capTimes, "—", ""],
      ["距障碍最近", m.min_obstacle_dist !== undefined ? fmtNum(m.min_obstacle_dist) + " m" : "-", "≥ 1.0 m", m.min_obstacle_dist !== undefined ? (Number(m.min_obstacle_dist) >= 1.0 ? "PASS" : "FAIL") : ""],
      ["序贯转火", swStr, "—", ""],
      ["编组策略", gsStr, "—", ""],
    ];
    tbody.insertAdjacentHTML("beforeend", rows.map(r => {
      const color = r[3] === "FAIL" ? "var(--red)" : (r[3] === "PASS" ? "var(--green)" : "var(--muted)");
      return `<tr><td>${r[0]}</td><td><b>${r[1]}</b></td><td>${r[2]}</td><td style="color:${color};font-weight:700;">${r[3] || "—"}</td></tr>`;
    }).join(""));
  }

  const head = document.getElementById("solveHead");
  if (head) {
    const cmp = data.alloc_comparison;
    if (cmp && Array.isArray(cmp.rows) && cmp.rows.length) {
      const label = { greedy: "Greedy", hungarian: "Hungarian", milp: "MILP" };
      const txt = cmp.rows.map(r => `${label[r.method] || r.method} 代价 ${fmtNum(r.total_cost, 1)} / 交叉 ${r.path_crossings ?? "-"}`).join(" ｜ ");
      head.insertAdjacentHTML("beforeend", `<div class="kv-item" style="margin-top:4px;color:var(--cyan);"><b>分配算法对比：</b>${txt} ｜ 最优 <b>${label[cmp.best_method] || cmp.best_method || "-"}</b></div>`);
    }
    if (m && m.min_obstacle_dist !== undefined && Number(m.min_obstacle_dist) < 2.0) {
      head.insertAdjacentHTML("beforeend", `<div style="margin-top:4px;color:var(--red);font-size:11px;font-weight:700;">⚠ 障碍净空 ${fmtNum(m.min_obstacle_dist)} m 低于 2.0 m 告警线</div>`);
    }
    const tm = data.timings_ms || {};
    if (tm && (tm.micro_calib || tm.solve)) {
      head.insertAdjacentHTML("beforeend", `<div class="kv-item" style="margin-top:4px;color:var(--muted);"><b>沙盘阶段耗时：</b>解析 ${fmtNum(tm.parse, 1)} ms ｜ 分配 ${fmtNum(tm.alloc, 1)} ms ｜ 微标定 ${fmtNum((tm.micro_calib || 0) / 1000, 2)} s ｜ 求解 ${fmtNum((tm.solve || 0) / 1000, 2)} s</div>`);
    }
  }
  const cc = document.getElementById("compareCard");
  if (cc) cc.style.display = "none";
}

function sbBackToEdit() {
  if (!sbActive) return;
  sbMode = "edit";
  sbResetPlayer();
  sbDraggingObs = null;
  sbDraggingItem = null;
  canvas.style.cursor = (sbTool === "move") ? "grab" : (sbTool === "view" ? "default" : "crosshair");
  const overlay = document.getElementById("emptyOverlay");
  if (overlay) overlay.classList.add("hidden");
  document.getElementById("playBtn").textContent = "暂停";
  const badge = document.getElementById("overallBadge");
  if (badge) { badge.textContent = "地图编辑中"; badge.className = "badge b-info"; }
  sbUpdateCounts();
  sbDrawEdit();
  if (SERVER_MODE) sbPreviewAlloc();
}
"""


def _html_template(initial_payload=None, interactive_server=True):
    init_json = json.dumps(initial_payload, ensure_ascii=False, default=str) if initial_payload else "null"
    presets_json = json.dumps(_PRESETS, ensure_ascii=False)
    sb_presets_json = json.dumps(
        {k: sb_map_spec.get_preset_map(k) for k in sb_map_spec.list_preset_maps()},
        ensure_ascii=False,
    )
    server_flag = "true" if interactive_server else "false"
    # Prevent </script> injection inside embedded JSON
    init_json = init_json.replace("</", "<\\/")
    presets_json = presets_json.replace("</", "<\\/")
    sb_presets_json = sb_presets_json.replace("</", "<\\/")
    sandbox_html = _sandbox_panel_html()
    sandbox_script = _sandbox_panel_script()

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>多 USV 协同围捕 · 自由自然语言智能决策演示台</title>
<style>
  :root {{
    --bg: #08121e;
    --panel: #0e1d2f;
    --panel2: #12263d;
    --border: #1f3b5c;
    --text: #e6f0fa;
    --muted: #8aa4c1;
    --cyan: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: radial-gradient(circle at 20% 0%, #10263f 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.5;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 24px; border-bottom: 1px solid var(--border);
    background: rgba(8, 18, 30, 0.88); backdrop-filter: blur(8px);
    position: sticky; top: 0; z-index: 20;
  }}
  header h1 {{ font-size: 18px; font-weight: 700; letter-spacing: 0.4px; }}
  header h1 span {{ color: var(--cyan); }}
  .pill {{
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
  }}
  .layout {{
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 16px;
    padding: 16px 20px 28px;
    max-width: 1520px;
    margin: 0 auto;
  }}
  @media (max-width: 1080px) {{
    .layout {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
  }}
  .card h2 {{
    font-size: 14px; font-weight: 700; color: var(--cyan);
    margin-bottom: 10px; display: flex; align-items: center; justify-content: space-between;
  }}
  .left-col {{ display: flex; flex-direction: column; gap: 14px; }}
  .right-col {{ display: flex; flex-direction: column; gap: 14px; }}
  textarea {{
    width: 100%; min-height: 92px; resize: vertical;
    background: #091524; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-size: 14px; font-family: inherit;
    outline: none; transition: border-color 0.2s;
  }}
  textarea:focus {{ border-color: var(--cyan); }}
  .controls-grid {{
    display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; margin-top: 10px;
  }}
  label.field {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); min-width: 0; }}
  select, input[type="number"] {{
    width: 100%; min-width: 0;
    background: #091524; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; font-size: 13px;
  }}
  .btn-primary {{
    margin-top: 12px; width: 100%; padding: 10px 14px; border: none; border-radius: 8px;
    background: linear-gradient(135deg, #0ea5e9, #2563eb);
    color: white; font-weight: 700; font-size: 14px; cursor: pointer;
    transition: opacity 0.2s, transform 0.1s;
  }}
  .btn-primary:hover {{ opacity: 0.92; }}
  .btn-primary:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .btn-secondary {{
    padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--text); font-size: 12px; cursor: pointer;
  }}
  .btn-secondary:hover {{ border-color: var(--cyan); color: var(--cyan); }}
  .btn-secondary.active {{ background: #164e63; border-color: var(--cyan); color: #e0f2fe; }}
  .preset-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .preset-btn {{
    text-align: left; padding: 8px 10px; border-radius: 8px;
    border: 1px solid var(--border); background: #0a1829; color: var(--text);
    cursor: pointer; font-size: 12px; transition: border-color 0.15s, background 0.15s;
  }}
  .preset-btn:hover {{ border-color: var(--cyan); background: #10243b; }}
  .preset-btn .pt {{ color: var(--cyan); font-weight: 600; display: block; margin-bottom: 2px; }}
  .preset-btn .pq {{ color: var(--muted); display: block; font-size: 11px; }}
  .clarify-box {{
    margin-top: 10px; padding: 10px 12px; border-radius: 8px;
    background: rgba(251, 191, 36, 0.12); border: 1px solid rgba(251, 191, 36, 0.5);
    font-size: 13px; display: none;
  }}
  .clarify-box.show {{ display: block; }}
  .stage-wrap {{
    display: grid; grid-template-columns: minmax(420px, 560px) 1fr; gap: 14px; align-items: start;
  }}
  @media (max-width: 1320px) {{
    .stage-wrap {{ grid-template-columns: 1fr; }}
  }}
  .canvas-box {{
    position: relative; background: #06101b; border: 1px solid var(--border);
    border-radius: 10px; padding: 10px;
  }}
  canvas#radar {{
    width: 100%; height: auto; aspect-ratio: 1 / 1; display: block; border-radius: 6px;
  }}
  .hud-row {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-top: 8px;
  }}
  .hud {{
    background: #0a1829; border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 8px; text-align: center;
  }}
  .hud .k {{ font-size: 11px; color: var(--muted); }}
  .hud .v {{ font-size: 15px; font-weight: 700; color: var(--text); margin-top: 2px; }}
  .player-bar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px;
  }}
  .player-bar input[type="range"] {{ flex: 1; min-width: 120px; accent-color: var(--cyan); }}
  .badge {{
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }}
  .b-pass {{ background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.45); }}
  .b-warn {{ background: rgba(251, 191, 36, 0.16); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.45); }}
  .b-block {{ background: rgba(248, 113, 113, 0.16); color: var(--red); border: 1px solid rgba(248, 113, 113, 0.45); }}
  .b-info {{ background: rgba(56, 189, 248, 0.16); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.45); }}
  .audit-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
  }}
  @media (max-width: 900px) {{
    .audit-grid {{ grid-template-columns: 1fr; }}
  }}
  .kv-list {{ font-size: 13px; display: flex; flex-direction: column; gap: 6px; }}
  .kv-item b {{ color: var(--muted); font-weight: 600; }}
  table.mtbl {{
    width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px;
  }}
  table.mtbl th, table.mtbl td {{
    padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left;
  }}
  table.mtbl th {{ color: var(--muted); font-weight: 600; }}
  pre.card-pre {{
    white-space: pre-wrap; font-family: inherit; font-size: 12px;
    background: #091524; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; color: #dbeafe; margin-top: 6px;
  }}
  .spinner {{
    display: none; align-items: center; gap: 8px; margin-top: 10px;
    font-size: 13px; color: var(--cyan);
  }}
  .spinner.show {{ display: flex; }}
  .dot {{
    width: 10px; height: 10px; border-radius: 50%; background: var(--cyan);
    animation: pulse 0.9s infinite alternate;
  }}
  @keyframes pulse {{ from {{ opacity: 0.3; transform: scale(0.8); }} to {{ opacity: 1; transform: scale(1.2); }} }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: var(--muted);
    margin-top: 8px; align-items: center;
  }}
  .lg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; margin-right: 4px; }}
  .empty-overlay {{
    position: absolute; inset: 10px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; text-align: center;
    background: rgba(6, 16, 27, 0.82); border-radius: 6px; padding: 24px;
    color: var(--muted); font-size: 14px;
  }}
  .empty-overlay.hidden {{ display: none; }}
  .mode-tab {{
    padding: 8px 14px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--muted); font-size: 13px; font-weight: 700;
    cursor: pointer; transition: border-color 0.15s, background 0.15s, color 0.15s;
  }}
  .mode-tab:hover {{ border-color: var(--cyan); color: var(--cyan); }}
  .mode-tab.active {{
    background: linear-gradient(135deg, #0ea5e9, #2563eb);
    border-color: transparent; color: #ffffff;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.55), 0 6px 16px rgba(14, 165, 233, 0.35);
  }}
  .sb-preset-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .sb-tool-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 10px; }}
  .sb-stat {{
    margin-top: 8px; font-size: 12px; color: var(--cyan); font-weight: 700;
    background: #091524; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
  }}
  .sb-hint {{ font-size: 11px; color: var(--muted); margin-top: 6px; line-height: 1.5; }}
  .sb-note {{
    margin-top: 6px; font-size: 11px; color: var(--amber);
    background: rgba(251, 191, 36, 0.10); border: 1px solid rgba(251, 191, 36, 0.40);
    border-radius: 6px; padding: 5px 8px;
  }}
  .sb-mini-title {{ margin-top: 10px; font-size: 11px; color: var(--muted); font-weight: 700; }}
  .sb-mini-tbl th, .sb-mini-tbl td {{ padding: 4px 5px; font-size: 11px; }}
  #sandboxLeftPanel textarea {{ min-height: 88px; }}
  #sbToolBar button.active {{ background: #164e63; border-color: var(--cyan); color: #e0f2fe; }}
</style>
</head>
<body>
<header>
  <h1>多 USV 协同围捕 · <span>自由自然语言智能决策演示台</span></h1>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
    <button class="mode-tab active" id="tabStd" onclick="switchAppMode('standard')">标准基准模式</button>
    <button class="mode-tab" id="tabSandbox" onclick="switchAppMode('sandbox')">自定义地图沙盘（多目标 + 障碍物）</button>
    <span class="pill" id="modePill">自包含主干 ship_code</span>
    <button class="btn-secondary" id="pinBtn" style="display:none;" onclick="pinForCompare()">固定为对照 A</button>
    <button class="btn-secondary" id="exportBtn" style="display:none;" onclick="exportHtml()">导出离线 HTML</button>
  </div>
</header>

<div class="layout" id="standardView">
  <!-- 左侧输入与控制（标准基准模式，保持零改动） -->
  <div class="left-col" id="stdLeftPanel">
    <div class="card" id="inputCard">
      <h2>任务下达与环境配置</h2>
      <textarea id="missionInput" placeholder="输入自由中文围捕任务，例如：目标横穿过来，尽量省电，一分钟左右围住就行，安全第一"></textarea>
      <div class="clarify-box" id="clarifyBox">
        <div style="color:var(--amber);font-weight:700;margin-bottom:4px;">需要补充澄清：</div>
        <div id="clarifyQuestion"></div>
        <div style="margin-top:8px;display:flex;gap:6px;">
          <input id="clarifyReply" type="text" placeholder="输入你的补充回答..." style="flex:1;background:#091524;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:12px;" />
          <button class="btn-secondary active" onclick="submitClarify()">补充并重跑</button>
        </div>
      </div>
      <div class="controls-grid">
        <label class="field">物理保真度
          <select id="fidelitySel">
            <option value="B2">B2（名义运动学）</option>
            <option value="B3">B3（延迟+丢包+噪声）</option>
          </select>
        </label>
        <label class="field">底层执行器
          <select id="executorSel">
            <option value="ideal">ideal（一阶运动学）</option>
            <option value="pid_aw_lpf">pid_aw_lpf（Nomoto 抗饱和）</option>
            <option value="otter">otter（Fossen 6-DOF 欠驱动 + 海流）</option>
          </select>
        </label>
        <label class="field">目标场景
          <select id="scenarioSel">
            <option value="auto">auto（自动识别）</option>
            <option value="straight">straight（直线逃逸）</option>
            <option value="greedy">greedy（贪心躲避）</option>
            <option value="cross">cross（侧向横穿）</option>
          </select>
        </label>
        <label class="field">BO 优化预算
          <input id="budgetInp" type="number" min="4" max="40" value="12" />
        </label>
      </div>
      <button class="btn-primary" id="runBtn" onclick="runCurrent()">生成围捕策略并可视化演示</button>
      <div class="spinner" id="spinner"><div class="dot"></div><span>正在解析语义、运行 0% FPR 证伪电池并执行闭环优化...</span></div>
      <div id="refineBox" style="display:none;margin-top:12px;padding-top:10px;border-top:1px solid var(--border);">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <span style="font-size:12px;color:var(--green);font-weight:700;">多轮增量改需求（当前 <span id="revBadge">v1</span>）</span>
          <button class="btn-secondary" id="undoBtn" onclick="undoRefine()" style="font-size:11px;padding:3px 8px;">回退上一版</button>
        </div>
        <div style="display:flex;gap:6px;">
          <input id="refineInput" type="text" placeholder="如：队形再铺开点，时间放宽到85秒" style="flex:1;min-width:0;background:#091524;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:12px;" />
          <button class="btn-secondary active" onclick="submitRefine()">增量更新</button>
        </div>
      </div>
    </div>

    <div class="card" id="presetCard">
      <h2>一键体验典型场景</h2>
      <div class="preset-list" id="presetList"></div>
    </div>

    <div class="card" id="midReplanCard">
      <h2>中途动态重规划演练（在线切策略）</h2>
      <div class="controls-grid" style="margin-top:0;">
        <label class="field">演练场景
          <select id="midScenarioSel">
            <option value="greedy">greedy（贪心躲避）</option>
            <option value="straight">straight（直线逃逸）</option>
            <option value="cross">cross（侧向横穿）</option>
          </select>
        </label>
        <label class="field">切换时刻（秒）
          <input id="midSwitchInp" type="number" min="4" max="60" step="1" value="16" />
        </label>
      </div>
      <label class="field" style="margin-top:8px;">中途新指令
        <input id="midMissionInp" type="text" value="现在要求更加稳妥，最小安全间距提高到5.5米，安全第一"
               style="width:100%;min-width:0;background:#091524;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:12px;" />
      </label>
      <button class="btn-primary" id="midReplanBtn" onclick="runMidReplan()">启动中途重规划对比</button>
    </div>
  </div>

{sandbox_html}

  <!-- 右侧动画舞台 + 4 阶段审计 -->
  <div class="right-col">
    <div class="card">
      <h2>
        <span>实时 2D 围捕仿真与策略评估</span>
        <span id="overallBadge" class="badge b-info">等待任务</span>
      </h2>
      <div class="stage-wrap">
        <div class="canvas-box">
          <canvas id="radar" width="600" height="600"></canvas>
          <div class="empty-overlay" id="emptyOverlay">
            <div style="font-size:16px;color:var(--text);font-weight:700;margin-bottom:6px;" id="overlayTitle">准备就绪</div>
            <div id="overlayDesc">在左侧输入自由中文围捕任务或点击内置示例，点击「生成围捕策略并可视化演示」即可自动播放围捕过程。</div>
          </div>
          <div class="hud-row">
            <div class="hud"><div class="k">仿真时间</div><div class="v" id="hudT">0.0 s</div></div>
            <div class="hud"><div class="k">实时最小间距</div><div class="v" id="hudSep">-</div></div>
            <div class="hud"><div class="k">实时角间隙</div><div class="v" id="hudGap">-</div></div>
            <div class="hud"><div class="k">捕获保持</div><div class="v" id="hudHold">0.0 / 3.0 s</div></div>
            <div class="hud"><div class="k">距目标最近</div><div class="v" id="hudTg">-</div></div>
          </div>
          <div class="player-bar">
            <button class="btn-secondary active" id="playBtn" onclick="togglePlay()">暂停</button>
            <button class="btn-secondary" onclick="restartAnim()">重播</button>
            <input type="range" id="scrubber" min="0" max="0" value="0" oninput="scrubTo(this.value)" />
            <span id="speedBtns" style="display:flex;gap:4px;">
              <button class="btn-secondary" data-spd="1" onclick="setSpeed(1)">1×</button>
              <button class="btn-secondary active" data-spd="2" onclick="setSpeed(2)">2×</button>
              <button class="btn-secondary" data-spd="4" onclick="setSpeed(4)">4×</button>
              <button class="btn-secondary" data-spd="8" onclick="setSpeed(8)">8×</button>
            </span>
          </div>
          <div class="player-bar" id="seedBar" style="margin-top:6px;"></div>
          <div class="legend">
            <span><i class="lg-dot" style="background:#38bdf8;"></i>USV-1</span>
            <span><i class="lg-dot" style="background:#34d399;"></i>USV-2</span>
            <span><i class="lg-dot" style="background:#a78bfa;"></i>USV-3</span>
            <span><i class="lg-dot" style="background:#f87171;"></i>目标船（红虚圈=15m捕获圈，橙虚圈=目标防撞区，亮绿=已占扇区）</span>
          </div>
          <div style="margin-top:10px;display:grid;grid-template-columns: repeat(3, minmax(0, 1fr));gap:8px;">
            <div style="background:#091524;border:1px solid var(--border);border-radius:6px;padding:6px;">
              <div style="font-size:11px;color:var(--cyan);margin-bottom:4px;">最小间距曲线 min_pair_dist(t)</div>
              <canvas id="chartSep" width="260" height="90" style="width:100%;height:90px;display:block;"></canvas>
            </div>
            <div style="background:#091524;border:1px solid var(--border);border-radius:6px;padding:6px;">
              <div style="font-size:11px;color:var(--amber);margin-bottom:4px;">扇区角间隙曲线 sector_gap(t)</div>
              <canvas id="chartGap" width="260" height="90" style="width:100%;height:90px;display:block;"></canvas>
            </div>
            <div style="background:#091524;border:1px solid var(--border);border-radius:6px;padding:6px;">
              <div style="font-size:11px;color:#fb923c;margin-bottom:4px;">距目标曲线 min_target_dist(t)</div>
              <canvas id="chartTg" width="220" height="90" style="width:100%;height:90px;display:block;"></canvas>
            </div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:12px;">
          <div class="card" style="background:#0a1829;">
            <h2>④ 规约确认卡（确定性中文反译）</h2>
            <pre class="card-pre" id="confirmCard">暂无规约确认卡</pre>
          </div>
          <div class="card" style="background:#0a1829;">
            <h2>⑤ 闭环指标达标对照</h2>
            <div class="kv-list" id="solveHead" style="margin-bottom:6px;"></div>
            <table class="mtbl" id="metricsTable">
              <thead><tr><th>指标</th><th>实测均值</th><th>约束要求</th><th>判定</th></tr></thead>
              <tbody><tr><td colspan="4" style="color:var(--muted);">尚未执行闭环求解</td></tr></tbody>
            </table>
            <div id="attribBox" style="margin-top:8px;font-size:12px;color:var(--muted);"></div>
          </div>
          <div class="card" id="compareCard" style="background:#0a1829;display:none;">
            <h2>⑥ 并排对照（对照 A vs 当前运行 B）</h2>
            <table class="mtbl" id="compareTable">
              <thead><tr><th>指标</th><th>对照 A</th><th>当前 B</th><th>变化</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
          <div class="card" id="midSummaryCard" style="background:#0a1829;display:none;">
            <h2>⑦ 中途动态重规划对比（在线重规划 vs 反事实基线）</h2>
            <div class="kv-list" id="midSummaryBox"></div>
          </div>
        </div>
      </div>
    </div>

    <div class="audit-grid">
      <div class="card">
        <h2>① 语义解析（场景 + 标定解耦 CLARA）</h2>
        <div class="kv-list" id="parsePanel"><span style="color:var(--muted);">等待运行</span></div>
      </div>
      <div class="card">
        <h2>② 标定落地与静态物理门控 &amp; ③ 两级证伪防线</h2>
        <div class="kv-list" id="gateVerifPanel"><span style="color:var(--muted);">等待运行</span></div>
      </div>
    </div>
  </div>
</div>

<script>
const SERVER_MODE = {server_flag};
const PRESETS = {presets_json};
const INITIAL_PAYLOAD = {init_json};

const CN_NAME = {{
  capture_time: "捕获时间", min_pair_dist: "最小安全间距", sector_gap: "扇区角间隙",
  path_length: "总航程", collision_steps: "碰撞步数", thrust_peak: "推力峰值", turn_time: "转向时间",
  min_obstacle_dist: "障碍净空"
}};
const UNIT = {{
  capture_time: "s", min_pair_dist: "m", sector_gap: "°",
  path_length: "m", collision_steps: "步", thrust_peak: "°", turn_time: "s",
  min_obstacle_dist: "m"
}};
const BETTER = {{
  capture_time: "min", min_pair_dist: "max", sector_gap: "min",
  path_length: "min", collision_steps: "min", thrust_peak: "min", turn_time: "min",
  min_obstacle_dist: "max"
}};
const USV_COLORS = ["#38bdf8", "#34d399", "#a78bfa"];
const SB_COLORS = ["#38bdf8", "#34d399", "#a78bfa", "#f472b6", "#facc15", "#2dd4bf", "#fb923c", "#60a5fa"];

let currentPayload = null;
let pinnedCompare = null;
let currentSeedIdx = 0;
let frameIdx = 0;
let playing = false;
let speedMult = 2;
let lastTs = 0;
let accMs = 0;
let pendingClarifyText = null;

const canvas = document.getElementById("radar");
const ctx = canvas.getContext("2d");

function initUI() {{
  if (!SERVER_MODE) {{
    document.getElementById("modePill").textContent = "离线演示快照（单文件可回放）";
    document.getElementById("runBtn").disabled = true;
    document.getElementById("runBtn").textContent = "离线静态展示模式（请运行 python demo_visual.py 启动交互台）";
    document.getElementById("presetCard").style.display = "none";
    document.getElementById("midReplanCard").style.display = "none";
  }} else {{
    document.getElementById("exportBtn").style.display = "inline-block";
    document.getElementById("pinBtn").style.display = "inline-block";
    const list = document.getElementById("presetList");
    PRESETS.forEach(([title, fid, exec, text]) => {{
      const btn = document.createElement("button");
      btn.className = "preset-btn";
      btn.innerHTML = `<span class="pt">${{title}}</span><span class="pq">「${{text}}」</span>`;
      btn.onclick = () => {{
        document.getElementById("missionInput").value = text;
        document.getElementById("fidelitySel").value = fid;
        document.getElementById("executorSel").value = exec;
        document.getElementById("scenarioSel").value = "auto";
        pendingClarifyText = null;
        document.getElementById("clarifyBox").classList.remove("show");
        runCurrent();
      }};
      list.appendChild(btn);
    }});
  }}
  if (INITIAL_PAYLOAD) {{
    document.getElementById("missionInput").value = INITIAL_PAYLOAD.mission_text || "";
    if (INITIAL_PAYLOAD.mode === "sandbox") {{
      document.getElementById("sbMissionInput").value = INITIAL_PAYLOAD.mission_text || "";
      const sbInitResult = INITIAL_PAYLOAD.sandbox_result || null;
      setTimeout(() => {{
        switchAppMode("sandbox");
        if (sbInitResult) sbRenderResult(sbInitResult);
      }}, 0);
    }} else {{
      if (INITIAL_PAYLOAD.config) {{
        document.getElementById("fidelitySel").value = INITIAL_PAYLOAD.config.fidelity || "B2";
        document.getElementById("executorSel").value = INITIAL_PAYLOAD.config.executor || "ideal";
        document.getElementById("scenarioSel").value = INITIAL_PAYLOAD.config.scenario || "auto";
        document.getElementById("budgetInp").value = INITIAL_PAYLOAD.config.budget || 12;
      }}
      renderPayload(INITIAL_PAYLOAD);
    }}
  }} else {{
    drawBlankGrid();
  }}
  requestAnimationFrame(animLoop);
}}

async function runMissionText(text) {{
  const btn = document.getElementById("runBtn");
  const sp = document.getElementById("spinner");
  btn.disabled = true;
  sp.classList.add("show");
  try {{
    const body = {{
      mission: text,
      fidelity: document.getElementById("fidelitySel").value,
      executor: document.getElementById("executorSel").value,
      scenario: document.getElementById("scenarioSel").value,
      budget: parseInt(document.getElementById("budgetInp").value || "12", 10),
    }};
    const res = await fetch("/api/run", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(body),
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "请求失败");
    renderPayload(data);
  }} catch (err) {{
    alert("运行出错：" + err.message);
  }} finally {{
    btn.disabled = false;
    sp.classList.remove("show");
  }}
}}

function runCurrent() {{
  const text = document.getElementById("missionInput").value.trim();
  if (!text) return;
  pendingClarifyText = null;
  document.getElementById("clarifyBox").classList.remove("show");
  runMissionText(text);
}}

function submitClarify() {{
  const reply = document.getElementById("clarifyReply").value.trim();
  if (!reply || !pendingClarifyText) return;
  const baseText = pendingClarifyText.split("\\n【用户澄清】")[0].split("（补充说明：")[0].trim();
  const merged = baseText + "\\n【用户澄清】：以本补充说明为准——" + reply;
  document.getElementById("missionInput").value = merged;
  document.getElementById("clarifyReply").value = "";
  pendingClarifyText = null;
  document.getElementById("clarifyBox").classList.remove("show");
  runMissionText(merged);
}}

async function runMidReplan() {{
  const btn = document.getElementById("midReplanBtn");
  const sp = document.getElementById("spinner");
  btn.disabled = true;
  sp.classList.add("show");
  try {{
    const body = {{
      scenario: document.getElementById("midScenarioSel").value,
      t_switch: parseFloat(document.getElementById("midSwitchInp").value || "16"),
      seed: 0,
      fidelity: document.getElementById("fidelitySel").value,
      mission_initial: (document.getElementById("missionInput").value || "").trim() || "目标主动躲避，70秒内尽快围住，安全第一",
      mission_mid: document.getElementById("midMissionInp").value.trim() || "现在要求更加稳妥，最小安全间距提高到5.5米，安全第一",
    }};
    const res = await fetch("/api/mid_replan", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(body),
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "中途重规划失败");
    renderPayload(data);
  }} catch (err) {{
    alert("中途重规划演练出错：" + err.message);
  }} finally {{
    btn.disabled = false;
    sp.classList.remove("show");
  }}
}}

async function exportHtml() {{
  if (!currentPayload) return;
  const res = await fetch("/api/export", {{ method: "POST" }});
  const data = await res.json();
  if (data.path) alert("已导出离线可回放演示页：\\n" + data.path);
}}

function pinForCompare() {{
  if (!currentPayload) return;
  pinnedCompare = JSON.parse(JSON.stringify(currentPayload));
  document.getElementById("pinBtn").classList.add("active");
  const cfg = pinnedCompare.config || {{}};
  const st = (pinnedCompare.response && pinnedCompare.response.spec_state) || {{}};
  document.getElementById("pinBtn").textContent = `已固定 A (${{cfg.fidelity || "B2"}}/v${{st.revision || 1}})`;
  updateCompareCard();
}}

function updateCompareCard() {{
  const card = document.getElementById("compareCard");
  if (!pinnedCompare || !currentPayload) {{ card.style.display = "none"; return; }}
  const mA = (pinnedCompare.response && pinnedCompare.response.downstream && pinnedCompare.response.downstream.metrics) || null;
  const mB = (currentPayload.response && currentPayload.response.downstream && currentPayload.response.downstream.metrics) || null;
  if (!mA || !mB) {{ card.style.display = "none"; return; }}
  card.style.display = "block";
  const rows = [
    ["策略", (pinnedCompare.response.downstream.best_strategy || "-"), (currentPayload.response.downstream.best_strategy || "-"), "—"],
    ["捕获时间", fmtNum(mA.capture_time) + " s", fmtNum(mB.capture_time) + " s", fmtNum(mB.capture_time - mA.capture_time) + " s"],
    ["最小间距", fmtNum(mA.min_pair_dist) + " m", fmtNum(mB.min_pair_dist) + " m", fmtNum(mB.min_pair_dist - mA.min_pair_dist) + " m"],
    ["距目标最近", fmtNum(mA.min_target_dist) + " m", fmtNum(mB.min_target_dist) + " m", fmtNum(mB.min_target_dist - mA.min_target_dist) + " m"],
    ["扇区角间隙", fmtNum(mA.sector_gap, 1) + "°", fmtNum(mB.sector_gap, 1) + "°", fmtNum(mB.sector_gap - mA.sector_gap, 1) + "°"],
    ["总航程", fmtNum(mA.path_length, 1) + " m", fmtNum(mB.path_length, 1) + " m", fmtNum(mB.path_length - mA.path_length, 1) + " m"],
  ];
  document.querySelector("#compareTable tbody").innerHTML = rows.map(r => `<tr><td>${{r[0]}}</td><td>${{r[1]}}</td><td><b>${{r[2]}}</b></td><td style="color:var(--cyan);">${{r[3]}}</td></tr>`).join("");
}}

async function submitRefine() {{
  const txt = document.getElementById("refineInput").value.trim();
  if (!txt) return;
  const sp = document.getElementById("spinner");
  sp.classList.add("show");
  try {{
    const res = await fetch("/api/refine", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ followup: txt, budget: parseInt(document.getElementById("budgetInp").value || "12", 10) }}),
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "增量修改失败");
    document.getElementById("refineInput").value = "";
    renderPayload(data);
  }} catch (err) {{
    alert("增量修改失败：" + err.message);
  }} finally {{
    sp.classList.remove("show");
  }}
}}

async function undoRefine() {{
  const res = await fetch("/api/rollback", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ budget: parseInt(document.getElementById("budgetInp").value || "12", 10) }}),
  }});
  const data = await res.json();
  if (!res.ok) {{ alert(data.error || "没有可回退版本"); return; }}
  renderPayload(data);
}}

function drawTelemetryCharts(rp) {{
  const frames = rp.frames || [];
  if (!frames.length) return;
  const thrs = (currentPayload && currentPayload.response && (
    (currentPayload.response.grounding && currentPayload.response.grounding.thresholds)
    || (currentPayload.response.downstream && currentPayload.response.downstream.thresholds)
  )) || {{}};
  function frameMinTg(f) {{
    if (typeof f.min_tg === "number" && Number.isFinite(f.min_tg)) return f.min_tg;
    if (Array.isArray(f.targets) && f.targets.length) {{
      let best = Infinity;
      (f.usvs || []).forEach(u => f.targets.forEach(t => {{
        best = Math.min(best, Math.hypot(u.x - t.x, u.y - t.y));
      }}));
      return Number.isFinite(best) ? best : 0;
    }}
    const ds = (f.usvs || []).map(u => Math.hypot(u.x - f.tg.x, u.y - f.tg.y));
    return ds.length ? Math.min(...ds) : 0;
  }}
  function drawOne(canvasId, key, color, thrVal, yMinFixed, yMaxFixed, valueFn, refLines) {{
    const c = document.getElementById(canvasId);
    if (!c) return;
    const g = c.getContext("2d"), W = c.width, H = c.height, padL = 30, padR = 8, padT = 8, padB = 16;
    g.fillStyle = "#06101b"; g.fillRect(0, 0, W, H);
    const readVal = f => Number(valueFn ? valueFn(f) : (f[key] || 0));
    const vals = frames.map(readVal);
    const yMin = yMinFixed !== null && yMinFixed !== undefined ? yMinFixed : Math.min(...vals);
    const refVals = (refLines || []).map(r => Number(r.v));
    if (thrVal !== undefined && thrVal !== null) refVals.push(Number(thrVal));
    const yMax = Math.max(yMaxFixed || 1, ...vals, ...refVals) * 1.05;
    const tMax = Math.max(1, frames[frames.length - 1].t);
    const tx = t => padL + (t / tMax) * (W - padL - padR);
    const ty = v => H - padB - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * (H - padT - padB);
    // 水平阈值 / 参考虚线
    const allRefLines = (refLines && refLines.length)
      ? refLines
      : (thrVal !== undefined && thrVal !== null ? [{{ v: Number(thrVal), color: "rgba(248,113,113,0.75)" }}] : []);
    allRefLines.forEach(r => {{
      const yThr = ty(Number(r.v));
      g.save(); g.setLineDash([4, 3]); g.strokeStyle = r.color || "rgba(248,113,113,0.75)"; g.lineWidth = 1.2;
      g.beginPath(); g.moveTo(padL, yThr); g.lineTo(W - padR, yThr); g.stroke(); g.restore();
    }});
    // Curve
    g.strokeStyle = color; g.lineWidth = 1.8; g.beginPath();
    frames.forEach((f, i) => {{ const x = tx(f.t), y = ty(readVal(f)); if (i === 0) g.moveTo(x, y); else g.lineTo(x, y); }});
    g.stroke();
    // Playhead
    const curT = frames[Math.min(frameIdx, frames.length - 1)].t;
    const px = tx(curT);
    g.strokeStyle = "#ffffff88"; g.lineWidth = 1; g.beginPath(); g.moveTo(px, padT); g.lineTo(px, H - padB); g.stroke();
    // Y axis ticks
    g.fillStyle = "#8aa4c1"; g.font = "10px sans-serif";
    g.fillText(fmtNum(yMax, 0), 2, padT + 8);
    g.fillText(fmtNum(yMin, 0), 2, H - padB);
  }}
  drawOne("chartSep", "min_sep", "#38bdf8", thrs.min_pair_dist, 0, 12);
  drawOne("chartGap", "gap", "#fbbf24", thrs.sector_gap, 100, 360);
  const safeTg = (rp.target_safe_dist && Number(rp.target_safe_dist) > 0) ? Number(rp.target_safe_dist) : 3.8;
  drawOne("chartTg", "min_tg", "#fb923c", null, 0, null, frameMinTg, [
    {{ v: 2.0, color: "rgba(248, 113, 113, 0.85)" }},
    {{ v: safeTg, color: "rgba(251, 146, 60, 0.70)" }},
  ]);
}}

function fmtNum(v, d=2) {{
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const n = Number(v);
  return Math.abs(n - Math.round(n)) < 1e-6 ? String(Math.round(n)) : n.toFixed(d).replace(/\\.?0+$/, "");
}}

function fmtMs(ms) {{
  if (ms === null || ms === undefined) return "-";
  const v = Number(ms);
  return v >= 1000 ? (v / 1000).toFixed(2) + " s" : v.toFixed(1) + " ms";
}}

function fmt2(v) {{
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toFixed(2);
}}

function renderPayload(payload) {{
  currentPayload = payload;
  const resp = payload.response || {{}};
  const st = resp.status || "unknown";
  const badge = document.getElementById("overallBadge");
  const badgeMap = {{
    solved: ["求解通过", "b-pass"],
    solve_failed: ["上游通过 · 闭环未达标", "b-warn"],
    verified_ready: ["上游认证通过", "b-info"],
    infeasible: ["物理不可行 · 门控拦截", "b-block"],
    unmeasurable: ["包含不可测项 · 显式拒识", "b-block"],
    needs_clarification: ["任务歧义 · 需澄清", "b-warn"],
    verification_failed: ["Tier-1 证伪拦截", "b-block"],
    insufficient_force: ["兵力不足 · 无法合围", "b-block"],
  }};
  const [btxt, bcls] = badgeMap[st] || [st, "b-info"];
  badge.textContent = btxt;
  badge.className = "badge " + bcls;

  // Clarify box
  const cbox = document.getElementById("clarifyBox");
  if (st === "needs_clarification" && SERVER_MODE) {{
    pendingClarifyText = payload.mission_text;
    document.getElementById("clarifyQuestion").textContent = (resp.parse && resp.parse.clarification_question) || "请补充具体要求。";
    cbox.classList.add("show");
  }} else {{
    cbox.classList.remove("show");
  }}

  // Panel 1: Parse
  const p = resp.parse || {{}};
  const sem = p.semantic_spec || {{}};
  const cons = (sem.constraints || []).map(c => {{
    const m = c.metric;
    const sym = String(c.dir || "<=").startsWith("<") ? "≤" : "≥";
    const thr = c.threshold !== undefined && c.threshold !== null ? `${{fmtNum(c.threshold)}} ${{UNIT[m] || ""}}` : `定性等级 ${{c.level || "medium"}}`;
    return `${{CN_NAME[m] || m}} ${{c.threshold != null ? sym + " " : ""}}${{thr}}`;
  }}).join("；") || "无";
  const unm = (sem.unmeasurable || []).map(u => typeof u === "string" ? u : (u.raw_text || "")).filter(Boolean).join("；");
  const t = resp.timings_ms || {{}};
  document.getElementById("parsePanel").innerHTML = `
    <div class="kv-item"><b>分类状态：</b>${{p.status || "-"}} ｜ <b>目标场景：</b>${{p.scenario || "-"}}（${{p.scenario_source || "-"}}）</div>
    <div class="kv-item"><b>解析说明：</b>${{p.reason || "-"}}</div>
    <div class="kv-item"><b>抽取约束：</b>${{cons}}</div>
    <div class="kv-item"><b>优先级序：</b>${{(sem.priority || []).map(m => CN_NAME[m] || m).join(" > ") || "-"}}</div>
    ${{unm ? `<div class="kv-item" style="color:var(--red);"><b>不可测拒识：</b>${{unm}}</div>` : ""}}
    ${{p.clarification_question ? `<div class="kv-item" style="color:var(--amber);"><b>澄清追问：</b>${{p.clarification_question}}</div>` : ""}}
    <div class="kv-item"><b>阶段耗时：</b>总计 ${{fmtMs(t.total)}}（解析 ${{fmtMs(t.parse)}} | 门控 ${{fmtMs(t.grounding)}} | 证伪 ${{fmtMs(t.verification)}} | 求解 ${{fmtMs(t.solve)}}）</div>
  `;

  // Panel 2 & 3: Grounding + Verification
  const g = resp.grounding;
  const v = resp.verification;
  let gvHtml = "";
  if (g) {{
    const rep = g.static_report || {{}};
    const rate = rep.joint_rate != null ? (Number(rep.joint_rate) * 100).toFixed(1) + "%" : "-";
    gvHtml += `<div class="kv-item"><b>② 标定门控：</b>${{g.status}}（${{g.feasible ? "物理可行" : "不可行拦截"}}）｜ 样本命中 ${{rep.joint_hits ?? "-"}} / ${{rep.total_feasible_samples ?? "-"}}（${{rate}}）</div>`;
    if (g.gap_summary) gvHtml += `<div class="kv-item" style="color:var(--red);"><b>缺口诊断：</b>${{g.gap_summary}}</div>`;
  }} else {{
    gvHtml += `<div class="kv-item" style="color:var(--muted);">② 标定门控：上游提前拦截，未进入（0 仿真开销）</div>`;
  }}
  if (v) {{
    const bg = v.binding_gate || {{}};
    const t1 = v.tier1_report || {{}};
    gvHtml += `<div class="kv-item"><b>③ Binding Gate：</b>${{bg.consistent ? "绑定一致" : "存在偏差（降级）"}} ｜ <b>Tier-1 证伪电池：</b><span style="color:${{t1.flagged ? "var(--red)" : "var(--green)"}};font-weight:700;">${{t1.flagged ? "FLAGGED" : "PASS"}}</span>（${{fmtMs(t1.ms)}}）</div>`;
    if (t1.convictions && t1.convictions.length) {{
      gvHtml += `<div class="kv-item" style="color:var(--red);"><b>反证详情：</b>${{t1.convictions.map(x => `[${{x.class}}] ${{x.detail}}`).join("；")}}</div>`;
    }}
  }}
  if (payload.mid_replan_summary) {{
    gvHtml = `<div class="kv-item" style="color:var(--cyan);"><b>②③ 中途重规划模式：</b>不重跑 t=0 全量门控/证伪，直接在中途快照 s(t_switch) 上做在线残余时间重规划，右侧 ⑦ 卡片给出前后段策略与反事实对比。</div>`;
  }}
  document.getElementById("gateVerifPanel").innerHTML = gvHtml;

  // Panel 4: Confirmation card
  document.getElementById("confirmCard").textContent = resp.confirmation_card || "（任务未通过门控/解析，未生成确认卡）";

  // Panel 5: Downstream metrics
  const dn = resp.downstream;
  const tbody = document.querySelector("#metricsTable tbody");
  const headEl = document.getElementById("solveHead");
  const attrEl = document.getElementById("attribBox");
  if (dn && dn.metrics) {{
    let headHtml = `<div class="kv-item"><b>最优策略：</b><span style="color:var(--cyan);font-weight:700;">${{dn.best_strategy}}</span> ｜ <b>累计评估：</b>${{dn.total_evals ?? "-"}} 次 ｜ <b>全程捕获：</b>${{dn.metrics.captured ? "是" : "否"}}</div>`;
    const wm = dn.worst_seed_metrics || {{}};
    const wWarns = Array.isArray(dn.safety_warnings) ? dn.safety_warnings : [];
    const hasWorst = wm && typeof wm === "object" && Object.keys(wm).length > 0;
    if (hasWorst) {{
      const wWarned = (dn.worst_seed_passed === false) || wWarns.length > 0;
      const wColor = wWarned ? "var(--amber)" : "var(--green)";
      headHtml += `<div class="kv-item" style="margin-top:4px;color:${{wColor}};"><b>最差种子最小间距：</b>${{fmt2(wm.min_pair_dist)}} m ｜ <b>最差距目标：</b>${{fmt2(wm.min_target_dist)}} m ｜ <b>最差种子安全核验：</b>${{wWarned ? "存在告警" : "通过"}}</div>`;
    }} else {{
      headHtml += `<div class="kv-item" style="margin-top:4px;color:var(--muted);"><b>最差种子安全核验：</b>暂无多种子核验数据</div>`;
    }}
    if (wWarns.length) {{
      headHtml += `<div style="margin-top:4px;color:var(--amber);font-size:11px;line-height:1.5;background:rgba(251,191,36,0.10);border:1px solid rgba(251,191,36,0.45);border-radius:6px;padding:5px 8px;">⚠ 最差种子安全告警：<br>${{wWarns.map(w => "· " + w).join("<br>")}}</div>`;
    }}
    headEl.innerHTML = headHtml;
    const thrs = (g && g.thresholds) || (dn && dn.thresholds) || {{}};
    const order = ["capture_time", "min_pair_dist", "sector_gap", "path_length", "collision_steps"];
    let rowsHtml = order.map(k => {{
      const val = dn.metrics[k];
      if (val === undefined) return "";
      const thr = thrs[k];
      let req = "—", statusCell = `<span style="color:var(--muted);">观测</span>`;
      if (thr !== undefined) {{
        const sym = BETTER[k] === "min" ? "≤" : "≥";
        req = `${{sym}} ${{fmtNum(thr)}} ${{UNIT[k]}}`;
        const ok = BETTER[k] === "min" ? Number(val) <= Number(thr) + 1e-6 : Number(val) >= Number(thr) - 1e-6;
        statusCell = ok ? `<span style="color:var(--green);font-weight:700;">PASS</span>` : `<span style="color:var(--red);font-weight:700;">FAIL</span>`;
      }}
      return `<tr><td>${{CN_NAME[k]}}</td><td><b>${{fmtNum(val)}} ${{UNIT[k]}}</b></td><td>${{req}}</td><td>${{statusCell}}</td></tr>`;
    }}).join("");
    const tgVal = dn.metrics.min_target_dist;
    if (tgVal !== undefined && tgVal !== null) {{
      const tgOk = Number(tgVal) >= 2.0 - 1e-6;
      rowsHtml += `<tr><td>距目标最近</td><td><b>${{fmtNum(tgVal)}} m</b></td><td>≥ 2.0 m</td><td>${{tgOk ? '<span style="color:var(--green);font-weight:700;">PASS</span>' : '<span style="color:var(--red);font-weight:700;">FAIL</span>'}}</td></tr>`;
    }}
    tbody.innerHTML = rowsHtml;
    const att = dn.attribution;
    attrEl.textContent = att && typeof att === "object"
      ? `归因：根因=${{att.root_cause || "无"}} | 卡点=${{att.stuck_metric || "无"}} | 建议=${{att.recommended_action || "无"}}`
      : "";
  }} else {{
    headEl.innerHTML = "";
    tbody.innerHTML = `<tr><td colspan="4" style="color:var(--muted);">未进入下游闭环求解（${{btxt}}）</td></tr>`;
    attrEl.textContent = "";
  }}

  // Multi-turn refine panel visibility
  const rbox = document.getElementById("refineBox");
  if (SERVER_MODE && resp.spec_state) {{
    rbox.style.display = "block";
    document.getElementById("revBadge").textContent = "v" + (resp.spec_state.revision || 1);
    document.getElementById("undoBtn").disabled = !(resp.spec_state.history && resp.spec_state.history.length);
  }} else {{
    rbox.style.display = "none";
  }}
  updateCompareCard();

  // Panel 7: 中途动态重规划摘要
  const midSum = payload.mid_replan_summary || null;
  const midCard = document.getElementById("midSummaryCard");
  const midBox = document.getElementById("midSummaryBox");
  if (midSum) {{
    midCard.style.display = "block";
    const mr = midSum.replan_seg2_metrics || {{}};
    const mb = midSum.baseline_seg2_metrics || {{}};
    const gain = Number(mr.min_pair_dist || 0) - Number(mb.min_pair_dist || 0);
    const tgGain = Number(mr.min_target_dist || 0) - Number(mb.min_target_dist || 0);
    const gainColor = gain >= 0 ? "var(--green)" : "var(--red)";
    const thr = midSum.new_thresholds || {{}};
    const thrTxt = Object.keys(thr).length
      ? Object.keys(thr).map(k => `${{CN_NAME[k] || k}} ${{BETTER[k] === "min" ? "≤" : "≥"}} ${{fmtNum(thr[k])}} ${{UNIT[k] || ""}}`).join("；")
      : "-";
    midBox.innerHTML = `
      <div class="kv-item"><b>切换时刻：</b>${{fmt2(midSum.t_switch)}} s ｜ <b>场景：</b>${{midSum.scenario || "-"}} ｜ <b>保真度：</b>${{midSum.fidelity || "-"}}</div>
      <div class="kv-item"><b>前段策略 → 后段策略：</b><span style="color:var(--cyan);font-weight:700;">${{midSum.initial_strategy || "-"}}</span> → <span style="color:var(--green);font-weight:700;">${{midSum.replan_strategy || "-"}}</span></div>
      <div class="kv-item"><b>在线重规划耗时：</b><span style="color:var(--cyan);font-weight:700;">${{fmtMs(midSum.replan_ms)}}</span> ｜ <b>新规约判定：</b>${{midSum.replan_passed_new_spec ? "PASS" : "FAIL"}}</div>
      <div class="kv-item"><b>后半程 min_pair_dist 提升：</b>反事实基线 ${{fmt2(mb.min_pair_dist)}} m ｜ 在线重规划 ${{fmt2(mr.min_pair_dist)}} m ｜ <span style="color:${{gainColor}};font-weight:700;">${{gain >= 0 ? "+" : ""}}${{fmt2(gain)}} m</span></div>
      <div class="kv-item"><b>后半程距目标最近：</b>基线 ${{fmt2(mb.min_target_dist)}} m ｜ 重规划 ${{fmt2(mr.min_target_dist)}} m ｜ <span style="color:${{tgGain >= 0 ? "var(--green)" : "var(--red)"}};">${{tgGain >= 0 ? "+" : ""}}${{fmt2(tgGain)}} m</span>（安全线 ≥ 2.0 m）</div>
      <div class="kv-item"><b>新规约阈值：</b>${{thrTxt}}</div>
      ${{midSum.diff_summary ? `<div class="kv-item" style="color:var(--muted);"><b>规约差异：</b>${{midSum.diff_summary}}</div>` : ""}}
      <div class="kv-item" style="color:var(--muted);"><b>初始任务：</b>${{midSum.mission_initial || "-"}}<br><b>中途新指令：</b>${{midSum.mission_mid || "-"}}</div>
    `;
  }} else {{
    midCard.style.display = "none";
    midBox.innerHTML = "";
  }}

  // Replays
  const replays = payload.replays || [];
  const seedBar = document.getElementById("seedBar");
  seedBar.innerHTML = "";
  const overlay = document.getElementById("emptyOverlay");
  if (replays.length > 0 && replays[0].frames && replays[0].frames.length > 0) {{
    overlay.classList.add("hidden");
    replays.forEach((rp, idx) => {{
      const b = document.createElement("button");
      b.className = "btn-secondary" + (idx === 0 ? " active" : "");
      b.textContent = rp.label ? rp.label : `Seed ${{rp.seed}} (${{rp.captured ? rp.capture_time + "s" : "未捕获"}})`;
      b.onclick = () => selectSeed(idx);
      seedBar.appendChild(b);
    }});
    selectSeed(0);
  }} else {{
    playing = false;
    drawBlankGrid();
    overlay.classList.remove("hidden");
    document.getElementById("overlayTitle").textContent = btxt;
    document.getElementById("overlayDesc").textContent = resp.user_summary || "本次运行在进入闭环仿真前已安全终止。";
    document.getElementById("scrubber").max = 0;
    document.getElementById("scrubber").value = 0;
  }}
}}

function selectSeed(idx) {{
  currentSeedIdx = idx;
  frameIdx = 0;
  accMs = 0;
  playing = true;
  document.getElementById("playBtn").textContent = "暂停";
  const btns = document.querySelectorAll("#seedBar button");
  btns.forEach((b, i) => b.classList.toggle("active", i === idx));
  const rp = currentPayload.replays[idx];
  const sc = document.getElementById("scrubber");
  sc.max = Math.max(0, rp.frames.length - 1);
  sc.value = 0;
  drawCurrentFrame();
}}

function togglePlay() {{
  if (!currentPayload || !(currentPayload.replays || []).length) return;
  const rp = currentPayload.replays[currentSeedIdx];
  if (!playing && frameIdx >= rp.frames.length - 1) frameIdx = 0;
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "暂停" : "播放";
}}

function restartAnim() {{
  if (!currentPayload || !(currentPayload.replays || []).length) return;
  frameIdx = 0; accMs = 0; playing = true;
  document.getElementById("playBtn").textContent = "暂停";
  drawCurrentFrame();
}}

function scrubTo(val) {{
  if (!currentPayload || !(currentPayload.replays || []).length) return;
  frameIdx = Math.max(0, Math.min(parseInt(val, 10) || 0, currentPayload.replays[currentSeedIdx].frames.length - 1));
  drawCurrentFrame();
}}

function setSpeed(s) {{
  speedMult = s;
  document.querySelectorAll("#speedBtns button").forEach(b => b.classList.toggle("active", Number(b.dataset.spd) === s));
}}

function animLoop(ts) {{
  if (!lastTs) lastTs = ts;
  const dtMs = Math.min(100, ts - lastTs);
  lastTs = ts;
  if (playing && currentPayload && (currentPayload.replays || []).length) {{
    const rp = currentPayload.replays[currentSeedIdx];
    const stepMs = 200 / speedMult;  // 0.2s sim frame
    accMs += dtMs;
    while (accMs >= stepMs) {{
      accMs -= stepMs;
      if (frameIdx < rp.frames.length - 1) {{
        frameIdx++;
      }} else {{
        playing = false;
        document.getElementById("playBtn").textContent = "重播";
        break;
      }}
    }}
    document.getElementById("scrubber").value = frameIdx;
    drawCurrentFrame();
  }}
  requestAnimationFrame(animLoop);
}}

function drawBlankGrid() {{
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#06101b";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.12)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 150; i += 15) {{
    const p = (i / 150) * W;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(W, p); ctx.stroke();
  }}
}}

function toPx(x, y, world) {{
  const pad = 26;
  const W = canvas.width - 2 * pad;
  const H = canvas.height - 2 * pad;
  const [x0, x1, y0, y1] = world;
  const px = pad + ((x - x0) / (x1 - x0)) * W;
  const py = canvas.height - pad - ((y - y0) / (y1 - y0)) * H;
  return [px, py];
}}

function drawBoat(px, py, headingRad, color, label, isTarget=false) {{
  ctx.save();
  ctx.translate(px, py);
  // canvas Y points down so negate heading
  ctx.rotate(-headingRad);
  ctx.beginPath();
  if (isTarget) {{
    ctx.moveTo(11, 0); ctx.lineTo(-8, -7); ctx.lineTo(-5, 0); ctx.lineTo(-8, 7);
  }} else {{
    ctx.moveTo(10, 0); ctx.lineTo(-7, -6); ctx.lineTo(-4, 0); ctx.lineTo(-7, 6);
  }}
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = color;
  ctx.font = "bold 11px sans-serif";
  ctx.fillText(label, px + 10, py - 8);
}}

function drawCurrentFrame() {{
  const rp = currentPayload.replays[currentSeedIdx];
  const frames = rp.frames;
  const fr = frames[frameIdx];
  const world = rp.world || [0, 150, 0, 150];
  const scale = (canvas.width - 52) / (world[1] - world[0]);
  const multi = Array.isArray(fr.targets) && fr.targets.length > 0;

  // Background + grid
  ctx.fillStyle = "#06101b";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const [bx0, by1] = toPx(world[0], world[2], world);
  const [bx1, by0] = toPx(world[1], world[3], world);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.10)";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 150; g += 15) {{
    const [gx] = toPx(g, 0, world);
    const [, gy] = toPx(0, g, world);
    ctx.beginPath(); ctx.moveTo(gx, by0); ctx.lineTo(gx, by1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(bx0, gy); ctx.lineTo(bx1, gy); ctx.stroke();
  }}
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);

  // 圆形岛礁障碍物（自定义沙盘 replay）
  if (Array.isArray(rp.obstacles) && rp.obstacles.length) {{
    rp.obstacles.forEach((obs, oi) => {{
      const [ox, oy] = toPx(obs.x, obs.y, world);
      const rr = Math.max(2, Number(obs.r || 0) * scale);
      ctx.beginPath(); ctx.arc(ox, oy, rr, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(71, 85, 105, 0.82)";
      ctx.fill();
      ctx.strokeStyle = "#fb923c";
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(ox, oy, rr + 1.0 * scale, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(248, 113, 113, 0.80)";
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#fde68a";
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(obs.id || ("O" + (oi + 1)), ox, oy + 4);
      ctx.textAlign = "left";
    }});
  }}

  let tx = 0, ty = 0;
  if (!multi) {{
    // ==================== 旧版单目标逻辑（100% 保留） ====================
    const pxy = toPx(fr.tg.x, fr.tg.y, world);
    tx = pxy[0]; ty = pxy[1];
    const capR = (rp.capture_r || 15.0) * scale;
    const nSec = rp.capture_sectors || 4;
    const occSet = new Set(fr.occ || []);
    for (let s = 0; s < nSec; s++) {{
      // env.sectors(): idx = int((ang + pi)/(2*pi)*n) -> math angle from -pi + s*(2pi/n)
      const a0 = -Math.PI + (s * 2 * Math.PI) / nSec;
      const a1 = -Math.PI + ((s + 1) * 2 * Math.PI) / nSec;
      // canvas angles are negated and anticlockwise
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.arc(tx, ty, capR, -a0, -a1, true);
      ctx.closePath();
      ctx.fillStyle = occSet.has(s) ? "rgba(52, 211, 153, 0.22)" : "rgba(248, 113, 113, 0.05)";
      ctx.fill();
      ctx.strokeStyle = occSet.has(s) ? "rgba(52, 211, 153, 0.5)" : "rgba(248, 113, 113, 0.2)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }}
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc(tx, ty, capR, 0, Math.PI * 2);
    ctx.strokeStyle = fr.captured ? "#34d399" : "rgba(248, 113, 113, 0.7)";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();

    // 目标防撞警戒圈（与安全层 target_safe_dist 对齐）
    const safeR = (rp.target_safe_dist || 3.8) * scale;
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.arc(tx, ty, safeR, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(251, 146, 60, 0.70)";
    ctx.lineWidth = 1.3;
    ctx.stroke();
    ctx.restore();

    // Trails (Target + 3 USVs)
    ctx.beginPath();
    for (let i = 0; i <= frameIdx; i++) {{
      const [px, py] = toPx(frames[i].tg.x, frames[i].tg.y, world);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.strokeStyle = "rgba(248, 113, 113, 0.55)";
    ctx.lineWidth = 2;
    ctx.stroke();

    fr.usvs.forEach((u, ui) => {{
      ctx.beginPath();
      for (let i = 0; i <= frameIdx; i++) {{
        const fu = frames[i].usvs[ui];
        const [px, py] = toPx(fu.x, fu.y, world);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.strokeStyle = USV_COLORS[ui % USV_COLORS.length] + "88";
      ctx.lineWidth = 2;
      ctx.stroke();
    }});
  }} else {{
    // ==================== 多目标沙盘逻辑 ====================
    const capR = (rp.capture_r || 15.0) * scale;
    const safeR = (rp.target_safe_dist || 3.8) * scale;
    const nSec = rp.capture_sectors || 4;
    fr.targets.forEach((tg, ti) => {{
      const [ttx, tty] = toPx(tg.x, tg.y, world);
      const occRaw = tg.occ;
      const occSet = Array.isArray(occRaw) ? new Set(occRaw.map(Number)) : new Set();
      const occN = (typeof occRaw === "number") ? Math.max(0, Math.min(nSec, Math.round(occRaw))) : 0;
      for (let s = 0; s < nSec; s++) {{
        const a0 = -Math.PI + (s * 2 * Math.PI) / nSec;
        const a1 = -Math.PI + ((s + 1) * 2 * Math.PI) / nSec;
        ctx.beginPath();
        ctx.moveTo(ttx, tty);
        ctx.arc(ttx, tty, capR, -a0, -a1, true);
        ctx.closePath();
        const occupied = occSet.has(s) || s < occN;
        ctx.fillStyle = tg.captured ? "rgba(52, 211, 153, 0.24)" : (occupied ? "rgba(52, 211, 153, 0.20)" : "rgba(248, 113, 113, 0.05)");
        ctx.fill();
        ctx.strokeStyle = occupied ? "rgba(52, 211, 153, 0.5)" : "rgba(248, 113, 113, 0.2)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }}
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.arc(ttx, tty, capR, 0, Math.PI * 2);
      ctx.strokeStyle = tg.captured ? "#34d399" : "rgba(248, 113, 113, 0.7)";
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
      if (tg.captured) {{
        ctx.beginPath(); ctx.arc(ttx, tty, capR + 4, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.95)";
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }}
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.arc(ttx, tty, safeR, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(251, 146, 60, 0.70)";
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.restore();
      // 目标历史轨迹
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= frameIdx; i++) {{
        const fts = frames[i].targets;
        const ft = fts ? fts[ti] : null;
        if (!ft) continue;
        const [px, py] = toPx(ft.x, ft.y, world);
        if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
      }}
      if (started) {{
        ctx.strokeStyle = tg.captured ? "rgba(52, 211, 153, 0.55)" : "rgba(248, 113, 113, 0.55)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }}
    }});

    // USV 历史轨迹
    fr.usvs.forEach((u, ui) => {{
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= frameIdx; i++) {{
        const fu = frames[i].usvs[ui];
        if (!fu) continue;
        const [px, py] = toPx(fu.x, fu.y, world);
        if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
      }}
      if (started) {{
        ctx.strokeStyle = SB_COLORS[ui % SB_COLORS.length] + "88";
        ctx.lineWidth = 2;
        ctx.stroke();
      }}
    }});

    // 当前编组连线（fr.groups / fr.links）
    const linkList = [];
    if (Array.isArray(fr.links)) {{
      fr.links.forEach(x => {{
        if (Array.isArray(x)) linkList.push({{ uid: Number(x[0]), tid: String(x[1]), role: String(x[2] || "encircle") }});
      }});
    }} else if (fr.links && typeof fr.links === "object") {{
      Object.keys(fr.links).forEach(k => linkList.push({{ uid: Number(k), tid: String(fr.links[k]), role: "encircle" }}));
    }} else if (Array.isArray(fr.groups)) {{
      fr.groups.forEach(g => (g.usv_ids || []).forEach(uid => linkList.push({{ uid: Number(uid), tid: String(g.target_id || ""), role: String(g.role || "encircle") }})));
    }} else if (fr.groups && typeof fr.groups === "object") {{
      Object.keys(fr.groups).forEach(k => {{
        const g = fr.groups[k] || {{}};
        if (g.target_id) (g.usv_ids || [k]).forEach(uid => linkList.push({{ uid: Number(uid), tid: String(g.target_id), role: String(g.role || "encircle") }}));
        else linkList.push({{ uid: Number(k), tid: String(g), role: "encircle" }});
      }});
    }}
    const tMap = {{}};
    fr.targets.forEach(t => {{ tMap[String(t.id)] = t; }});
    const uMap = {{}};
    fr.usvs.forEach(u => {{ uMap[Number(u.id)] = u; }});
    linkList.forEach(l => {{
      const tg = tMap[l.tid];
      const u = uMap[l.uid];
      if (!tg || !u || tg.captured) return;
      const [ux, uy] = toPx(u.x, u.y, world);
      const [ttx, tty] = toPx(tg.x, tg.y, world);
      ctx.save();
      ctx.setLineDash(l.role === "shadow" ? [2, 4] : [4, 4]);
      ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(ttx, tty);
      ctx.strokeStyle = l.role === "shadow" ? "rgba(251, 191, 36, 0.38)" : "rgba(52, 211, 153, 0.32)";
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.restore();
    }});
  }}

  // Pairwise distance lines (warn if < 3.5m)
  for (let i = 0; i < fr.usvs.length; i++) {{
    for (let j = i + 1; j < fr.usvs.length; j++) {{
      const u1 = fr.usvs[i], u2 = fr.usvs[j];
      const d = Math.hypot(u1.x - u2.x, u1.y - u2.y);
      if (d < 18) {{
        const [x1, y1] = toPx(u1.x, u1.y, world);
        const [x2, y2] = toPx(u2.x, u2.y, world);
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
        ctx.strokeStyle = d < 3.0 ? "#f87171" : "rgba(255,255,255,0.22)";
        ctx.lineWidth = d < 3.0 ? 2 : 1;
        ctx.stroke();
        ctx.restore();
      }}
    }}
  }}

  // Draw vessels
  if (!multi) {{
    drawBoat(tx, ty, fr.tg.h, "#f87171", "Target", true);
  }} else {{
    fr.targets.forEach(tg => {{
      const [ttx, tty] = toPx(tg.x, tg.y, world);
      const color = tg.captured ? "#34d399" : "#f87171";
      const label = tg.captured ? (String(tg.id) + " ✓") : String(tg.id);
      drawBoat(ttx, tty, (Number(tg.h) || 0) * Math.PI / 180, color, label, true);
    }});
  }}
  fr.usvs.forEach((u, ui) => {{
    const [ux, uy] = toPx(u.x, u.y, world);
    const color = multi ? SB_COLORS[ui % SB_COLORS.length] : USV_COLORS[ui % USV_COLORS.length];
    const heading = multi ? ((Number(u.h) || 0) * Math.PI / 180) : u.h;
    drawBoat(ux, uy, heading, color, `U${{u.id}}`, false);
  }});

  // Capture banner on canvas
  if (!multi) {{
    if (fr.captured) {{
      ctx.fillStyle = "rgba(16, 185, 129, 0.90)";
      ctx.fillRect(canvas.width / 2 - 110, 34, 220, 30);
      ctx.fillStyle = "#042f2e";
      ctx.font = "bold 14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`围捕成功！耗时 ${{fr.t.toFixed(1)}} s`, canvas.width / 2, 54);
      ctx.textAlign = "left";
    }}
  }} else {{
    const capCount = fr.targets.filter(t => t && t.captured).length;
    if (capCount === fr.targets.length && fr.targets.length > 0) {{
      ctx.fillStyle = "rgba(16, 185, 129, 0.90)";
      ctx.fillRect(canvas.width / 2 - 130, 34, 260, 30);
      ctx.fillStyle = "#042f2e";
      ctx.font = "bold 14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`全部 ${{fr.targets.length}} 个目标围捕完成！耗时 ${{fr.t.toFixed(1)}} s`, canvas.width / 2, 54);
      ctx.textAlign = "left";
    }}
  }}

  // 中途在线切策略横幅 / 沙盘序贯转火横幅
  if (!multi) {{
    if (rp.t_switch !== undefined && rp.t_switch !== null && fr.t >= Number(rp.t_switch) && !fr.captured) {{
      const switchLabel = `t >= ${{Number(rp.t_switch).toFixed(1)}}s 已在线切换至新策略`;
      ctx.font = "bold 13px sans-serif";
      const switchW = Math.max(220, ctx.measureText(switchLabel).width + 36);
      ctx.fillStyle = "rgba(56, 189, 248, 0.92)";
      ctx.fillRect(canvas.width / 2 - switchW / 2, 8, switchW, 26);
      ctx.fillStyle = "#06263a";
      ctx.textAlign = "center";
      ctx.fillText(switchLabel, canvas.width / 2, 26);
      ctx.textAlign = "left";
    }}
  }} else if (Array.isArray(rp.switch_events) && rp.switch_events.length) {{
    const ev = rp.switch_events.find(e => fr.t >= Number(e.t) && fr.t <= Number(e.t) + 8.0);
    if (ev) {{
      const switchLabel = `t=${{Number(ev.t).toFixed(1)}}s 目标 ${{ev.captured_target || "T1"}} 已捕获 -> 自动序贯转火剩余目标`;
      ctx.font = "bold 13px sans-serif";
      const switchW = Math.max(280, ctx.measureText(switchLabel).width + 36);
      ctx.fillStyle = "rgba(56, 189, 248, 0.92)";
      ctx.fillRect(canvas.width / 2 - switchW / 2, 8, switchW, 26);
      ctx.fillStyle = "#06263a";
      ctx.textAlign = "center";
      ctx.fillText(switchLabel, canvas.width / 2, 26);
      ctx.textAlign = "left";
    }}
  }}

  // Update HUD
  if (!multi) {{
    document.getElementById("hudT").textContent = fr.t.toFixed(1) + " s";
    document.getElementById("hudSep").textContent = fr.min_sep.toFixed(2) + " m";
    document.getElementById("hudSep").style.color = fr.min_sep < 2.5 ? "var(--red)" : "var(--text)";
    document.getElementById("hudGap").textContent = fr.gap.toFixed(1) + "°";
    const holdMax = rp.capture_hold || 3.0;
    document.getElementById("hudHold").textContent = `${{Math.min(fr.hold, holdMax).toFixed(1)}} / ${{holdMax.toFixed(1)}} s`;
    document.getElementById("hudHold").style.color = fr.captured ? "var(--green)" : "var(--amber)";
    // 距目标船最近距离：优先用帧字段，缺省时即时计算
    const tgD = (typeof fr.min_tg === "number" && Number.isFinite(fr.min_tg))
      ? fr.min_tg
      : Math.min(...fr.usvs.map(u => Math.hypot(u.x - fr.tg.x, u.y - fr.tg.y)));
    const hudTg = document.getElementById("hudTg");
    hudTg.textContent = tgD.toFixed(2) + " m";
    hudTg.style.color = tgD < 2.5 ? "var(--red)" : (tgD < 4.0 ? "var(--amber)" : "var(--text)");
  }} else {{
    document.getElementById("hudT").textContent = fr.t.toFixed(1) + " s";
    const sepVal = (typeof fr.min_sep === "number") ? fr.min_sep : 0;
    document.getElementById("hudSep").textContent = sepVal.toFixed(2) + " m";
    document.getElementById("hudSep").style.color = sepVal < 2.5 ? "var(--red)" : "var(--text)";
    document.getElementById("hudGap").textContent = ((typeof fr.gap === "number" ? fr.gap : 0)).toFixed(1) + "°";
    document.getElementById("hudGap").style.color = "var(--text)";
    const capCount = fr.targets.filter(t => t && t.captured).length;
    const tot = fr.targets.length;
    const holdEl = document.getElementById("hudHold");
    holdEl.textContent = `已捕获 ${{capCount}} / ${{tot}}`;
    holdEl.style.color = (capCount === tot && tot > 0) ? "var(--green)" : "var(--amber)";
    let tgD = (typeof fr.min_tg === "number" && Number.isFinite(fr.min_tg)) ? fr.min_tg : null;
    if (tgD === null) {{
      let best = Infinity;
      fr.usvs.forEach(u => fr.targets.forEach(t => {{
        best = Math.min(best, Math.hypot(u.x - t.x, u.y - t.y));
      }}));
      tgD = Number.isFinite(best) ? best : 0;
    }}
    const hudTg = document.getElementById("hudTg");
    hudTg.textContent = tgD.toFixed(2) + " m";
    hudTg.style.color = tgD < 2.5 ? "var(--red)" : (tgD < 4.0 ? "var(--amber)" : "var(--text)");
    if (typeof fr.min_obs === "number" && fr.min_obs < 2.0) {{
      hudTg.style.color = "var(--red)";
      holdEl.style.color = "var(--red)";
      const warn = `⚠ 障碍净空 ${{fr.min_obs.toFixed(2)}} m < 2.0 m`;
      ctx.font = "bold 12px sans-serif";
      const warnW = Math.max(240, ctx.measureText(warn).width + 28);
      ctx.fillStyle = "rgba(248, 113, 113, 0.92)";
      ctx.fillRect(canvas.width / 2 - warnW / 2, 70, warnW, 24);
      ctx.fillStyle = "#450a0a";
      ctx.textAlign = "center";
      ctx.fillText(warn, canvas.width / 2, 87);
      ctx.textAlign = "left";
    }}
  }}
  drawTelemetryCharts(rp);
}}

initUI();
</script>
<script>
const SB_PRESETS = {sb_presets_json};
{sandbox_script}
</script>
</body>
</html>"""


def _find_free_port(preferred=8765):
    for port in (preferred, preferred + 1, preferred + 2, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 0


def _serve_interactive(port=8765, open_browser=True, initial_payload=None):
    state = {
        "last_payload": initial_payload,
        "last_mode": "standard",
        "last_sandbox_payload": None,
    }
    page_html = _html_template(initial_payload=initial_payload, interactive_server=True).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, content_type, data):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", page_html)
            elif self.path == "/api/sandbox/presets":
                payload = {"presets": {k: sb_map_spec.get_preset_map(k) for k in sb_map_spec.list_preset_maps()}}
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", data)
            else:
                self._send(404, "text/plain; charset=utf-8", b"Not Found")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/api/sandbox/alloc_preview":
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    mspec = sb_map_spec.normalize_map_spec(
                        req.get("map_spec") or sb_map_spec.get_preset_map("island_dual"))
                    method = str(req.get("alloc_method") or "milp")
                    if method not in ("milp", "hungarian", "greedy"):
                        method = "milp"
                    alloc = sb_allocator.allocate_tasks(mspec, method=method)
                    cmp_res = sb_allocator.compare_allocators(mspec)
                    payload = {
                        "map_spec": mspec,
                        "validation": sb_map_spec.validate_map_spec(mspec),
                        "allocation": alloc,
                        "comparison": cmp_res,
                    }
                    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/run":
                try:
                    req = json.loads(raw.decode("utf-8"))
                    mission = str(req.get("mission", "")).strip()
                    fidelity = str(req.get("fidelity", "B2"))
                    executor = str(req.get("executor", "ideal"))
                    scn = req.get("scenario")
                    if scn in (None, "", "auto"):
                        scn = None
                    budget = max(4, min(40, int(req.get("budget", 12))))
                    print(f"[VisualDemo] 运行任务 ({fidelity}/{executor}, budget={budget}): {mission}")
                    payload = run_with_replay(
                        mission, fidelity=fidelity, executor=executor,
                        scenario=scn, bo_budget=budget, eval_seeds=(0, 1, 2), solve=True,
                    )
                    _log_bo_debug(
                        "VisualDemo",
                        ((payload.get("response") or {}).get("downstream") or {}
                         ).get("bo_debug_summary"))
                    state["last_payload"] = payload
                    state["last_mode"] = "standard"
                    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/refine":
                if not state["last_payload"] or not (state["last_payload"].get("response") or {}).get("spec_state"):
                    self._send(400, "application/json; charset=utf-8", b'{"error":"no active spec_state"}')
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                    followup = str(req.get("followup", "")).strip()
                    cur_st = state["last_payload"]["response"]["spec_state"]
                    cfg = state["last_payload"].get("config") or {}
                    budget = max(4, min(40, int(req.get("budget", cfg.get("budget", 12)))))
                    seeds = tuple(cfg.get("seeds") or (0, 1, 2))
                    print(f"[VisualDemo] 增量修改 (v{cur_st.get('revision', 1)} -> +1): {followup}")
                    resp = refine_mission(
                        cur_st, followup, solve=True, bo_budget=budget, eval_seeds=seeds,
                    )
                    replays = _record_replays(resp, cur_st.get("fidelity", "B2"), cur_st.get("executor", "ideal"), seeds)
                    payload = {
                        "mission_text": (resp.get("spec_state") or cur_st).get("mission_text", ""),
                        "response": resp,
                        "replays": replays,
                        "config": dict(cfg, budget=budget),
                    }
                    state["last_payload"] = payload
                    state["last_mode"] = "standard"
                    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/rollback":
                if not state["last_payload"] or not (state["last_payload"].get("response") or {}).get("spec_state"):
                    self._send(400, "application/json; charset=utf-8", b'{"error":"no active spec_state"}')
                    return
                cur_st = state["last_payload"]["response"]["spec_state"]
                if not cur_st.get("history"):
                    self._send(400, "application/json; charset=utf-8", b'{"error":"already at v1"}')
                    return
                try:
                    prev = rollback_spec_state(cur_st)
                    cfg = state["last_payload"].get("config") or {}
                    payload = run_with_replay(
                        prev.get("mission_text", ""),
                        fidelity=prev.get("fidelity", "B2"),
                        executor=prev.get("executor", "ideal"),
                        scenario=prev.get("scenario"),
                        bo_budget=int(cfg.get("budget", 12)),
                        eval_seeds=tuple(cfg.get("seeds") or (0, 1, 2)),
                        solve=True,
                    )
                    payload["response"]["spec_state"] = prev
                    state["last_payload"] = payload
                    state["last_mode"] = "standard"
                    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/mid_replan":
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    scenario = str(req.get("scenario", "greedy") or "greedy")
                    if scenario not in config.SCENARIOS:
                        scenario = "greedy"
                    try:
                        t_switch = float(req.get("t_switch", 16.0))
                    except (TypeError, ValueError):
                        t_switch = 16.0
                    t_switch = max(4.0, min(float(config.T_SIM) - 5.0, t_switch))
                    try:
                        seed = int(req.get("seed", 0))
                    except (TypeError, ValueError):
                        seed = 0
                    fidelity = str(req.get("fidelity", "B2") or "B2")
                    if fidelity not in ("B2", "B3"):
                        fidelity = "B2"
                    mission_initial = str(req.get("mission_initial")
                                          or "目标主动躲避，70秒内尽快围住，安全第一")
                    mission_mid = str(req.get("mission_mid")
                                      or "现在要求更加稳妥，最小安全间距提高到5.5米，安全第一")
                    print(f"[VisualDemo] 中途重规划演练 ({scenario}/{fidelity}, "
                          f"t_switch={t_switch:.1f}s, seed={seed})")
                    res = run_mid_replan_case(
                        mission_initial, mission_mid, t_switch=t_switch,
                        scenario=scenario, seed=seed, fidelity=fidelity,
                        budget_init=10, n_replan_per_strat=12,
                    )
                    payload = _mid_replan_payload(res, fidelity=fidelity)
                    state["last_payload"] = payload
                    state["last_mode"] = "standard"
                    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/sandbox/allocate":
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    mspec = sb_map_spec.normalize_map_spec(req.get("map_spec") or sb_map_spec.get_preset_map("island_dual"))
                    method = str(req.get("method") or "milp")
                    mission = str(req.get("mission") or "")
                    td = sb_planner.extract_tactical_directives(mission, mspec) if mission else {}
                    alloc = sb_allocator.allocate_tasks(
                        mspec, method=method,
                        target_priority=td.get("target_priority") or None,
                        fixed_assignments=td.get("fixed_assignments") or None,
                        forbidden_assignments=td.get("forbidden_assignments") or None,
                    )
                    cmp_res = sb_allocator.compare_allocators(
                        mspec,
                        target_priority=td.get("target_priority") or None,
                        fixed_assignments=td.get("fixed_assignments") or None,
                        forbidden_assignments=td.get("forbidden_assignments") or None,
                    )
                    data = json.dumps(
                        {"allocation": alloc, "alloc_comparison": cmp_res, "tactical": td},
                        ensure_ascii=False, default=str,
                    ).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/sandbox/run":
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    mspec = sb_map_spec.normalize_map_spec(req.get("map_spec") or sb_map_spec.get_preset_map("island_dual"))
                    mission = str(req.get("mission") or "").strip()
                    alloc_method = str(req.get("alloc_method") or "milp")
                    fidelity = str(req.get("fidelity") or "B2")
                    executor = str(req.get("executor") or "ideal")
                    budget = max(4, min(25, int(req.get("budget", 8))))
                    print(f"[VisualSandbox] 自定义沙盘运行 ({mspec.get('name')}, {alloc_method}, {fidelity}/{executor}, budget={budget}): {mission}")
                    res = sb_planner.run_sandbox_mission(
                        mspec, mission,
                        alloc_method=alloc_method,
                        fidelity=fidelity,
                        executor=executor,
                        bo_budget=max(4, min(25, int(budget))),
                        micro_calib_per_strat=5 if executor == "ideal" else (2 if executor == "otter" else 3),
                        solve=True,
                    )
                    _log_bo_debug(
                        "VisualSandbox",
                        (res.get("downstream") or {}).get("bo_debug_summary"))
                    state["last_sandbox_payload"] = {
                        "mode": "sandbox",
                        "sandbox_result": res,
                        "mission_text": mission,
                    }
                    state["last_mode"] = "sandbox"
                    data = json.dumps(res, ensure_ascii=False, default=str).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, "application/json; charset=utf-8", err)
            elif self.path == "/api/export":
                export_payload = state["last_payload"]
                if state.get("last_mode") == "sandbox" and state.get("last_sandbox_payload"):
                    export_payload = state["last_sandbox_payload"]
                if not export_payload:
                    self._send(400, "application/json; charset=utf-8", b'{"error":"no payload"}')
                    return
                out_path = os.path.join(config.OUTPUTS_DIR, "visual_demo_export.html")
                html = _html_template(initial_payload=export_payload, interactive_server=False)
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(html)
                resp = json.dumps({"path": out_path}, ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", resp)
            else:
                self._send(404, "application/json; charset=utf-8", b'{"error":"not found"}')

    real_port = _find_free_port(port)
    server = ThreadingHTTPServer(("127.0.0.1", real_port), Handler)
    url = f"http://127.0.0.1:{real_port}/"
    print("=" * 72)
    print(f"  USV 可视化演示台已启动：{url}")
    print("  在浏览器中输入自由中文即可生成策略并实时播放 2D 围捕动画。")
    print("  按 Ctrl+C 停止服务。")
    print("=" * 72)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n演示服务已关闭。")
    finally:
        server.server_close()


def _build_parser():
    cli = argparse.ArgumentParser(
        description="多 USV 协同围捕可视化演示：生成策略并自动弹出浏览器 2D 雷达动画界面")
    cli.add_argument("mission", nargs="?", default=None,
                     help="可选：单次运行一句自由中文任务并直接生成离线可视化网页打开（省略则启动交互式 Web 演示台）")
    cli.add_argument("--fidelity", choices=("B2", "B3"), default="B2")
    cli.add_argument("--executor", choices=("ideal", "pid_aw_lpf", "otter"), default="ideal")
    cli.add_argument("--scenario", choices=config.SCENARIOS, default=None)
    cli.add_argument("--budget", type=int, default=12)
    cli.add_argument("--seeds", default="0,1,2")
    cli.add_argument("--port", type=int, default=8765, help="交互式 Web 演示台端口（默认 8765）")
    cli.add_argument("--out", default=None, help="单次模式输出 HTML 路径（默认 results/visual_demo.html）")
    cli.add_argument("--no-browser", action="store_true", help="生成/启动时不自动弹出浏览器")
    return cli


def main():
    args = _build_parser().parse_args()
    if args.mission:
        seeds = _parse_seeds(args.seeds)
        print(f"正在生成策略并录制 2D 闭环轨迹：{args.mission}")
        payload = run_with_replay(
            args.mission,
            fidelity=args.fidelity,
            executor=args.executor,
            scenario=args.scenario,
            bo_budget=args.budget,
            eval_seeds=seeds,
            solve=True,
        )
        out_path = args.out or os.path.join(config.OUTPUTS_DIR, "visual_demo.html")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        html = _html_template(initial_payload=payload, interactive_server=False)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(html)
        st = payload["response"].get("status")
        n_frames = len(payload["replays"][0]["frames"]) if payload["replays"] else 0
        print(f"完成！状态={st} | 已录制 {len(payload['replays'])} 个种子（Seed 0 共 {n_frames} 帧）")
        print(f"离线可视化演示页：{out_path}")
        if not args.no_browser:
            webbrowser.open("file:///" + os.path.abspath(out_path).replace("\\", "/"))
        return 0

    _serve_interactive(port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
