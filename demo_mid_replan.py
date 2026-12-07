# -*- coding: utf-8 -*-
"""P2.10 中途动态重规划 Case Study 一键演示脚本（生成双轨迹对比动画 HTML 并自动打开）。

运行：
    python demo_mid_replan.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser

import config
from upstream.mid_replan import run_mid_replan_case


def _build_html(data):
    payload_json = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>USV 任务中途动态重规划对比演示（t_switch = {data['t_switch']} s）</title>
<style>
  body {{ font-family: "Microsoft YaHei", sans-serif; background: #08121e; color: #e6f0fa; margin: 0; padding: 18px; }}
  h1 {{ font-size: 19px; margin: 0 0 8px; }}
  h1 span {{ color: #38bdf8; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 14px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; max-width: 1280px; margin: 0 auto; }}
  .card {{ background: #0e1d2f; border: 1px solid #1f3b5c; border-radius: 12px; padding: 14px; }}
  .card h2 {{ font-size: 15px; margin: 0 0 8px; color: #38bdf8; }}
  canvas {{ width: 100%; aspect-ratio: 1/1; background: #06101b; border-radius: 8px; border: 1px solid #1f3b5c; display: block; }}
  .bar {{ display: flex; gap: 10px; align-items: center; max-width: 1280px; margin: 14px auto; background: #0e1d2f; border: 1px solid #1f3b5c; border-radius: 10px; padding: 10px 14px; }}
  button {{ background: #164e63; color: #e0f2fe; border: 1px solid #38bdf8; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-weight: 600; }}
  input[type="range"] {{ flex: 1; accent-color: #38bdf8; }}
  .kpi {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; font-size: 12px; }}
  .kpi div {{ background: #091524; border: 1px solid #1f3b5c; border-radius: 6px; padding: 6px 8px; text-align: center; }}
  .kpi b {{ display: block; font-size: 15px; margin-top: 2px; color: #34d399; }}
</style>
</head>
<body>
<div style="max-width:1280px;margin:0 auto;">
  <h1>多 USV 围捕 · <span>中途动态重规划（t = {data['t_switch']} s 事件触发热切换）</span></h1>
  <div class="meta">
    初始指令：「{data['mission_initial']}」 → <b>t = {data['t_switch']} s 中途变卦</b>：「{data['mission_mid']}」<br/>
    增量变更：{data['diff_summary']} ｜ 策略热切换：<code>{data['initial_strategy']}</code> → <code>{data['replan_strategy']}</code>（在线重规划耗时 <b>{data['replan_ms']} ms</b>）
  </div>
</div>

<div class="bar">
  <button id="playBtn" onclick="togglePlay()">暂停</button>
  <button onclick="restart()">重播</button>
  <input id="scrub" type="range" min="0" max="0" value="0" oninput="scrubTo(this.value)" />
  <span id="timeLbl" style="min-width:110px;text-align:right;font-weight:700;">t = 0.0 s</span>
</div>

<div class="grid">
  <div class="card">
    <h2>右臂对比：不重规划基线（全程保持 {data['initial_strategy']}）</h2>
    <canvas id="cBase" width="540" height="540"></canvas>
    <div class="kpi">
      <div>第二段最小间距<b>{data['baseline_seg2_metrics']['min_pair_dist']:.2f} m</b></div>
      <div>第二段角间隙<b>{data['baseline_seg2_metrics']['sector_gap']:.1f}°</b></div>
      <div>捕获时间<b>{data['baseline_seg2_metrics']['capture_time']:.1f} s</b></div>
    </div>
  </div>
  <div class="card">
    <h2>本文方案：t={data['t_switch']}s 快照在线重规划（切至 {data['replan_strategy']}）</h2>
    <canvas id="cRep" width="540" height="540"></canvas>
    <div class="kpi">
      <div>第二段最小间距<b style="color:#38bdf8;">{data['replan_seg2_metrics']['min_pair_dist']:.2f} m</b></div>
      <div>第二段角间隙<b style="color:#38bdf8;">{data['replan_seg2_metrics']['sector_gap']:.1f}°</b></div>
      <div>捕获时间<b style="color:#38bdf8;">{data['replan_seg2_metrics']['capture_time']:.1f} s</b></div>
    </div>
  </div>
</div>

<script>
const D = {payload_json};
const COLORS = ["#38bdf8", "#34d399", "#a78bfa"];
const maxLen = Math.max(D.frames_replan.length, D.frames_baseline.length);
const scrub = document.getElementById("scrub");
scrub.max = Math.max(0, maxLen - 1);
let idx = 0, playing = true, lastTs = 0, acc = 0;

function toPx(x, y, W) {{
  const pad = 22, s = W - 2 * pad;
  return [pad + (x / 150) * s, W - pad - (y / 150) * s];
}}

function drawScene(canvasId, frames, isReplan) {{
  const c = document.getElementById(canvasId), ctx = c.getContext("2d"), W = c.width;
  const fi = Math.min(idx, frames.length - 1);
  const fr = frames[fi];
  ctx.fillStyle = "#06101b"; ctx.fillRect(0, 0, W, W);
  ctx.strokeStyle = "rgba(56,189,248,0.12)";
  for (let g = 0; g <= 150; g += 15) {{
    const [gx] = toPx(g, 0, W), [, gy] = toPx(0, g, W);
    ctx.beginPath(); ctx.moveTo(gx, 22); ctx.lineTo(gx, W-22); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(22, gy); ctx.lineTo(W-22, gy); ctx.stroke();
  }}
  // Capture circle
  const [tx, ty] = toPx(fr.tg.x, fr.tg.y, W);
  const rPx = (15 / 150) * (W - 44);
  ctx.save(); ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.arc(tx, ty, rPx, 0, Math.PI*2);
  ctx.strokeStyle = fr.captured ? "#34d399" : "rgba(248,113,113,0.65)"; ctx.stroke(); ctx.restore();
  // Target trail
  ctx.beginPath();
  for (let i = 0; i <= fi; i++) {{
    const [px, py] = toPx(frames[i].tg.x, frames[i].tg.y, W);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.strokeStyle = "rgba(248,113,113,0.6)"; ctx.lineWidth = 2; ctx.stroke();
  // USV trails + switch marker
  fr.usvs.forEach((u, ui) => {{
    ctx.beginPath();
    for (let i = 0; i <= fi; i++) {{
      const fu = frames[i].usvs[ui];
      const [px, py] = toPx(fu.x, fu.y, W);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.strokeStyle = COLORS[ui] + "99"; ctx.lineWidth = 2; ctx.stroke();
    // Mark t_switch position
    const sw = frames.find(f => f.t >= D.t_switch);
    if (sw && fr.t >= D.t_switch) {{
      const [sx, sy] = toPx(sw.usvs[ui].x, sw.usvs[ui].y, W);
      ctx.beginPath(); ctx.arc(sx, sy, 4, 0, Math.PI*2);
      ctx.fillStyle = "#fbbf24"; ctx.fill();
    }}
    const [ux, uy] = toPx(u.x, u.y, W);
    ctx.beginPath(); ctx.arc(ux, uy, 6, 0, Math.PI*2); ctx.fillStyle = COLORS[ui]; ctx.fill();
  }});
  ctx.beginPath(); ctx.arc(tx, ty, 7, 0, Math.PI*2); ctx.fillStyle = "#f87171"; ctx.fill();
  if (isReplan && fr.t >= D.t_switch && fr.t <= D.t_switch + 6.0) {{
    ctx.fillStyle = "rgba(251,191,36,0.92)"; ctx.fillRect(W/2-120, 28, 240, 26);
    ctx.fillStyle = "#1e293b"; ctx.font = "bold 13px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("已于 t=" + D.t_switch + "s 切换新规约与策略！", W/2, 46); ctx.textAlign = "left";
  }}
}}

function render() {{
  drawScene("cBase", D.frames_baseline, false);
  drawScene("cRep", D.frames_replan, true);
  const f = D.frames_replan[Math.min(idx, D.frames_replan.length - 1)];
  document.getElementById("timeLbl").textContent = "t = " + f.t.toFixed(1) + " s";
  scrub.value = idx;
}}
function togglePlay() {{ playing = !playing; document.getElementById("playBtn").textContent = playing ? "暂停" : "播放"; }}
function restart() {{ idx = 0; playing = true; document.getElementById("playBtn").textContent = "暂停"; render(); }}
function scrubTo(v) {{ idx = parseInt(v, 10) || 0; render(); }}
function loop(ts) {{
  if (!lastTs) lastTs = ts;
  acc += Math.min(100, ts - lastTs); lastTs = ts;
  if (playing) {{
    while (acc >= 60) {{ acc -= 60; if (idx < maxLen - 1) idx++; else {{ playing = false; break; }} }}
    render();
  }}
  requestAnimationFrame(loop);
}}
render(); requestAnimationFrame(loop);
</script>
</body>
</html>"""


def main():
    cli = argparse.ArgumentParser(description="USV 中途动态重规划对比演示（P2.10 Case Study）")
    cli.add_argument("--init", default="目标会主动贪心躲避，尽快抓住就行，先不管队形。")
    cli.add_argument("--mid", default="太挤了，立刻把安全间距拉大到5.5米以上、队形铺开，时间可以放宽到90秒。")
    cli.add_argument("--t-switch", type=float, default=16.0)
    cli.add_argument("--scenario", default="greedy", choices=config.SCENARIOS)
    cli.add_argument("--fidelity", default="B2", choices=("B2", "B3"))
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--no-browser", action="store_true")
    args = cli.parse_args()

    print(f"[Mid-Replan] 初始任务：{args.init}")
    print(f"[Mid-Replan] t={args.t_switch}s 中途变卦：{args.mid}")
    data = run_mid_replan_case(
        args.init, args.mid, t_switch=args.t_switch,
        scenario=args.scenario, seed=args.seed, fidelity=args.fidelity,
    )
    out_path = os.path.join(config.OUTPUTS_DIR, "mid_replan_demo.html")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(_build_html(data))
    print(f"策略切换：{data['initial_strategy']} -> {data['replan_strategy']}（在线重规划 {data['replan_ms']} ms）")
    print(f"不重规划基线第二段：sep={data['baseline_seg2_metrics']['min_pair_dist']:.2f}m, "
          f"gap={data['baseline_seg2_metrics']['sector_gap']:.1f}°, t={data['baseline_seg2_metrics']['capture_time']:.1f}s")
    print(f"重规划方案第二段  ：sep={data['replan_seg2_metrics']['min_pair_dist']:.2f}m, "
          f"gap={data['replan_seg2_metrics']['sector_gap']:.1f}°, t={data['replan_seg2_metrics']['capture_time']:.1f}s")
    print(f"对比演示页已生成 -> {out_path}")
    if not args.no_browser:
        webbrowser.open("file:///" + os.path.abspath(out_path).replace("\\", "/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
