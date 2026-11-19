#!/usr/bin/env python3
"""Render an agent trajectory JSON as an HTML page organized by API call.

Every request the agent sent to the model (action requests and compaction
requests) becomes one card: the exact `messages` on the left, the model's
response on the right. Messages in an action request are marked as new or
carried over from the previous request, so the effect of each compaction is
visible at a glance.

Usage:
    python scripts/render_trajectory.py artifacts/<instance>-trajectory.json
    python scripts/render_trajectory.py traj.json -o out.html --threshold 6000

Only the standard library is used, and the page is a single self-contained file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

TOOL_MARKUP = ("DSML", "<tool_call", "invoke name=", "function_calls>")


def message_key(message: dict[str, Any]) -> str:
    raw = json.dumps(message, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def first_choice(response: dict[str, Any] | None) -> dict[str, Any]:
    choices = (response or {}).get("choices") or [{}]
    return choices[0] or {}


def action_flags(response: dict[str, Any] | None) -> list[str]:
    if not response:
        return ["未记录响应"]
    choice = first_choice(response)
    message = choice.get("message") or {}
    content = message.get("content") or ""
    flags = []
    if not message.get("tool_calls"):
        flags.append("无工具调用")
    if any(marker in content for marker in TOOL_MARKUP):
        flags.append("content 含工具调用标记")
    if choice.get("finish_reason") not in ("stop", "tool_calls"):
        flags.append(f"finish_reason={choice.get('finish_reason')}")
    return flags


def compaction_flags(response: dict[str, Any] | None) -> list[str]:
    choice = first_choice(response)
    content = (choice.get("message") or {}).get("content") or ""
    flags = []
    if choice.get("finish_reason") != "stop":
        flags.append(f"finish_reason={choice.get('finish_reason')}")
    if not content.strip():
        flags.append("摘要为空")
    if any(marker in content for marker in TOOL_MARKUP):
        flags.append("摘要含工具调用标记")
    return flags


def build_payload(trajectory: dict[str, Any], source: str, threshold: int | None) -> dict[str, Any]:
    pool: dict[str, dict[str, Any]] = {}

    def intern(message: dict[str, Any]) -> str:
        key = message_key(message)
        pool.setdefault(key, message)
        return key

    prompts = trajectory.get("prompts") or []
    responses = trajectory.get("responses") or []
    compactions = trajectory.get("compactions") or []

    # Tool results are not part of any response; they reach the model as the
    # next request's input. Index them so each tool call can show its result.
    tool_results: dict[str, str] = {}

    def scan(messages: list[dict[str, Any]] | None) -> None:
        for message in messages or []:
            call_id = message.get("tool_call_id")
            if message.get("role") == "tool" and call_id:
                tool_results.setdefault(call_id, intern(message))

    for prompt in prompts:
        scan(prompt)
    for event in compactions:
        scan(event.get("active_prompt_before"))

    by_step: dict[Any, list[dict[str, Any]]] = {}
    for event in compactions:
        by_step.setdefault(event.get("step"), []).append(event)

    calls: list[dict[str, Any]] = []

    def add_compaction(event: dict[str, Any]) -> None:
        response = event.get("compaction_response") or event.get("response") or {}
        calls.append(
            {
                "kind": "compaction",
                "step": event.get("step"),
                "prompt": event.get("compaction_prompt") or event.get("prompt") or [],
                "response": response,
                "est_before": event.get("estimated_tokens_before"),
                "est_after": event.get("estimated_tokens_after"),
                "flags": compaction_flags(response),
            }
        )

    previous_ids: list[str] | None = None
    for index, prompt in enumerate(prompts):
        # A compaction recorded at step N runs right before action request N+1.
        for event in by_step.pop(index, []):
            add_compaction(event)
        ids = [intern(message) for message in prompt]
        if previous_ids is None:
            status = ["new"] * len(ids)
            removed = 0
        else:
            previous = set(previous_ids)
            current = set(ids)
            status = ["carried" if key in previous else "new" for key in ids]
            removed = sum(1 for key in previous_ids if key not in current)
        response = responses[index] if index < len(responses) else None
        calls.append(
            {
                "kind": "action",
                "step": index + 1,
                "prompt": ids,
                "status": status,
                "removed": removed,
                "response": response,
                "flags": action_flags(response),
            }
        )
        previous_ids = ids
    for step in sorted(by_step, key=lambda s: (s is None, s if s is not None else 0)):
        for event in by_step[step]:
            add_compaction(event)

    model = next(
        (r.get("model") for r in responses if isinstance(r, dict) and r.get("model")),
        None,
    )
    return {
        "meta": {"source": source, "model": model, "threshold": threshold},
        "pool": pool,
        "tool_results": tool_results,
        "calls": calls,
    }


def render(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return HTML_TEMPLATE.replace("__DATA__", data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trajectory", type=Path, help="trajectory JSON written by the agent")
    parser.add_argument("-o", "--output", type=Path, help="output HTML path")
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="compaction threshold to draw on the token chart (optional)",
    )
    args = parser.parse_args()

    trajectory = json.loads(args.trajectory.read_text(encoding="utf-8"))
    output = args.output or args.trajectory.with_name(args.trajectory.stem + "-api.html")
    payload = build_payload(trajectory, args.trajectory.name, args.threshold)
    output.write_text(render(payload), encoding="utf-8")
    calls = payload["calls"]
    actions = sum(1 for c in calls if c["kind"] == "action")
    print(f"wrote {output} ({actions} action requests, {len(calls) - actions} compactions)")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>API 调用记录</title>
<style>
:root{
  --bg:#f5f7fa;--card:#fff;--ink:#1f2a3a;--muted:#7b8798;--line:#e3e8ef;--soft:#f0f3f7;
  --blue:#2f6bd8;--blue-bg:#eaf1fd;--green:#23855f;--green-bg:#e6f4ee;--amber:#b7791f;--amber-bg:#fdf3e1;
  --red:#c2413b;--red-bg:#fdecea;--violet:#7048c8;--violet-bg:#f1ecfc;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html{scroll-padding-top:16px}
body{margin:0;background:var(--bg);color:var(--ink);font:13.5px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB",sans-serif}
button{font:inherit}
.top{background:var(--card);border-bottom:1px solid var(--line);padding:18px 24px 14px}
.top h1{margin:0;font-size:19px;font-weight:650}
.top .src{color:var(--muted);font-size:12px;margin-top:2px}
.stats{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.stat{background:var(--soft);border-radius:8px;padding:6px 11px;min-width:96px}
.stat b{display:block;font-size:16px;font-weight:650}
.stat span{font-size:11px;color:var(--muted)}
.chart-wrap{margin-top:14px}
.chart-legend{display:flex;gap:14px;font-size:11px;color:var(--muted);margin-bottom:4px;align-items:center}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.chart{position:relative;display:flex;align-items:flex-end;gap:2px;height:96px;padding-top:4px;border-bottom:1px solid var(--line)}
.bar{flex:1 1 0;min-width:3px;border-radius:2px 2px 0 0;cursor:pointer;opacity:.85;position:relative}
.bar:hover{opacity:1;outline:2px solid #0002}
.bar.k-action{background:var(--blue)}
.bar.k-compaction{background:var(--amber)}
.bar.flag::after{content:"";position:absolute;left:50%;top:-7px;width:5px;height:5px;margin-left:-2.5px;border-radius:50%;background:var(--red)}
.thr{position:absolute;left:0;right:0;border-top:1px dashed var(--red);pointer-events:none}
.thr span{position:absolute;right:0;top:-15px;font-size:10px;color:var(--red);background:#fff9;padding:0 3px}
.layout{display:grid;grid-template-columns:250px minmax(0,1fr);gap:18px;padding:16px 24px 80px;max-width:1880px;margin:auto}
nav{position:sticky;top:12px;align-self:start;max-height:calc(100vh - 24px);display:flex;flex-direction:column;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.tools{padding:10px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:8px}
.tools input{width:100%;padding:6px 9px;border:1px solid var(--line);border-radius:6px;font-size:12.5px;outline:none}
.tools input:focus{border-color:var(--blue)}
.filters{display:flex;gap:4px;flex-wrap:wrap}
.filters button{border:1px solid var(--line);background:#fff;border-radius:5px;padding:2px 8px;font-size:11.5px;cursor:pointer;color:#4a5668}
.filters button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.hint{font-size:10.5px;color:var(--muted)}
.nav-list{overflow:auto;padding:4px 0}
.nav-i{display:grid;grid-template-columns:30px 1fr auto;gap:0 6px;padding:5px 10px;text-decoration:none;color:inherit;border-left:3px solid transparent;font-size:12px}
.nav-i:hover{background:var(--soft)}
.nav-i.cur{background:var(--blue-bg);border-left-color:var(--blue)}
.nav-i.k-compaction{background:var(--amber-bg)}
.nav-i.k-compaction.cur{border-left-color:var(--amber)}
.nav-i .n{color:var(--muted);font-family:var(--mono);font-size:11px}
.nav-i .tk{font-family:var(--mono);font-size:11px;color:var(--muted)}
.nav-i .sub{grid-column:2/4;color:var(--muted);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.nav-i .fl{color:var(--red)}
.hidden{display:none!important}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;margin-bottom:18px;overflow:hidden}
.card.k-compaction{border-color:#ecd3a4}
.card-head{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:10px 14px;border-bottom:1px solid var(--line);background:#fbfcfd}
.card.k-compaction .card-head{background:var(--amber-bg)}
.card-head .no{font-family:var(--mono);color:var(--muted);font-size:12px}
.card-head h2{margin:0;font-size:14px;font-weight:650}
.kind{font-size:11px;font-weight:600;padding:1px 8px;border-radius:10px}
.kind.k-action{background:var(--blue-bg);color:var(--blue)}
.kind.k-compaction{background:#f7e2bb;color:#8a5a12}
.grow{flex:1}
.chip{font-size:11px;font-family:var(--mono);background:var(--soft);color:#4a5668;padding:1px 7px;border-radius:4px;white-space:nowrap}
.chip.warn{background:var(--red-bg);color:var(--red);font-family:inherit;font-weight:600}
.cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
.panel{min-width:0;padding:12px 14px}
.panel.out{border-left:1px solid var(--line);background:#fbfefc}
.p-head{display:flex;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap}
.p-head h3{margin:0;font-size:12.5px;font-weight:650;letter-spacing:.02em}
.p-head h3 .dir{display:inline-block;width:18px;height:18px;line-height:18px;text-align:center;border-radius:4px;font-size:11px;margin-right:6px}
.in .dir{background:var(--blue-bg);color:var(--blue)}
.out .dir{background:var(--green-bg);color:var(--green)}
.p-head .meta{color:var(--muted);font-size:11.5px}
.tabs{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden;margin-left:auto}
.tabs button{border:0;background:#fff;padding:2px 9px;font-size:11.5px;cursor:pointer;color:#5a6678}
.tabs button.on{background:var(--ink);color:#fff}
.copy{border:1px solid var(--line);background:#fff;border-radius:6px;padding:2px 8px;font-size:11.5px;cursor:pointer;color:#5a6678}
.diff{font-size:11.5px;color:var(--muted);margin:-2px 0 8px}
.diff b{font-weight:600}
.diff .g{color:var(--green)}.diff .r{color:var(--red)}
details.msg{border:1px solid var(--line);border-radius:7px;margin-bottom:5px;background:#fff}
details.msg.s-carried{background:#fafbfc}
details.msg.s-carried>summary{opacity:.72}
details.msg.s-new{border-left:3px solid var(--green)}
details.msg>summary{display:flex;align-items:center;gap:6px;padding:5px 9px;cursor:pointer;list-style:none;min-width:0}
details.msg>summary::-webkit-details-marker{display:none}
details.msg>summary::before{content:"▸";color:var(--muted);font-size:10px;width:8px}
details.msg[open]>summary::before{content:"▾"}
.role{font-family:var(--mono);font-size:11px;font-weight:600;padding:0 6px;border-radius:4px;flex:none}
.r-system .role{background:#eceff3;color:#55606f}
.r-user .role{background:var(--violet-bg);color:var(--violet)}
.r-assistant .role{background:var(--blue-bg);color:var(--blue)}
.r-tool .role{background:var(--green-bg);color:var(--green)}
.b{font-size:10.5px;padding:0 5px;border-radius:3px;flex:none;font-weight:600}
.b-new{background:var(--green-bg);color:var(--green)}
.b-old{background:#eceff3;color:#7b8798;font-weight:500}
.b-warn{background:var(--amber-bg);color:var(--amber)}
.b-err{background:var(--red-bg);color:var(--red)}
.pv{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#4a5668;font-size:12px}
.sz{flex:none;font-family:var(--mono);font-size:10.5px;color:var(--muted)}
.mb{padding:2px 10px 10px}
.mb:empty{display:none}
.lbl{font-size:10.5px;color:var(--muted);margin:9px 0 3px;font-family:var(--mono)}
.lbl:first-child{margin-top:4px}
.blk{position:relative}
pre{margin:0;font:12px/1.62 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;background:var(--soft);border:1px solid #e7ebf1;border-radius:6px;padding:8px 10px;tab-size:4}
pre.cmd{background:#1f2a3d;color:#e4ecf8;border-color:#1f2a3d}
pre.reason{background:#fbfaf6;color:#6b6450;border-color:#eee8d8}
pre.wm{font-family:inherit;font-size:13px;line-height:1.7;background:#fff;border-color:#cfe5d9}
pre.raw{max-height:640px;overflow:auto;font-size:11.5px}
.blk.clamp pre{max-height:300px;overflow:hidden;-webkit-mask-image:linear-gradient(#000 80%,transparent)}
.more{margin-top:3px;border:0;background:none;color:var(--blue);font-size:11.5px;cursor:pointer;padding:0}
.call{border:1px solid #d9e4f6;border-radius:7px;padding:7px 9px;margin:5px 0;background:#fff}
.call-head{display:flex;gap:8px;align-items:center;margin-bottom:3px}
.fn{font-family:var(--mono);font-size:12px;font-weight:650;color:var(--blue);background:var(--blue-bg);padding:0 6px;border-radius:4px}
.cid{font-family:var(--mono);font-size:10.5px;color:var(--muted);overflow-wrap:anywhere}
.kv .k{display:block;font-family:var(--mono);font-size:10.5px;color:var(--muted);margin:4px 0 2px}
.warn-text{color:var(--red);font-size:11.5px}
.muted{color:var(--muted);font-size:12px}
.mono{font-family:var(--mono)}.small{font-size:11px}
.sec{border:1px solid var(--line);border-radius:7px;margin-bottom:6px;background:#fff}
.sec>summary{padding:5px 9px;cursor:pointer;font-size:12px;display:flex;gap:8px;align-items:center}
.sec>summary .tag{font-family:var(--mono);font-size:11px;font-weight:600;color:#8a5a12;background:#f7e2bb;padding:0 6px;border-radius:4px}
.sec>.sb{padding:2px 9px 9px}
.box{border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin-top:10px;background:#fff}
.box h4{margin:0 0 4px;font-size:12px;font-weight:650}
.box .note{font-size:11px;color:var(--muted);margin-bottom:6px}
.res{margin-top:6px}
.res-head{display:flex;gap:6px;align-items:center;font-size:11.5px;margin-bottom:3px}
.effect{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px;font-size:12px}
.effect .big{font-family:var(--mono);font-size:15px;font-weight:650}
.effect .arrow{color:var(--muted)}
.kbd{font-family:var(--mono);font-size:10px;border:1px solid var(--line);border-radius:3px;padding:0 4px;background:#fff}
@media(max-width:1100px){.cols{grid-template-columns:1fr}.panel.out{border-left:0;border-top:1px solid var(--line)}}
@media(max-width:820px){.layout{grid-template-columns:1fr;padding:12px}nav{position:static;max-height:300px}}
</style>
</head>
<body>
<header class="top">
  <h1>API 调用记录</h1>
  <div class="src" id="src"></div>
  <div class="stats" id="stats"></div>
  <div class="chart-wrap">
    <div class="chart-legend">
      <span><i class="sw" style="background:var(--blue)"></i>动作请求 prompt_tokens</span>
      <span><i class="sw" style="background:var(--amber)"></i>压缩请求 prompt_tokens</span>
      <span><i class="sw" style="background:var(--red);border-radius:50%"></i>有异常标记</span>
      <span id="thr-legend"></span>
      <span style="margin-left:auto">点击柱子跳转</span>
    </div>
    <div class="chart" id="chart"></div>
  </div>
</header>
<div class="layout">
  <nav>
    <div class="tools">
      <input id="q" type="search" placeholder="搜索输入/输出内容…">
      <div class="filters" id="filters">
        <button data-f="all" class="on">全部</button>
        <button data-f="action">动作</button>
        <button data-f="compaction">压缩</button>
        <button data-f="flag">异常</button>
      </div>
      <div class="hint"><span id="count"></span> · <span class="kbd">j</span>/<span class="kbd">k</span> 上下切换</div>
    </div>
    <div class="nav-list" id="nav"></div>
  </nav>
  <main id="main"></main>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const POOL = D.pool, CALLS = D.calls;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => (n == null || Number.isNaN(Number(n))) ? '—' : Number(n).toLocaleString('en-US');
const asStr = x => x == null ? '' : typeof x === 'string' ? x : JSON.stringify(x, null, 2);
const approxTok = obj => Math.ceil(JSON.stringify(obj).length / 4);
const oneLine = s => asStr(s).replace(/\s+/g, ' ').trim().slice(0, 160);
const tagOf = (s, name) => { const m = String(s).match(new RegExp('<' + name + '>([\\s\\S]*?)</' + name + '>')); return m ? m[1] : null; };

/* ---------- registries for lazy rendering ---------- */
const MSGS = [];      // message objects rendered on demand
const RAWS = [];      // raw JSON payloads for the raw tab / copy
const reg = (arr, v) => (arr.push(v), arr.length - 1);

function block(text, cls = '') {
  const t = asStr(text);
  const long = t.length > 1800 && cls !== 'raw';
  return `<div class="blk${long ? ' clamp' : ''}"><pre class="${cls}">${esc(t)}</pre>${long ? `<button class="more" type="button">展开全部（${fmt(t.length)} 字符）↓</button>` : ''}</div>`;
}

function parseArgs(call) {
  try { const a = JSON.parse(call.function?.arguments); return (a && typeof a === 'object' && !Array.isArray(a)) ? a : null; }
  catch { return null; }
}

function toolCall(call) {
  const f = call.function || {};
  const a = parseArgs(call);
  let body;
  if (a) {
    body = Object.entries(a).map(([k, v]) => `<div class="kv"><span class="k">${esc(k)}</span>${block(v, k === 'command' ? 'cmd' : '')}</div>`).join('') || '<div class="muted">{}</div>';
  } else {
    body = '<div class="warn-text">arguments 不是合法 JSON，原样展示：</div>' + block(f.arguments);
  }
  return `<div class="call"><div class="call-head"><span class="fn">${esc(f.name || '?')}</span><span class="cid">${esc(call.id || '')}</span></div>${body}</div>`;
}

function toolInfo(content) {
  const s = asStr(content);
  const out = tagOf(s, 'output'), stdout = tagOf(s, 'stdout'), code = tagOf(s, 'returncode'), exc = tagOf(s, 'exception_info');
  return {
    code: code == null ? null : code.trim(),
    exc: exc && exc.trim(),
    dup: out != null && stdout != null && out.trim() !== '' && out.trim() === stdout.trim(),
  };
}

function msgBody(m) {
  const { role, content, tool_calls, tool_call_id, reasoning_content, ...rest } = m;
  let h = '';
  if (tool_call_id) h += `<div class="lbl">tool_call_id</div><div class="mono small">${esc(tool_call_id)}</div>`;
  if (reasoning_content) h += '<div class="lbl">reasoning_content</div>' + block(reasoning_content, 'reason');
  if (content != null && content !== '') h += '<div class="lbl">content</div>' + block(content);
  if (tool_calls && tool_calls.length) h += `<div class="lbl">tool_calls（${tool_calls.length}）</div>` + tool_calls.map(toolCall).join('');
  for (const [k, v] of Object.entries(rest)) h += `<div class="lbl">${esc(k)}</div>` + block(v);
  return h || '<div class="muted">（空消息）</div>';
}

function preview(m) {
  if (m.role === 'tool') {
    const i = toolInfo(m.content);
    const firstOut = oneLine(tagOf(asStr(m.content), 'output') ?? m.content);
    return (i.code != null ? `exit ${i.code} · ` : '') + firstOut;
  }
  if (m.tool_calls && m.tool_calls.length) {
    return m.tool_calls.map(c => { const a = parseArgs(c); return `${c.function?.name}: ${a && a.command ? a.command : (c.function?.arguments || '')}`; }).join(' ｜ ');
  }
  return asStr(m.content) || (m.reasoning_content ? '（仅推理）' + m.reasoning_content : '');
}

function msgRow(m, status, open, extra = '') {
  const badges = extra ? [extra] : [];
  if (status === 'new') badges.push('<span class="b b-new">新增</span>');
  if (status === 'carried') badges.push('<span class="b b-old">沿用</span>');
  if (m.role === 'tool') {
    const i = toolInfo(m.content);
    if (i.dup) badges.push('<span class="b b-warn" title="output 与 stdout 内容完全相同，同一份输出被发送了两遍">stdout 重复</span>');
    if (i.code && i.code !== '0') badges.push(`<span class="b b-err">exit ${esc(i.code)}</span>`);
    if (i.exc) badges.push('<span class="b b-err">exception</span>');
  }
  if (m.role === 'assistant' && m.tool_calls?.length) badges.push(`<span class="b b-old">${m.tool_calls.length} 个调用</span>`);
  const idx = reg(MSGS, m);
  return `<details class="msg r-${esc(m.role)}${status ? ' s-' + status : ''}" data-m="${idx}"${open ? ' open' : ''}>`
    + `<summary><span class="role">${esc(m.role)}</span>${badges.join('')}<span class="pv">${esc(oneLine(preview(m)))}</span><span class="sz">≈${fmt(approxTok(m))} tok</span></summary>`
    + `<div class="mb"${open ? ' data-done="1"' : ''}>${open ? msgBody(m) : ''}</div></details>`;
}

function usageChips(u) {
  if (!u) return '<span class="chip">未记录 usage</span>';
  const r = u.completion_tokens_details?.reasoning_tokens, c = u.prompt_tokens_details?.cached_tokens;
  return `<span class="chip" title="prompt_tokens">in ${fmt(u.prompt_tokens)}</span>`
    + `<span class="chip" title="completion_tokens（含推理）">out ${fmt(u.completion_tokens)}</span>`
    + (r != null ? `<span class="chip" title="reasoning_tokens">推理 ${fmt(r)}</span>` : '')
    + (c ? `<span class="chip" title="cached_tokens">缓存命中 ${fmt(c)}</span>` : '');
}

function panelHead(dir, title, meta, rawIdx) {
  return `<div class="p-head"><h3><span class="dir">${dir}</span>${title}</h3><span class="meta">${meta}</span>`
    + `<span class="tabs"><button class="on" data-tab="view">解析</button><button data-tab="raw" data-raw="${rawIdx}">原始 JSON</button></span>`
    + `<button class="copy" data-raw="${rawIdx}" type="button">复制</button></div>`;
}

function panel(cls, dir, title, meta, rawObj, viewHtml) {
  const rawIdx = reg(RAWS, rawObj);
  return `<section class="panel ${cls}">${panelHead(dir, title, meta, rawIdx)}<div class="view">${viewHtml}</div><div class="rawv hidden"></div></section>`;
}

function responseView(resp, kind) {
  if (!resp) return '<div class="muted">没有记录到这次请求的响应（运行可能在此中断）。</div>';
  const ch = resp.choices?.[0] || {}, m = ch.message || {};
  let h = '';
  if (m.reasoning_content) {
    h += `<details class="sec"><summary><span class="tag">reasoning_content</span><span class="muted">${fmt(m.reasoning_content.length)} 字符，点击展开</span></summary><div class="sb">${block(m.reasoning_content, 'reason')}</div></details>`;
  }
  if (m.content) {
    h += `<div class="lbl">content${kind === 'compaction' ? '（将写入 working_memory）' : ''}</div>` + block(m.content, kind === 'compaction' ? 'wm' : '');
  } else if (kind === 'compaction') {
    h += '<div class="lbl">content</div><div class="warn-text">（空）</div>';
  }
  if (m.tool_calls?.length) h += `<div class="lbl">tool_calls（${m.tool_calls.length}）</div>` + m.tool_calls.map(toolCall).join('');
  if (!m.content && !m.tool_calls?.length && !m.reasoning_content) h += '<div class="muted">（响应中没有内容）</div>';
  return h;
}

function toolResultsBox(resp) {
  const calls = resp?.choices?.[0]?.message?.tool_calls || [];
  if (!calls.length) return '';
  const rows = calls.map(c => {
    const key = D.tool_results[c.id];
    if (!key) return `<div class="res"><div class="res-head"><span class="fn">${esc(c.function?.name)}</span><span class="cid">${esc(c.id)}</span><span class="b b-warn">未记录结果</span></div></div>`;
    const t = POOL[key], i = toolInfo(t.content);
    const st = i.exc ? '<span class="b b-err">exception</span>' : i.code != null ? `<span class="b ${i.code === '0' ? 'b-new' : 'b-err'}">exit ${esc(i.code)}</span>` : '';
    return `<div class="res"><div class="res-head"><span class="fn">${esc(c.function?.name)}</span><span class="cid">${esc(c.id)}</span>${st}${i.dup ? '<span class="b b-warn">stdout 重复</span>' : ''}<span class="sz">≈${fmt(approxTok(t))} tok</span></div>${block(t.content)}</div>`;
  }).join('');
  return `<div class="box"><h4>客户端执行结果</h4><div class="note">不属于 API 输出：这是工具在本地执行后的返回，会作为 tool 消息出现在下一次请求的输入里。</div>${rows}</div>`;
}

/* ---------- compaction input: split the user content into its tagged sections ---------- */
function tryMessages(text) {
  try { const v = JSON.parse(text); if (Array.isArray(v) && v.every(x => x && typeof x.role === 'string')) return v; } catch {}
  return null;
}
function compactionUser(content) {
  const s = asStr(content);
  const whole = tryMessages(s);
  if (whole) return section('transcript（整段 JSON）', `${whole.length} 条消息`, whole.map(m => msgRow(m, null, false)).join(''), false);
  const re = /<(task|prior_working_memory|transcript)>\n?([\s\S]*?)\n?<\/\1>/g;
  let out = '', last = 0, m, found = false;
  while ((m = re.exec(s))) {
    found = true;
    const before = s.slice(last, m.index).trim();
    if (before) out += section('文本', `${fmt(before.length)} 字符`, block(before), true);
    const msgs = m[1] === 'transcript' ? tryMessages(m[2]) : null;
    if (msgs) out += section('<transcript>', `${msgs.length} 条消息 · ≈${fmt(Math.ceil(m[2].length / 4))} tok`, msgs.map(x => msgRow(x, null, false)).join(''), false);
    else out += section(`<${m[1]}>`, `≈${fmt(Math.ceil(m[2].length / 4))} tok`, block(m[2], m[1] === 'prior_working_memory' ? 'wm' : ''), m[1] === 'prior_working_memory');
    last = re.lastIndex;
  }
  const tail = s.slice(last).trim();
  if (tail) out += section(found ? '末尾指令' : 'content', `${fmt(tail.length)} 字符`, block(tail), true);
  return out;
}
function section(tag, meta, inner, open) {
  return `<details class="sec"${open ? ' open' : ''}><summary><span class="tag">${esc(tag)}</span><span class="muted">${esc(meta)}</span></summary><div class="sb">${inner}</div></details>`;
}

/* ---------- cards ---------- */
function promptTokens(c) { return c.response?.usage?.prompt_tokens; }

function actionCard(c, n) {
  const msgs = c.prompt.map(k => POOL[k]);
  const nNew = c.status.filter(s => s === 'new').length, nOld = c.status.length - nNew;
  // A working memory produced by the compaction right before this request is
  // already shown in that card, so mark it and keep it folded here.
  const prev = n > 0 && CALLS[n - 1].kind === 'compaction' ? CALLS[n - 1] : null;
  const wm = prev?.response?.choices?.[0]?.message?.content;
  const rows = msgs.map((m, i) => {
    const fromWm = wm && m.role === 'user' && typeof m.content === 'string' && m.content.trim() && wm.includes(m.content.trim().slice(0, 200));
    const extra = fromWm ? `<span class="b b-warn">working memory · 来自 #${n} 压缩输出</span>` : '';
    const open = !fromWm && c.status[i] === 'new' && m.role !== 'system' && !(n === firstAction && m.role === 'user');
    return msgRow(m, n === firstAction ? null : c.status[i], open, extra);
  }).join('');
  const diff = n === firstAction ? '<div class="diff">第一次请求：system + 任务描述</div>'
    : `<div class="diff">相比上一次动作请求：<b class="g">新增 ${nNew}</b> · 沿用 ${nOld}${c.removed ? ` · <b class="r">移除 ${c.removed}</b>` : ''}</div>`;
  const ch = c.response?.choices?.[0] || {};
  const input = panel('in', '→', '输入 messages', `${msgs.length} 条 · ≈${fmt(approxTok(msgs))} tok（估算）`, msgs, diff + rows);
  const output = panel('out', '←', '输出 response', `finish_reason: <b>${esc(ch.finish_reason ?? '—')}</b>`, c.response,
    `<div class="p-head" style="margin:-2px 0 8px">${usageChips(c.response?.usage)}</div>` + responseView(c.response, 'action') + toolResultsBox(c.response));
  return cardShell(c, n, `第 ${c.step} 步 · 动作请求`, input, output);
}

function compactionCard(c, n) {
  const prompt = c.prompt || [];
  const view = prompt.map(m => (m.role === 'user' && typeof m.content === 'string')
    ? `<div class="lbl">user</div>${compactionUser(m.content)}` : msgRow(m, null, false)).join('');
  const ch = c.response?.choices?.[0] || {};
  const nextAction = CALLS.slice(n + 1).find(x => x.kind === 'action');
  const effect = `<div class="effect"><span class="muted">active prompt 估算</span><span class="big">${fmt(c.est_before)}</span><span class="arrow">→</span><span class="big">${fmt(c.est_after)}</span><span class="muted">tok</span>`
    + (nextAction && nextAction.removed ? `<span class="chip">下一次请求移除 ${nextAction.removed} 条消息</span>` : '') + '</div>';
  const input = panel('in', '→', '输入 messages', `${prompt.length} 条 · ≈${fmt(approxTok(prompt))} tok（估算）`, prompt, view);
  const output = panel('out', '←', '输出 response', `finish_reason: <b>${esc(ch.finish_reason ?? '—')}</b>`, c.response,
    effect + `<div class="p-head" style="margin:-2px 0 8px">${usageChips(c.response?.usage)}</div>` + responseView(c.response, 'compaction'));
  return cardShell(c, n, `第 ${c.step} 步后 · 上下文压缩`, input, output);
}

function cardShell(c, n, title, input, output) {
  const flags = (c.flags || []).map(f => `<span class="chip warn">${esc(f)}</span>`).join('');
  return `<article class="card k-${c.kind}" id="c${n}" data-n="${n}"><div class="card-head"><span class="no">#${n + 1}</span>`
    + `<span class="kind k-${c.kind}">${c.kind === 'action' ? '动作请求' : '压缩请求'}</span><h2>${esc(title)}</h2>${flags}<span class="grow"></span>`
    + `<span class="chip">prompt_tokens ${fmt(promptTokens(c))}</span></div><div class="cols">${input}${output}</div></article>`;
}

function navItem(c, n) {
  let sub;
  if (c.kind === 'action') {
    const calls = c.response?.choices?.[0]?.message?.tool_calls || [];
    sub = calls.length ? calls.map(x => { const a = parseArgs(x); return a && a.command ? a.command : x.function?.name; }).join(' ｜ ') : '（无工具调用）';
  } else {
    sub = `${fmt(c.est_before)} → ${fmt(c.est_after)} tok`;
  }
  const fl = c.flags?.length ? `<span class="fl">⚠ ${esc(c.flags.join('，'))}</span> ` : '';
  return `<a class="nav-i k-${c.kind}" href="#c${n}" data-n="${n}"><span class="n">#${n + 1}</span><span>${c.kind === 'action' ? '动作' : '压缩'} · ${c.kind === 'action' ? '第 ' + c.step + ' 步' : c.step + ' 步后'}</span><span class="tk">${fmt(promptTokens(c))}</span><span class="sub">${fl}${esc(oneLine(sub))}</span></a>`;
}

/* ---------- header ---------- */
const firstAction = CALLS.findIndex(c => c.kind === 'action');
function header() {
  const acts = CALLS.filter(c => c.kind === 'action'), comps = CALLS.filter(c => c.kind === 'compaction');
  const sum = (arr, f) => arr.reduce((s, c) => s + (Number(f(c)) || 0), 0);
  const stats = [
    ['动作请求', acts.length], ['压缩请求', comps.length],
    ['动作 prompt_tokens 合计', sum(acts, c => c.response?.usage?.prompt_tokens)],
    ['动作 completion 合计', sum(acts, c => c.response?.usage?.completion_tokens)],
    ['压缩 prompt_tokens 合计', sum(comps, c => c.response?.usage?.prompt_tokens)],
    ['压缩 completion 合计', sum(comps, c => c.response?.usage?.completion_tokens)],
    ['有异常标记', CALLS.filter(c => c.flags?.length).length],
  ];
  document.getElementById('src').textContent = `${D.meta.source}${D.meta.model ? ' · ' + D.meta.model : ''}`;
  document.getElementById('stats').innerHTML = stats.map(([k, v]) => `<div class="stat"><b>${fmt(v)}</b><span>${esc(k)}</span></div>`).join('');
  const max = Math.max(1, ...CALLS.map(c => promptTokens(c) || 0), D.meta.threshold || 0);
  let bars = CALLS.map((c, n) => {
    const v = promptTokens(c) || 0;
    return `<div class="bar k-${c.kind}${c.flags?.length ? ' flag' : ''}" data-n="${n}" style="height:${Math.max(2, v / max * 100)}%" title="#${n + 1} ${c.kind === 'action' ? '动作 · 第 ' + c.step + ' 步' : '压缩 · ' + c.step + ' 步后'}\nprompt_tokens ${fmt(v)}${c.flags?.length ? '\n⚠ ' + c.flags.join('，') : ''}"></div>`;
  }).join('');
  if (D.meta.threshold) {
    bars += `<div class="thr" style="bottom:${D.meta.threshold / max * 100}%"><span>阈值 ${fmt(D.meta.threshold)}</span></div>`;
    document.getElementById('thr-legend').innerHTML = '<i class="sw" style="background:none;border-top:2px dashed var(--red);height:0;width:14px"></i>压缩阈值（作用于估算值）';
  }
  document.getElementById('chart').innerHTML = bars;
}

/* ---------- interactions ---------- */
document.addEventListener('toggle', e => {
  const d = e.target;
  if (!(d instanceof HTMLDetailsElement) || !d.open || !d.matches('details.msg')) return;
  const mb = d.querySelector(':scope > .mb');
  if (mb && !mb.dataset.done) { mb.innerHTML = msgBody(MSGS[+d.dataset.m]); mb.dataset.done = '1'; }
}, true);

function copyText(t) {
  if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(t);
  const ta = document.createElement('textarea'); ta.value = t; document.body.appendChild(ta); ta.select();
  try { document.execCommand('copy'); } finally { ta.remove(); }
  return Promise.resolve();
}

document.addEventListener('click', e => {
  const more = e.target.closest('.more');
  if (more) {
    const b = more.parentElement; const clamped = b.classList.toggle('clamp');
    more.textContent = clamped ? '展开全部 ↓' : '收起 ↑'; return;
  }
  const tab = e.target.closest('.tabs button');
  if (tab) {
    const p = tab.closest('.panel');
    p.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b === tab));
    const raw = tab.dataset.tab === 'raw', rv = p.querySelector('.rawv');
    if (raw && !rv.dataset.done) { rv.innerHTML = block(JSON.stringify(RAWS[+tab.dataset.raw], null, 2), 'raw'); rv.dataset.done = '1'; }
    rv.classList.toggle('hidden', !raw); p.querySelector('.view').classList.toggle('hidden', raw); return;
  }
  const cp = e.target.closest('.copy');
  if (cp) { copyText(JSON.stringify(RAWS[+cp.dataset.raw], null, 2)).then(() => { cp.textContent = '已复制'; setTimeout(() => cp.textContent = '复制', 1200); }); return; }
  const bar = e.target.closest('.bar');
  if (bar) { const el = document.getElementById('c' + bar.dataset.n); if (el && !el.classList.contains('hidden')) el.scrollIntoView({ behavior: 'smooth' }); }
});

let filter = 'all', query = '';
const HAY = [];
function hay(n) {
  if (HAY[n] == null) {
    const c = CALLS[n];
    const input = c.kind === 'action' ? c.prompt.map(k => POOL[k]) : c.prompt;
    HAY[n] = (JSON.stringify(input) + JSON.stringify(c.response || {})).toLowerCase();
  }
  return HAY[n];
}
function applyFilter() {
  let shown = 0;
  CALLS.forEach((c, n) => {
    const okF = filter === 'all' || (filter === 'flag' ? c.flags?.length > 0 : c.kind === filter);
    const okQ = !query || hay(n).includes(query);
    const vis = okF && okQ; if (vis) shown++;
    document.getElementById('c' + n).classList.toggle('hidden', !vis);
    document.querySelector(`.nav-i[data-n="${n}"]`).classList.toggle('hidden', !vis);
  });
  document.getElementById('count').textContent = `显示 ${shown} / ${CALLS.length}`;
}
document.getElementById('filters').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  filter = b.dataset.f; document.querySelectorAll('#filters button').forEach(x => x.classList.toggle('on', x === b)); applyFilter();
});
let qt; document.getElementById('q').addEventListener('input', e => { clearTimeout(qt); qt = setTimeout(() => { query = e.target.value.trim().toLowerCase(); applyFilter(); }, 200); });

function visibleCards() { return [...document.querySelectorAll('article.card:not(.hidden)')]; }
document.addEventListener('keydown', e => {
  if (e.target.matches('input,textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key !== 'j' && e.key !== 'k') return;
  const cards = visibleCards(); if (!cards.length) return;
  const tops = cards.map(c => c.getBoundingClientRect().top);
  let target;
  if (e.key === 'j') target = cards[tops.findIndex(t => t > 20)] || cards[cards.length - 1];
  else { const i = tops.map(t => t < -5).lastIndexOf(true); target = cards[Math.max(0, i)]; }
  target.scrollIntoView({ behavior: 'smooth' });
});

const io = new IntersectionObserver(entries => {
  entries.forEach(en => {
    if (!en.isIntersecting) return;
    const n = en.target.dataset.n;
    document.querySelectorAll('.nav-i.cur').forEach(x => x.classList.remove('cur'));
    const item = document.querySelector(`.nav-i[data-n="${n}"]`);
    if (item) { item.classList.add('cur'); item.scrollIntoView({ block: 'nearest' }); }
  });
}, { rootMargin: '0px 0px -75% 0px' });

/* ---------- boot ---------- */
header();
document.getElementById('nav').innerHTML = CALLS.map(navItem).join('');
document.getElementById('main').innerHTML = CALLS.map((c, n) => c.kind === 'action' ? actionCard(c, n) : compactionCard(c, n)).join('');
document.querySelectorAll('article.card').forEach(el => io.observe(el));
applyFilter();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
