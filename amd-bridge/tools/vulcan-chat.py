#!/usr/bin/env python3
"""Vulcan Studio — Local macOS live inference chat UI & OpenAI-compatible API
backed by an AMD Polaris 10 (RX 470/480/570/580) eGPU running native bare-metal
GCN3 (gfx803) shaders over Thunderbolt 3/4 on Apple Silicon.

Supports:
  --engine llama31     (default) Llama-3.1-8B Q4_K_M/Q4_0 GGUF (batched LDS prefill, 8K FP16 FlashAttention KV)
  --engine mistral7b   Mistral-7B-Instruct-v0.2 Q4_K_M/Q4_0 GGUF (batched LDS prefill, 8K FP16 FlashAttention KV)
  --engine qwen3       Qwen3-4B Q4_0/Q4_1 GGUF (~33 tok/s, Thinking toggle)
  --engine stories15m  stories15M FP32 (~1,445 tok/s, TinyStories completion)

Endpoints:
  GET  /                     Vulcan Studio web UI
  GET  /api/status           Live GPU health, VRAM, KV cache, temp, GRBM
  POST /api/generate         Native streaming SSE endpoint
  GET  /v1/models            OpenAI-compatible model listing
  POST /v1/chat/completions  OpenAI-compatible chat completions (stream & non-stream)
"""

import argparse
import codecs
import http.server
import json
import os
import re
import signal
import socketserver
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MISTRAL_BIN = ROOT / "tools" / "vulcan-mistral"
QWEN_BIN = ROOT / "tools" / "vulcan-qwen"
LLAMA_BIN = ROOT / "tools" / "vulcan-llama"
DEFAULT_LLAMA31 = ROOT / "models" / "gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy.Q4_K_M.gguf"
DEFAULT_MISTRAL = ROOT / "models" / "mistral-7b-instruct-v0.2-heretic.Q4_K_M.gguf"
DEFAULT_QWEN = ROOT / "models" / "Qwen3-4B-Q4_0.gguf"
DEFAULT_STORIES = ROOT / "models" / "stories15M.bin"
DEFAULT_STORIES_TOK = ROOT / "models" / "tokenizer.bin"

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vulcan Studio — RX 470 8GB Bare-Metal Inference</title>
<style>
  :root {
    --bg: #080a0f;
    --bg-elev: #0e121a;
    --surface: #131924;
    --surface-2: #1a2232;
    --border: #232d42;
    --border-hi: #344363;
    --text: #eef2f8;
    --muted: #8a97b2;
    --dim: #5d6a85;
    --accent: #ff4d2e;
    --accent-2: #ff8552;
    --accent-glow: rgba(255, 77, 46, 0.22);
    --accent-soft: rgba(255, 77, 46, 0.13);
    --ok: #22c55e;
    --ok-soft: rgba(34, 197, 94, 0.14);
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: var(--sans); -webkit-font-smoothing: antialiased;
  }
  body::before {
    content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background:
      radial-gradient(900px 420px at 18% -10%, rgba(255, 77, 46, 0.10), transparent 60%),
      radial-gradient(700px 380px at 88% 0%, rgba(56, 189, 248, 0.06), transparent 60%);
  }

  .shell {
    position: relative; z-index: 1;
    display: grid; grid-template-columns: 296px 1fr; height: 100vh; width: 100vw;
  }
  .shell.sidebar-collapsed { grid-template-columns: 0px 1fr; }

  /* ── Sidebar ── */
  aside {
    background: rgba(14, 18, 26, 0.92);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
    backdrop-filter: blur(18px);
    transition: opacity 0.18s;
  }
  .shell.sidebar-collapsed aside { opacity: 0; pointer-events: none; border-right: none; }

  .side-top {
    padding: 16px 14px 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .logo {
    width: 34px; height: 34px; border-radius: 10px; flex-shrink: 0;
    background: linear-gradient(135deg, #ff5d3a, #b81d24);
    display: grid; place-items: center; font-weight: 800; font-size: 15px; color: #fff;
    box-shadow: 0 4px 18px var(--accent-glow), inset 0 1px 0 rgba(255,255,255,0.28);
  }
  .brand-txt { min-width: 0; }
  .brand-txt h1 { margin: 0; font-size: 14.5px; font-weight: 700; letter-spacing: 0.01em; }
  .brand-txt .tag { font-size: 10.5px; color: var(--accent-2); font-family: var(--mono); }

  .btn-new {
    width: calc(100% - 28px); margin: 12px 14px 8px;
    padding: 9px 12px; border-radius: 10px;
    background: linear-gradient(135deg, var(--accent), #d63222);
    color: #fff; border: none; font-size: 12.5px; font-weight: 600; cursor: pointer;
    display: flex; align-items: center; justify-content: center; gap: 7px;
    box-shadow: 0 4px 14px rgba(255, 77, 46, 0.25);
    transition: transform 0.1s, filter 0.15s;
  }
  .btn-new:hover { filter: brightness(1.08); transform: translateY(-1px); }

  .side-scroll { flex: 1; overflow-y: auto; padding: 6px 12px 14px; display: flex; flex-direction: column; gap: 14px; }
  .sec-title {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em;
    color: var(--dim); padding: 0 4px; margin-bottom: 6px;
    display: flex; align-items: center; justify-content: space-between;
  }

  /* Chat session list */
  .chat-list { display: flex; flex-direction: column; gap: 4px; max-height: 170px; overflow-y: auto; }
  .chat-item {
    display: flex; align-items: center; gap: 6px; padding: 7px 9px; border-radius: 9px;
    font-size: 12.5px; color: var(--muted); cursor: pointer; border: 1px solid transparent;
    transition: background 0.12s, color 0.12s;
  }
  .chat-item:hover { background: var(--surface); color: var(--text); }
  .chat-item.active { background: var(--surface-2); border-color: var(--border-hi); color: var(--text); font-weight: 500; }
  .chat-item .title { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .chat-item .del {
    opacity: 0; background: none; border: none; color: var(--dim); cursor: pointer;
    font-size: 13px; padding: 0 3px; line-height: 1;
  }
  .chat-item:hover .del { opacity: 1; }
  .chat-item .del:hover { color: #f87171; }

  /* Hardware telemetry card in sidebar */
  .hw-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 12px; display: flex; flex-direction: column; gap: 9px;
  }
  .meter-row { display: flex; flex-direction: column; gap: 4px; }
  .meter-lbl { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .meter-lbl strong { color: var(--text); font-weight: 600; }
  .meter-bar { height: 6px; border-radius: 999px; background: #0a0d14; overflow: hidden; border: 1px solid rgba(255,255,255,0.04); }
  .meter-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
  .meter-fill.vram { background: linear-gradient(90deg, var(--accent), var(--amber)); }
  .meter-fill.kv { background: linear-gradient(90deg, #0ea5e9, #22c55e); }
  .hw-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .hw-mini { background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; }
  .hw-mini .k { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--dim); }
  .hw-mini .v { font-family: var(--mono); font-size: 12px; font-weight: 600; color: var(--text); margin-top: 2px; }
  .spark-box { background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px; padding: 7px 8px 4px; }
  .spark-head { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); font-family: var(--mono); margin-bottom: 3px; }
  #sparkSvg { width: 100%; height: 38px; display: block; }

  /* Controls & System Prompt */
  .ctrl-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 12px; display: flex; flex-direction: column; gap: 9px;
  }
  .presets { display: flex; flex-wrap: wrap; gap: 5px; }
  .preset-btn {
    background: var(--bg-elev); border: 1px solid var(--border); color: var(--muted);
    padding: 3px 7px; border-radius: 6px; font-size: 10.5px; cursor: pointer;
  }
  .preset-btn:hover, .preset-btn.active { border-color: var(--accent); color: var(--text); background: var(--accent-soft); }
  .sys-input {
    width: 100%; min-height: 62px; max-height: 120px; resize: vertical;
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px;
    color: var(--text); font-family: var(--sans); font-size: 12px; line-height: 1.45;
    padding: 7px 9px; outline: none;
  }
  .sys-input:focus { border-color: var(--accent); }
  .slider-row { display: flex; flex-direction: column; gap: 3px; }
  .slider-head { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); }
  .slider-head span:last-child { font-family: var(--mono); color: var(--text); font-weight: 600; }
  .slider-row input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; margin: 0; }

  /* ── Main Chat Area ── */
  .main { display: flex; flex-direction: column; height: 100vh; min-width: 0; }
  header {
    padding: 11px 20px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    background: rgba(14, 18, 26, 0.72); backdrop-filter: blur(14px);
  }
  .hdr-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .icon-btn {
    background: var(--surface); border: 1px solid var(--border); color: var(--muted);
    width: 32px; height: 32px; border-radius: 8px; cursor: pointer;
    display: grid; place-items: center; font-size: 15px; flex-shrink: 0;
  }
  .icon-btn:hover { color: var(--text); border-color: var(--border-hi); }
  .model-badge { display: flex; flex-direction: column; min-width: 0; }
  .model-badge .m-name { font-size: 14px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .model-badge .m-sub { font-size: 11px; color: var(--muted); font-family: var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .hdr-pills { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .pill {
    font-family: var(--mono); font-size: 11px; padding: 4px 9px; border-radius: 999px;
    background: var(--surface); border: 1px solid var(--border); color: var(--muted);
    display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
  }
  .pill.live { color: #86efac; border-color: rgba(34, 197, 94, 0.35); background: var(--ok-soft); }
  .pill.busy { color: #fed7aa; border-color: rgba(255, 77, 46, 0.45); background: var(--accent-soft); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .pill.busy .dot { background: var(--accent); box-shadow: 0 0 10px var(--accent); animation: pulse 0.9s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }

  /* Messages feed */
  #messages {
    flex: 1; overflow-y: auto; padding: 24px 24px 16px;
    display: flex; flex-direction: column; gap: 18px;
  }
  .feed-inner { width: 100%; max-width: 840px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; flex: 1; }

  .empty { margin: auto; max-width: 680px; text-align: center; padding: 20px 10px; }
  .hero-badge {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 12px; border-radius: 999px;
    background: var(--accent-soft); border: 1px solid rgba(255, 77, 46, 0.32);
    color: var(--accent-2); font-family: var(--mono); font-size: 11px; font-weight: 600;
    margin-bottom: 14px;
  }
  .empty h2 { margin: 0 0 10px; font-size: 26px; font-weight: 750; letter-spacing: -0.02em; }
  .empty p { margin: 0 0 22px; color: var(--muted); font-size: 14px; line-height: 1.6; }
  .chips { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; text-align: left; }
  .chip {
    background: var(--surface); border: 1px solid var(--border); color: var(--text);
    padding: 12px 14px; border-radius: 12px; cursor: pointer;
    transition: border-color .15s, background .15s, transform .12s;
  }
  .chip:hover { border-color: var(--accent); background: var(--surface-2); transform: translateY(-2px); }
  .chip .c-t { font-size: 13px; font-weight: 600; margin-bottom: 3px; }
  .chip .c-s { font-size: 11.5px; color: var(--muted); line-height: 1.4; }

  .msg { display: flex; flex-direction: column; gap: 6px; animation: fadeUp 0.16s ease-out; }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
  .msg.user { align-items: flex-end; }
  .msg.gpu { align-items: flex-start; }
  .msg-head { display: flex; align-items: center; gap: 8px; padding: 0 4px; }
  .msg .role { font-size: 11px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: var(--muted); }
  .msg.gpu .role { color: var(--accent-2); }
  .bubble {
    max-width: 90%; padding: 14px 17px; border-radius: 16px;
    font-size: 14.5px; line-height: 1.65; word-wrap: break-word;
  }
  .msg.user .bubble {
    background: linear-gradient(135deg, #1f2b42, #172033);
    border: 1px solid #304263; border-bottom-right-radius: 4px; white-space: pre-wrap;
  }
  .msg.gpu .bubble {
    background: var(--surface); border: 1px solid var(--border);
    border-bottom-left-radius: 4px; width: 100%; max-width: 100%;
  }

  /* Markdown typography inside GPU bubbles */
  .md p { margin: 0 0 10px; }
  .md p:last-child { margin-bottom: 0; }
  .md h1, .md h2, .md h3 { margin: 14px 0 8px; line-height: 1.3; font-weight: 700; }
  .md h1 { font-size: 18px; } .md h2 { font-size: 16px; } .md h3 { font-size: 14.5px; color: var(--accent-2); }
  .md ul, .md ol { margin: 6px 0 10px 20px; padding: 0; }
  .md li { margin: 4px 0; }
  .md blockquote {
    margin: 8px 0; padding: 6px 12px; border-left: 3px solid var(--accent);
    background: rgba(255,77,46,0.06); color: var(--muted); border-radius: 0 8px 8px 0;
  }
  .md code.inline {
    font-family: var(--mono); font-size: 12.5px; padding: 2px 5px; border-radius: 5px;
    background: #0a0e16; border: 1px solid var(--border); color: #fda4af;
  }
  .code-block {
    margin: 10px 0; border-radius: 10px; overflow: hidden;
    border: 1px solid var(--border); background: #090c13;
  }
  .code-head {
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 11px; background: #101521; border-bottom: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px; color: var(--muted);
  }
  .code-copy {
    background: transparent; border: 1px solid var(--border); color: var(--muted);
    padding: 2px 8px; border-radius: 5px; font-size: 10.5px; cursor: pointer;
  }
  .code-copy:hover { color: var(--text); border-color: var(--accent); }
  .code-block pre {
    margin: 0; padding: 11px 13px; overflow-x: auto;
    font-family: var(--mono); font-size: 12.5px; line-height: 1.5; color: #dbeafe;
  }
  .caret {
    display: inline-block; width: 7px; height: 15px; margin-left: 3px; vertical-align: -2px;
    background: var(--accent); border-radius: 2px; animation: blink .75s steps(1) infinite;
  }
  @keyframes blink { 50% { opacity: 0; } }

  .msg-foot {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    font-family: var(--mono); font-size: 11px; color: var(--muted); padding: 0 4px;
  }
  .act-btn {
    background: transparent; border: 1px solid transparent; color: var(--dim);
    padding: 2px 7px; border-radius: 6px; font-size: 11px; cursor: pointer;
  }
  .act-btn:hover { color: var(--text); border-color: var(--border); background: var(--surface); }

  /* Composer */
  .composer-wrap {
    padding: 12px 24px 18px; border-top: 1px solid var(--border);
    background: rgba(8, 10, 15, 0.92); backdrop-filter: blur(12px);
  }
  .composer-inner { max-width: 840px; margin: 0 auto; }
  .composer {
    display: flex; gap: 10px; align-items: flex-end;
    background: var(--surface); border: 1px solid var(--border); border-radius: 15px;
    padding: 9px 11px; transition: border-color 0.15s, box-shadow 0.15s;
  }
  .composer:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
  textarea#input {
    flex: 1; background: transparent; border: none; outline: none; resize: none;
    color: var(--text); font-family: var(--sans); font-size: 14.5px; line-height: 1.5;
    max-height: 180px; min-height: 26px; padding: 3px 4px;
  }
  .btn-send {
    background: linear-gradient(135deg, var(--accent), #cf2f20); color: #fff;
    border: none; border-radius: 10px; padding: 9px 18px; font-weight: 650; font-size: 13px;
    cursor: pointer; white-space: nowrap; transition: filter 0.12s;
  }
  .btn-send:hover { filter: brightness(1.08); }
  .btn-send.stop { background: #334155; }
  .hint-bar {
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 7px; padding: 0 4px; font-size: 11px; color: var(--dim);
  }
  .hint-bar kbd {
    font-family: var(--mono); font-size: 10px; padding: 1px 5px; border-radius: 4px;
    background: var(--surface); border: 1px solid var(--border); color: var(--muted);
  }

  @media (max-width: 860px) {
    .shell { grid-template-columns: 0px 1fr; }
    .chips { grid-template-columns: 1fr; }
    .hdr-pills .hide-sm { display: none; }
  }
</style>
</head>
<body>
<div class="shell" id="shell">
  <aside>
    <div class="side-top">
      <div class="brand">
        <div class="logo">V</div>
        <div class="brand-txt">
          <h1>Vulcan Studio</h1>
          <div class="tag">RX 470 8GB &bull; GCN3</div>
        </div>
      </div>
      <button class="icon-btn" id="exportBtn" title="Export chat as Markdown">&#8681;</button>
    </div>

    <button class="btn-new" id="newChatBtn">+ New Conversation</button>

    <div class="side-scroll">
      <div>
        <div class="sec-title"><span>Conversations</span><span id="chatCount">0</span></div>
        <div class="chat-list" id="chatList"></div>
      </div>

      <div>
        <div class="sec-title"><span>RX 470 Hardware Telemetry</span><span id="tempVal">--°C</span></div>
        <div class="hw-card">
          <div class="meter-row">
            <div class="meter-lbl"><span>GDDR5 VRAM</span><strong id="vramLbl">— / 8.00 GiB</strong></div>
            <div class="meter-bar"><div class="meter-fill vram" id="vramBar" style="width:0%"></div></div>
          </div>
          <div class="meter-row">
            <div class="meter-lbl"><span>GPU KV Cache</span><strong id="kvLbl">0 / 4,096 tok</strong></div>
            <div class="meter-bar"><div class="meter-fill kv" id="kvBar" style="width:0%"></div></div>
          </div>
          <div class="hw-grid">
            <div class="hw-mini"><div class="k">Speed</div><div class="v" id="hwSpeed">— tok/s</div></div>
            <div class="hw-mini"><div class="k">Eff. GDDR5</div><div class="v" id="hwBw">— GB/s</div></div>
            <div class="hw-mini"><div class="k">GRBM</div><div class="v" id="hwGrbm">—</div></div>
            <div class="hw-mini"><div class="k">VM Fault</div><div class="v" id="hwFault">—</div></div>
          </div>
          <div class="spark-box">
            <div class="spark-head"><span>Token/s Waveform</span><span id="sparkPeak">peak —</span></div>
            <svg id="sparkSvg" viewBox="0 0 240 38" preserveAspectRatio="none">
              <defs>
                <linearGradient id="spGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#ff4d2e" stop-opacity="0.45"/>
                  <stop offset="100%" stop-color="#ff4d2e" stop-opacity="0.0"/>
                </linearGradient>
              </defs>
              <path id="sparkArea" d="" fill="url(#spGrad)"/>
              <polyline id="sparkLine" points="" fill="none" stroke="#ff5d3a" stroke-width="1.8" stroke-linejoin="round"/>
            </svg>
          </div>
        </div>
      </div>

      <div>
        <div class="sec-title"><span>System Prompt</span></div>
        <div class="ctrl-card">
          <div class="presets">
            <button class="preset-btn active" data-sys="">Default</button>
            <button class="preset-btn" data-sys="You are a sharp, concise systems engineer. Give direct, technically rigorous answers with concrete code or register details.">Systems Eng</button>
            <button class="preset-btn" data-sys="Be direct, blunt, and ultra-concise. No filler or preamble.">Direct</button>
            <button class="preset-btn" data-sys="You are a vivid, imaginative creative writer with rich prose and crisp pacing.">Creative</button>
          </div>
          <textarea class="sys-input" id="sysPrompt" placeholder="Optional system instructions…"></textarea>
        </div>
      </div>

      <div>
        <div class="sec-title"><span>Sampler Controls</span></div>
        <div class="ctrl-card">
          <div class="slider-row">
            <div class="slider-head"><span>Temperature</span><span id="tempNum">0.60</span></div>
            <input id="temp" type="range" min="0" max="1.5" step="0.05" value="0.60">
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Top-P</span><span id="topPNum">0.90</span></div>
            <input id="topP" type="range" min="0.1" max="1.0" step="0.05" value="0.90">
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Top-K</span><span id="topKNum">40</span></div>
            <input id="topK" type="range" min="0" max="100" step="5" value="40">
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Repeat Penalty</span><span id="repNum">1.10</span></div>
            <input id="repPen" type="range" min="1.0" max="1.4" step="0.02" value="1.10">
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Max New Tokens</span><span id="maxTokNum">512</span></div>
            <input id="maxTok" type="range" min="64" max="2048" step="64" value="512">
          </div>
          <div id="thinkWrap" style="display:none; font-size:12px; color:var(--muted);">
            <label style="cursor:pointer; display:flex; align-items:center; gap:6px;">
              <input id="thinkMode" type="checkbox"> Qwen3 Thinking Mode
            </label>
          </div>
        </div>
      </div>
    </div>
  </aside>

  <section class="main">
    <header>
      <div class="hdr-left">
        <button class="icon-btn" id="toggleSideBtn" title="Toggle sidebar">&#9776;</button>
        <div class="model-badge">
          <div class="m-name" id="modelTitle">Loading RX 470 Engine…</div>
          <div class="m-sub" id="modelSub">AMD Radeon RX 470 8GB &bull; Thunderbolt 3 eGPU &bull; Zero-Driver Bare-Metal GCN3</div>
        </div>
      </div>
      <div class="hdr-pills">
        <span id="gpuPill" class="pill live"><span class="dot"></span><span id="gpuState">Connecting…</span></span>
        <span id="gflopsPill" class="pill hide-sm">0.0 GFLOPs</span>
        <span id="gemvPill" class="pill hide-sm">0 GEMVs</span>
      </div>
    </header>

    <main id="messages">
      <div class="feed-inner" id="feed"></div>
    </main>

    <div class="composer-wrap">
      <div class="composer-inner">
        <div class="composer">
          <textarea id="input" rows="1" placeholder="Message Mistral-7B running bare-metal on your RX 470 8GB…"></textarea>
          <button id="sendBtn" class="btn-send">Send</button>
        </div>
        <div class="hint-bar">
          <span><kbd>Enter</kbd> send &nbsp;&bull;&nbsp; <kbd>Shift+Enter</kbd> newline &nbsp;&bull;&nbsp; <kbd>Esc</kbd> stop &nbsp;&bull;&nbsp; <kbd>&#8984;K</kbd> new chat</span>
          <span id="kvHint">KV cache hot in RX 470 GDDR5</span>
        </div>
      </div>
    </div>
  </section>
</div>

<script>
const $ = id => document.getElementById(id);
const STORAGE_KEY = 'vulcan_studio_chats_v2';
let chats = [], activeId = null, generating = false, currentAbort = null;
let engineInfo = { engine: 'mistral7b', seq_len: 4096 };
let sparkPoints = [];
let userScrolledUp = false;

const STARTERS = [
  { t: "Explain bare-metal eGPU inference", s: "How a 2016 RX 470 runs a 7B LLM over Thunderbolt on Apple Silicon.", p: "Explain in clear technical terms how an external AMD Radeon RX 470 over Thunderbolt 3 can run a 7-billion-parameter LLM fast without a macOS GPU driver." },
  { t: "Write clean C bit-packing code", s: "Unpack 4-bit quantized blocks with scale and min into float32.", p: "Write a clean, well-commented C function that dequantizes a 32-weight 4-bit quantized block with an FP16 scale and FP16 min into a float array, and explain why Struct-of-Arrays improves GPU memory coalescing." },
  { t: "Compare Q4_K_M vs Q4_0", s: "Why super-block scales & mins preserve quality at 4.5 bits/weight.", p: "Compare Q4_K_M and Q4_0 quantization for 7B language models in 4 crisp bullet points." },
  { t: "Creative sci-fi flash fiction", s: "A rogue Polaris GPU wakes up on a silicon bridge.", p: "Write a punchy 120-word cyberpunk micro-story about an old 2016 Radeon graphics card resurrected over a Thunderbolt cable to think on its own." }
];

// ── Lightweight Safe Markdown Renderer ──
function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function renderInline(s) {
  let out = escHtml(s);
  out = out.replace(/`([^`]+)`/g, '<code class="inline">$1</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  return out;
}
function renderMarkdown(md) {
  if (!md) return '';
  const blocks = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
  let last = 0, m;
  while ((m = fenceRe.exec(md)) !== null) {
    if (m.index > last) blocks.push({ type: 'text', raw: md.slice(last, m.index) });
    blocks.push({ type: 'code', lang: m[1] || 'code', raw: m[2].replace(/\n$/, '') });
    last = fenceRe.lastIndex;
  }
  if (last < md.length) blocks.push({ type: 'text', raw: md.slice(last) });

  let html = '';
  for (const b of blocks) {
    if (b.type === 'code') {
      const codeId = 'cb_' + Math.random().toString(36).slice(2, 9);
      html += `<div class="code-block"><div class="code-head"><span>${escHtml(b.lang)}</span><button class="code-copy" data-copy="${codeId}">Copy</button></div><pre id="${codeId}">${escHtml(b.raw)}</pre></div>`;
      continue;
    }
    const lines = b.raw.split('\n');
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      const hm = line.match(/^(#{1,3})\s+(.*)$/);
      if (hm) { html += `<h${hm[1].length}>${renderInline(hm[2])}</h${hm[1].length}>`; i++; continue; }
      if (/^>\s?/.test(line)) {
        const q = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) { q.push(renderInline(lines[i].replace(/^>\s?/, ''))); i++; }
        html += `<blockquote>${q.join('<br>')}</blockquote>`; continue;
      }
      if (/^\s*[-*]\s+/.test(line)) {
        html += '<ul>';
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { html += `<li>${renderInline(lines[i].replace(/^\s*[-*]\s+/, ''))}</li>`; i++; }
        html += '</ul>'; continue;
      }
      if (/^\s*\d+\.\s+/.test(line)) {
        html += '<ol>';
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) { html += `<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`; i++; }
        html += '</ol>'; continue;
      }
      const p = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,3}\s|>\s?|\s*[-*]\s+|\s*\d+\.\s+)/.test(lines[i])) {
        p.push(renderInline(lines[i])); i++;
      }
      html += `<p>${p.join('<br>')}</p>`;
    }
  }
  return html;
}

// ── Sparkline ──
function updateSparkline(val) {
  sparkPoints.push(val);
  if (sparkPoints.length > 48) sparkPoints.shift();
  const peak = Math.max(1, ...sparkPoints);
  $('sparkPeak').textContent = `peak ${peak.toFixed(1)} t/s`;
  const w = 240, h = 36;
  const pts = sparkPoints.map((v, idx) => {
    const x = sparkPoints.length === 1 ? w : (idx / (sparkPoints.length - 1)) * w;
    const y = h - Math.max(2, (v / (peak * 1.1)) * (h - 4));
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  $('sparkLine').setAttribute('points', pts.join(' '));
  if (pts.length >= 2) {
    $('sparkArea').setAttribute('d', `M 0,${h} L ${pts.join(' L ')} L ${w},${h} Z`);
  }
}

// ── Session Management ──
function saveChats() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, 30))); } catch (_) {}
}
function loadChats() {
  try { chats = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]'); } catch (_) { chats = []; }
  if (!Array.isArray(chats) || chats.length === 0) createChat(false);
  else { activeId = chats[0].id; renderChatList(); renderMessages(); }
}
function getActiveChat() { return chats.find(c => c.id === activeId) || chats[0]; }

function createChat(resetGpu = true) {
  if (generating) return;
  const c = { id: 'c_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6), title: 'New Conversation', system: $('sysPrompt').value, messages: [] };
  chats.unshift(c);
  activeId = c.id;
  saveChats();
  renderChatList();
  renderMessages();
  if (resetGpu) fetch('/api/reset', { method: 'POST' }).catch(() => {});
  $('input').focus();
}

function renderChatList() {
  $('chatCount').textContent = chats.length;
  const box = $('chatList');
  box.innerHTML = '';
  for (const c of chats) {
    const el = document.createElement('div');
    el.className = 'chat-item' + (c.id === activeId ? ' active' : '');
    el.innerHTML = `<span class="title">${escHtml(c.title)}</span><button class="del" title="Delete">&times;</button>`;
    el.onclick = e => {
      if (e.target.classList.contains('del')) {
        e.stopPropagation();
        if (generating) return;
        chats = chats.filter(x => x.id !== c.id);
        if (chats.length === 0) createChat(true);
        else { activeId = chats[0].id; saveChats(); renderChatList(); renderMessages(); }
        return;
      }
      if (generating) return;
      activeId = c.id;
      $('sysPrompt').value = c.system || '';
      renderChatList();
      renderMessages();
    };
    box.appendChild(el);
  }
}

function renderMessages() {
  const feed = $('feed');
  const chat = getActiveChat();
  feed.innerHTML = '';
  if (!chat || chat.messages.length === 0) {
    const mName = engineInfo.model || 'Mistral-7B-Instruct-v0.2 Heretic';
    const ctx = (engineInfo.seq_len || 4096).toLocaleString();
    const div = document.createElement('div');
    div.className = 'empty';
    div.innerHTML = `
      <div class="hero-badge">&#9889; BARE-METAL GCN3 &bull; 1 DOORBELL / TOKEN &bull; ${ctx} CTX</div>
      <h2>${escHtml(mName)}</h2>
      <p>Executing directly on your <strong>AMD Radeon RX 470 8 GB</strong> over Thunderbolt 3 — native lossless <code>Q4_K</code> &amp; <code>Q8_0</code> GCN3 shaders, GPU-resident KV cache with instant multi-turn prefix reuse, and zero macOS GPU driver.</p>
      <div class="chips">${STARTERS.map((s, idx) => `<button class="chip" data-idx="${idx}"><div class="c-t">${escHtml(s.t)}</div><div class="c-s">${escHtml(s.s)}</div></button>`).join('')}</div>
    `;
    div.querySelectorAll('.chip').forEach(btn => {
      btn.onclick = () => { $('input').value = STARTERS[Number(btn.dataset.idx)].p; sendPrompt(); };
    });
    feed.appendChild(div);
    return;
  }
  chat.messages.forEach((m, idx) => appendMessageDOM(m, idx));
  scrollBottom(true);
}

function appendMessageDOM(m, idx) {
  const feed = $('feed');
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + (m.role === 'user' ? 'user' : 'gpu');
  if (m.role === 'user') {
    wrap.innerHTML = `<div class="msg-head"><span class="role">You</span></div><div class="bubble"></div>`;
    wrap.querySelector('.bubble').textContent = m.content;
  } else {
    wrap.innerHTML = `
      <div class="msg-head"><span class="role">RX 470 8GB &bull; ${escHtml(engineInfo.model || 'GPU')}</span></div>
      <div class="bubble md">${renderMarkdown(m.content)}</div>
      <div class="msg-foot">
        <span class="meta">${escHtml(m.meta || '')}</span>
        <button class="act-btn copy-msg">Copy</button>
        ${idx === getActiveChat().messages.length - 1 ? '<button class="act-btn regen-msg">Regenerate</button>' : ''}
      </div>
    `;
    wrap.querySelector('.copy-msg').onclick = () => navigator.clipboard.writeText(m.content || '');
    const rg = wrap.querySelector('.regen-msg');
    if (rg) rg.onclick = () => regenerateLast();
  }
  feed.appendChild(wrap);
  return wrap;
}

$('feed').addEventListener('click', e => {
  if (e.target.classList.contains('code-copy')) {
    const pre = document.getElementById(e.target.dataset.copy);
    if (pre) {
      navigator.clipboard.writeText(pre.textContent);
      e.target.textContent = 'Copied!';
      setTimeout(() => e.target.textContent = 'Copy', 1200);
    }
  }
});

function scrollBottom(force = false) {
  const m = $('messages');
  if (force || !userScrolledUp) m.scrollTop = m.scrollHeight;
}
$('messages').addEventListener('scroll', () => {
  const m = $('messages');
  userScrolledUp = (m.scrollHeight - m.scrollTop - m.clientHeight) > 80;
});

// ── Live GPU Telemetry ──
function applyStatus(s) {
  engineInfo = s;
  $('modelTitle').textContent = s.model || 'RX 470 Engine';
  $('modelSub').textContent = `RX 470 8GB • ${s.layers || 32}L • dim=${s.dim || 4096} • vocab=${(s.vocab || 32000).toLocaleString()} • ${s.vram_base || ''}`;
  $('gpuState').textContent = s.busy ? 'RX 470 • Computing' : 'RX 470 • Ready';
  $('gpuPill').className = 'pill ' + (s.busy ? 'busy' : 'live');
  $('hwGrbm').textContent = s.grbm || '—';
  $('hwFault').textContent = s.vm_fault || '—';
  if (s.temp_c !== undefined) $('tempVal').textContent = `${s.temp_c}°C`;

  const vramGb = (s.vram_total_mb || s.vram_mb || 0) / 1024;
  $('vramLbl').textContent = `${vramGb.toFixed(2)} / 8.00 GiB`;
  $('vramBar').style.width = `${Math.min(100, (vramGb / 8.0) * 100).toFixed(1)}%`;

  const kvUsed = s.kv_used || 0, kvMax = s.kv_max || s.seq_len || 4096;
  $('kvLbl').textContent = `${kvUsed.toLocaleString()} / ${kvMax.toLocaleString()} tok`;
  $('kvBar').style.width = `${Math.min(100, (kvUsed / kvMax) * 100).toFixed(1)}%`;

  if (s.total_gemvs !== undefined) $('gemvPill').textContent = `${s.total_gemvs.toLocaleString()} GEMVs`;
  if (s.total_gflops !== undefined) $('gflopsPill').textContent = `${Number(s.total_gflops).toFixed(1)} GFLOPs`;
  $('thinkWrap').style.display = s.engine === 'qwen3' ? '' : 'none';
  if (s.engine === 'mistral7b' || s.engine === 'llama31') $('input').placeholder = `Message ${s.model} running bare-metal on your RX 470 8GB…`;
}

async function refreshStatus() {
  try {
    const s = await (await fetch('/api/status')).json();
    applyStatus(s);
  } catch (_) {
    $('gpuState').textContent = 'Disconnected';
    $('gpuPill').className = 'pill';
  }
}

// ── Streaming Generation ──
async function stopGeneration() {
  try { await fetch('/api/stop', { method: 'POST' }); } catch (_) {}
  if (currentAbort) currentAbort.abort();
}

async function regenerateLast() {
  if (generating) return;
  const chat = getActiveChat();
  if (!chat || chat.messages.length === 0) return;
  if (chat.messages[chat.messages.length - 1].role === 'assistant') chat.messages.pop();
  if (chat.messages.length === 0) return;
  saveChats();
  renderMessages();
  await runGeneration(chat);
}

async function sendPrompt() {
  const txt = $('input').value.trim();
  if (!txt || generating) return;
  const chat = getActiveChat();
  if (chat.messages.length === 0) {
    chat.title = txt.length > 42 ? txt.slice(0, 42) + '…' : txt;
    $('feed').innerHTML = '';
  }
  chat.system = $('sysPrompt').value.trim();
  chat.messages.push({ role: 'user', content: txt });
  $('input').value = '';
  $('input').style.height = 'auto';
  saveChats();
  renderChatList();
  appendMessageDOM({ role: 'user', content: txt }, chat.messages.length - 1);
  userScrolledUp = false;
  scrollBottom(true);
  await runGeneration(chat);
}

async function runGeneration(chat) {
  generating = true;
  sparkPoints = [];
  $('sendBtn').textContent = 'Stop';
  $('sendBtn').classList.add('stop');
  $('gpuState').textContent = 'RX 470 • Computing';
  $('gpuPill').className = 'pill busy';

  const wrap = document.createElement('div');
  wrap.className = 'msg gpu';
  wrap.innerHTML = `
    <div class="msg-head"><span class="role">RX 470 8GB &bull; ${escHtml(engineInfo.model || 'GPU')}</span></div>
    <div class="bubble md"><span class="gen-body"></span><span class="caret"></span></div>
    <div class="msg-foot"><span class="meta">Prefilling prompt on RX 470…</span></div>
  `;
  $('feed').appendChild(wrap);
  scrollBottom(true);

  const bodyEl = wrap.querySelector('.gen-body');
  const caretEl = wrap.querySelector('.caret');
  const metaEl = wrap.querySelector('.meta');
  let generated = '', finalMeta = '';
  currentAbort = new AbortController();

  const payloadMsgs = [];
  if (chat.system) payloadMsgs.push({ role: 'system', content: chat.system });
  for (const m of chat.messages) payloadMsgs.push({ role: m.role, content: m.content });

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: currentAbort.signal,
      body: JSON.stringify({
        prompt: chat.messages[chat.messages.length - 1]?.content || '',
        messages: payloadMsgs,
        max_tokens: Number($('maxTok').value),
        temperature: Number($('temp').value),
        top_p: Number($('topP').value),
        top_k: Number($('topK').value),
        repeat_penalty: Number($('repPen').value),
        thinking: $('thinkMode').checked,
      }),
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let lastRender = 0;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        const line = part.split('\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === 'prompt_done') {
          const hit = ev.cached_tokens > 0 ? ` (⚡ ${ev.cached_tokens} KV cached, ${ev.new_prefill} new)` : '';
          const ptps = ev.prefill_tok_s ? ` (${ev.prefill_tok_s.toFixed(1)} tok/s)` : '';
          metaEl.textContent = `Prefill ${ev.prompt_tokens} tok${hit} in ${ev.prefill_ms.toFixed(0)} ms${ptps} — streaming…`;
        } else if (ev.type === 'token') {
          generated += ev.text;
          const now = performance.now();
          if (now - lastRender > 35) {
            bodyEl.innerHTML = renderMarkdown(generated);
            lastRender = now;
            scrollBottom(false);
          }
          $('hwSpeed').textContent = `${ev.tok_s.toFixed(1)} tok/s`;
          if (ev.gb_s !== undefined) $('hwBw').textContent = `${ev.gb_s.toFixed(1)} GB/s`;
          updateSparkline(ev.tok_s);
          metaEl.textContent = `${ev.tok_s.toFixed(1)} tok/s` + (ev.gb_s ? ` • ${ev.gb_s.toFixed(1)} GB/s GDDR5` : '') + ` • ${ev.gemvs.toLocaleString()} GEMVs`;
        } else if (ev.type === 'done') {
          bodyEl.innerHTML = renderMarkdown(generated);
          $('hwSpeed').textContent = `${ev.tok_s.toFixed(1)} tok/s`;
          if (ev.gb_s !== undefined) $('hwBw').textContent = `${ev.gb_s.toFixed(1)} GB/s`;
          $('hwGrbm').textContent = ev.grbm;
          $('hwFault').textContent = ev.vm_fault;
          if (ev.temp_c !== undefined) $('tempVal').textContent = `${ev.temp_c}°C`;
          if (ev.kv_used !== undefined) {
            const kvMax = ev.kv_max || engineInfo.seq_len || 4096;
            $('kvLbl').textContent = `${ev.kv_used.toLocaleString()} / ${kvMax.toLocaleString()} tok`;
            $('kvBar').style.width = `${Math.min(100, (ev.kv_used / kvMax) * 100).toFixed(1)}%`;
          }
          $('gemvPill').textContent = `${ev.total_gemvs.toLocaleString()} GEMVs`;
          $('gflopsPill').textContent = `${Number(ev.total_gflops).toFixed(1)} GFLOPs`;
          const hit = ev.cached_tokens > 0 ? ` • ⚡${ev.cached_tokens} cached` : '';
          const bw = ev.gb_s ? ` • ${ev.gb_s.toFixed(1)} GB/s` : '';
          const temp = ev.temp_c ? ` • ${ev.temp_c}°C` : '';
          finalMeta = `${ev.tok_s.toFixed(1)} tok/s${bw} • ${ev.tokens} tok in ${ev.gen_s.toFixed(2)}s${hit}${temp}` + (ev.stopped ? ' (stopped)' : '');
          metaEl.textContent = finalMeta;
        } else if (ev.type === 'error') {
          metaEl.textContent = 'Error: ' + ev.message;
        }
      }
    }
  } catch (err) {
    bodyEl.innerHTML = renderMarkdown(generated);
    finalMeta = err.name === 'AbortError' ? (metaEl.textContent + ' (stopped)') : ('Stream error: ' + err.message);
    metaEl.textContent = finalMeta;
  } finally {
    caretEl.remove();
    if (generated) {
      chat.messages.push({ role: 'assistant', content: generated, meta: finalMeta });
      saveChats();
      renderMessages();
    }
    generating = false;
    currentAbort = null;
    $('sendBtn').textContent = 'Send';
    $('sendBtn').classList.remove('stop');
    refreshStatus();
    $('input').focus();
  }
}

// ── UI Wiring ──
$('temp').oninput = () => $('tempNum').textContent = Number($('temp').value).toFixed(2);
$('topP').oninput = () => $('topPNum').textContent = Number($('topP').value).toFixed(2);
$('topK').oninput = () => $('topKNum').textContent = $('topK').value;
$('repPen').oninput = () => $('repNum').textContent = Number($('repPen').value).toFixed(2);
$('maxTok').oninput = () => $('maxTokNum').textContent = $('maxTok').value;
$('toggleSideBtn').onclick = () => $('shell').classList.toggle('sidebar-collapsed');
$('newChatBtn').onclick = () => createChat(true);
$('sendBtn').onclick = () => { if (generating) stopGeneration(); else sendPrompt(); };
$('exportBtn').onclick = () => {
  const chat = getActiveChat();
  if (!chat || !chat.messages.length) return;
  const md = `# ${chat.title}\n\n` + chat.messages.map(m => `## ${m.role === 'user' ? 'User' : (engineInfo.model || 'RX 470')}\n\n${m.content}\n`).join('\n---\n\n');
  const blob = new Blob([md], { type: 'text/markdown' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'vulcan-chat.md'; a.click();
};
document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    $('sysPrompt').value = btn.dataset.sys;
  };
});
$('input').addEventListener('input', () => {
  $('input').style.height = 'auto';
  $('input').style.height = Math.min($('input').scrollHeight, 180) + 'px';
});
$('input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!generating) sendPrompt(); }
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && generating) stopGeneration();
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); createChat(true); }
});

loadChats();
refreshStatus();
setInterval(() => { if (!generating) refreshStatus(); }, 5000);
$('input').focus();
</script>
</body>
</html>
"""


class LlamaSpTokenizer:
    """Exact SentencePiece BPE tokenizer loaded directly from GGUF metadata
    (tokenizer.ggml.tokens + tokenizer.ggml.scores) for Mistral-7B-Instruct-v0.2."""

    def __init__(self, gguf_path: Path):
        with open(gguf_path, "rb") as f:
            f.seek(8)
            _, n_kv = struct.unpack("<QQ", f.read(16))

            def r_str():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

            def skip_v(t):
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sz:
                    f.seek(sz[t], 1); return
                if t == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1); return
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sz:
                        f.seek(cnt * sz[et], 1); return
                    for _ in range(cnt):
                        skip_v(et)

            vocab, scores = None, None
            self.bos_id, self.eos_id = 1, 2
            for _ in range(n_kv):
                k = r_str()
                t = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.tokens":
                    _, cnt = struct.unpack("<IQ", f.read(12))
                    vocab = [r_str() for _ in range(cnt)]
                elif k == "tokenizer.ggml.scores":
                    _, cnt = struct.unpack("<IQ", f.read(12))
                    scores = list(struct.unpack(f"<{cnt}f", f.read(4 * cnt)))
                elif k == "tokenizer.ggml.bos_token_id":
                    self.bos_id = struct.unpack("<I", f.read(4))[0]
                elif k == "tokenizer.ggml.eos_token_id":
                    self.eos_id = struct.unpack("<I", f.read(4))[0]
                else:
                    skip_v(t)

        self.vocab = vocab
        self.scores = scores or [0.0] * len(vocab)
        self.tok2id = {s: i for i, s in enumerate(vocab)}
        self.byte2id = {}
        for b in range(256):
            key = f"<0x{b:02X}>"
            if key in self.tok2id:
                self.byte2id[b] = self.tok2id[key]

    def encode_text(self, text: str, add_prefix_space: bool = False) -> list[int]:
        if not text:
            return []
        s = (" " + text) if add_prefix_space else text
        s = s.replace(" ", "\u2581")
        # Initial symbol list: individual UTF-8 chars or <0xHH> byte fallbacks
        syms = []
        for ch in s:
            if ch in self.tok2id:
                syms.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    syms.append(f"<0x{b:02X}>")

        # Greedy highest-score adjacent merges (standard SentencePiece BPE)
        while len(syms) > 1:
            best_score = -1e30
            best_idx = -1
            best_merged = None
            for i in range(len(syms) - 1):
                cand = syms[i] + syms[i + 1]
                tid = self.tok2id.get(cand)
                if tid is not None:
                    sc = self.scores[tid]
                    if sc > best_score:
                        best_score = sc
                        best_idx = i
                        best_merged = cand
            if best_idx < 0:
                break
            syms[best_idx:best_idx + 2] = [best_merged]

        return [self.tok2id[sym] for sym in syms if sym in self.tok2id]

    def decode_piece_bytes(self, tid: int) -> bytes:
        piece = self.vocab[tid]
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            try:
                return bytes([int(piece[3:5], 16)])
            except ValueError:
                pass
        return piece.replace("\u2581", " ").encode("utf-8")

    def format_chat(self, messages: list[dict]) -> list[int]:
        """Official Mistral-7B-Instruct-v0.2 chat template from GGUF metadata:
        <s> [INST] {sys}\n\n{u0} [/INST] {a0}</s> [INST] {u1} [/INST]
        """
        sys_msg = ""
        loop_msgs = list(messages)
        if loop_msgs and loop_msgs[0].get("role") == "system":
            sys_msg = loop_msgs[0].get("content", "").strip()
            loop_msgs = loop_msgs[1:]

        ids = [self.bos_id]
        first_user = True
        for m in loop_msgs:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "user":
                if first_user and sys_msg:
                    chunk = f" [INST] {sys_msg}\n\n{content} [/INST]"
                else:
                    chunk = f" [INST] {content} [/INST]"
                first_user = False
                ids.extend(self.encode_text(chunk, add_prefix_space=False))
            elif role == "assistant":
                ids.extend(self.encode_text(" " + content, add_prefix_space=False))
                ids.append(self.eos_id)
        return ids


class QwenBpeTokenizer:
    def __init__(self, gguf_path: Path):
        with open(gguf_path, "rb") as f:
            f.seek(8)
            _, n_kv = struct.unpack("<QQ", f.read(16))

            def r_str():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

            def skip_v(t):
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sz:
                    f.seek(sz[t], 1); return
                if t == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1); return
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sz:
                        f.seek(cnt * sz[et], 1); return
                    for _ in range(cnt):
                        skip_v(et)

            vocab, merges = None, None
            for _ in range(n_kv):
                k = r_str(); t = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.tokens":
                    _, cnt = struct.unpack("<IQ", f.read(12))
                    vocab = [r_str() for _ in range(cnt)]
                elif k == "tokenizer.ggml.merges":
                    _, cnt = struct.unpack("<IQ", f.read(12))
                    merges = [r_str() for _ in range(cnt)]
                else:
                    skip_v(t)

        self.tok2id = {s: i for i, s in enumerate(vocab)}
        self.b2u = {}
        n = 0
        for b in range(256):
            if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
                self.b2u[b] = chr(b)
            else:
                self.b2u[b] = chr(256 + n); n += 1
        self.ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges)}

    def encode_text(self, text: str) -> list[int]:
        ids = []
        for chunk in re.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", text):
            word = [self.b2u[b] for b in chunk.encode("utf-8")]
            while len(word) > 1:
                best = None
                for i in range(len(word) - 1):
                    r = self.ranks.get((word[i], word[i + 1]))
                    if r is not None and (best is None or r < best[0]):
                        best = (r, i)
                if best is None:
                    break
                i = best[1]
                word = word[:i] + [word[i] + word[i + 1]] + word[i + 2:]
            for w in word:
                if w in self.tok2id:
                    ids.append(self.tok2id[w])
        return ids

    def format_chat(self, messages: list[dict], thinking: bool = False) -> list[int]:
        ids = []
        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                role_id = 8948  # 'system'
            elif role == "user":
                role_id = 872
            else:
                role_id = 77091
            ids += [151644, role_id, 198] + self.encode_text(m.get("content", "")) + [151645, 198]
        ids += [151644, 77091, 198]
        if not thinking:
            ids += [151667, 271, 151668, 271]
        return ids


class Llama3BpeTokenizer:
    """GPT-2 byte-level BPE tokenizer for Llama-3 / Llama-3.1 GGUF models."""

    PRE_RE = re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, gguf_path: Path):
        with open(gguf_path, "rb") as f:
            f.seek(8)
            _, n_kv = struct.unpack("<QQ", f.read(16))

            def r_str():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

            def skip_v(t):
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sz:
                    f.seek(sz[t], 1); return
                if t == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1); return
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sz:
                        f.seek(cnt * sz[et], 1); return
                    for _ in range(cnt):
                        skip_v(et)

            vocab, merges = None, None
            self.bos_id, self.eos_id = 128000, 128009
            for _ in range(n_kv):
                k = r_str(); t = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.tokens":
                    _, cnt = struct.unpack("<IQ", f.read(12))
                    vocab = [r_str() for _ in range(cnt)]
                elif k == "tokenizer.ggml.merges":
                    _, cnt = struct.unpack("<IQ", f.read(12))
                    merges = [r_str() for _ in range(cnt)]
                elif k == "tokenizer.ggml.bos_token_id":
                    self.bos_id = struct.unpack("<I", f.read(4))[0]
                elif k == "tokenizer.ggml.eos_token_id":
                    self.eos_id = struct.unpack("<I", f.read(4))[0]
                else:
                    skip_v(t)

        self.vocab = vocab
        self.tok2id = {s: i for i, s in enumerate(vocab)}
        self.b2u = {}
        self.u2b = {}
        n = 0
        for b in range(256):
            if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
                ch = chr(b)
            else:
                ch = chr(256 + n); n += 1
            self.b2u[b] = ch
            self.u2b[ch] = b
        self.ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges)}
        self.start_hdr = self.tok2id.get("<|start_header_id|>", 128006)
        self.end_hdr = self.tok2id.get("<|end_header_id|>", 128007)
        self.eot_id = self.tok2id.get("<|eot_id|>", 128009)
        self.nl2_id = self.tok2id.get("\u010a\u010a", 271)  # '\n\n'

    def encode_text(self, text: str) -> list[int]:
        ids = []
        for chunk in self.PRE_RE.findall(text):
            word = [self.b2u[b] for b in chunk.encode("utf-8")]
            while len(word) > 1:
                best = None
                for i in range(len(word) - 1):
                    r = self.ranks.get((word[i], word[i + 1]))
                    if r is not None and (best is None or r < best[0]):
                        best = (r, i)
                if best is None:
                    break
                i = best[1]
                word = word[:i] + [word[i] + word[i + 1]] + word[i + 2:]
            for w in word:
                tid = self.tok2id.get(w)
                if tid is not None:
                    ids.append(tid)
        return ids

    def decode_piece_bytes(self, tid: int) -> bytes:
        piece = self.vocab[tid]
        if piece.startswith("<|") and piece.endswith("|>"):
            return b""
        out = bytearray()
        for ch in piece:
            b = self.u2b.get(ch)
            if b is not None:
                out.append(b)
            else:
                out.extend(ch.encode("utf-8"))
        return bytes(out)

    def format_chat(self, messages: list[dict]) -> list[int]:
        ids = [self.bos_id]
        loop_msgs = list(messages)
        if loop_msgs and loop_msgs[0].get("role") == "system":
            sys_txt = loop_msgs[0].get("content", "").strip()
            loop_msgs = loop_msgs[1:]
            if sys_txt:
                ids += [self.start_hdr] + self.encode_text("system") + [self.end_hdr, self.nl2_id]
                ids += self.encode_text(sys_txt) + [self.eot_id]
        for m in loop_msgs:
            role = m.get("role", "user")
            content = m.get("content", "").strip()
            ids += [self.start_hdr] + self.encode_text(role) + [self.end_hdr, self.nl2_id]
            ids += self.encode_text(content) + [self.eot_id]
        ids += [self.start_hdr] + self.encode_text("assistant") + [self.end_hdr, self.nl2_id]
        return ids


class GpuEngine:
    def __init__(self, engine: str, model_path: Path, tok_path: Path):
        self.engine = engine
        self.model_path = model_path
        self.tok_path = tok_path
        self.llama3_tok = Llama3BpeTokenizer(model_path) if engine == "llama31" else None
        self.mistral_tok = LlamaSpTokenizer(model_path) if engine == "mistral7b" else None
        self.qwen_tok = QwenBpeTokenizer(model_path) if engine == "qwen3" else None
        self.lock = threading.Lock()
        self.busy = False
        self.proc = None
        self.info = {}
        self.start()

    def start(self):
        if self.engine in ("llama31", "mistral7b"):
            cmd = [str(MISTRAL_BIN), "--serve", str(self.model_path)]
        elif self.engine == "qwen3":
            cmd = [str(QWEN_BIN), "--serve", str(self.model_path)]
        else:
            cmd = [str(LLAMA_BIN), "--serve", str(self.model_path), str(self.tok_path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{cmd[0]} exited before ready")
        msg = json.loads(line)
        if msg.get("type") != "ready":
            raise RuntimeError(f"Unexpected ready payload: {msg}")
        self.info = {**msg, "engine": self.engine, "total_gemvs": 0, "total_gflops": 0.0, "kv_used": 0}

    def status(self):
        if self.busy:
            return {**self.info, "busy": True}
        with self.lock:
            self.proc.stdin.write("PING\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if line:
                st = json.loads(line)
                self.info.update({k: v for k, v in st.items() if k != "type"})
        return {**self.info, "busy": False}

    def reset_kv(self):
        if self.engine not in ("llama31", "mistral7b") or self.busy:
            return
        with self.lock:
            self.proc.stdin.write("RESET\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
            self.info["kv_used"] = 0

    def stop_active(self):
        if self.busy and self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
            except Exception:
                pass

    def generate_stream(self, req: dict):
        max_tokens = max(1, min(2048, int(req.get("max_tokens", 512))))
        temperature = max(0.0, min(2.0, float(req.get("temperature", 0.6))))
        top_p = max(0.05, min(1.0, float(req.get("top_p", 0.9))))
        top_k = max(0, min(200, int(req.get("top_k", 40))))
        repeat_penalty = max(1.0, min(2.0, float(req.get("repeat_penalty", 1.1))))
        seed = int(req.get("seed", int(time.time_ns() & 0xFFFFFFFFFFFFFFFF)))

        utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
        first_token = True

        if self.engine == "llama31":
            msgs = req.get("messages") or [{"role": "user", "content": str(req.get("prompt", ""))}]
            ids = self.llama3_tok.format_chat(msgs)
            if len(ids) > 7500:
                ids = [self.llama3_tok.bos_id] + ids[-7499:]
            cmd = f"GEN_IDS {max_tokens} {temperature:.4f} {top_p:.4f} {top_k} {repeat_penalty:.4f} {seed} {','.join(map(str, ids))}\n"
        elif self.engine == "mistral7b":
            msgs = req.get("messages") or [{"role": "user", "content": str(req.get("prompt", ""))}]
            ids = self.mistral_tok.format_chat(msgs)
            if len(ids) > 7500:
                ids = [self.mistral_tok.bos_id] + ids[-7499:]
            cmd = f"GEN_IDS {max_tokens} {temperature:.4f} {top_p:.4f} {top_k} {repeat_penalty:.4f} {seed} {','.join(map(str, ids))}\n"
        elif self.engine == "qwen3":
            msgs = req.get("messages") or [{"role": "user", "content": str(req.get("prompt", ""))}]
            thinking = bool(req.get("thinking", False))
            ids = self.qwen_tok.format_chat(msgs, thinking=thinking)
            if len(ids) > 850:
                ids = ids[-850:]
            cmd = f"GEN_IDS {min(max_tokens, 600)} {temperature:.4f} {top_p:.4f} {seed} {','.join(map(str, ids))}\n"
        else:
            prompt = str(req.get("prompt", ""))
            hex_prompt = prompt.encode("utf-8").hex() if prompt else "-"
            cmd = f"GEN {min(max_tokens, 240)} {temperature:.4f} {top_p:.4f} {seed} {hex_prompt}\n"

        with self.lock:
            self.busy = True
            try:
                self.proc.stdin.write(cmd)
                self.proc.stdin.flush()
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        yield {"type": "error", "message": "RX 470 engine closed"}
                        break
                    ev = json.loads(line)
                    if ev.get("type") == "token" and self.engine in ("llama31", "mistral7b"):
                        tok_obj = self.llama3_tok if self.engine == "llama31" else self.mistral_tok
                        raw_b = tok_obj.decode_piece_bytes(int(ev["id"]))
                        txt = utf8_dec.decode(raw_b, final=False)
                        if first_token and self.engine == "mistral7b":
                            txt = txt.lstrip(" ")
                        first_token = False
                        ev["text"] = txt
                    if ev.get("type") == "done":
                        rem = utf8_dec.decode(b"", final=True)
                        if rem:
                            yield {"type": "token", "id": -1, "text": rem, "pos": ev.get("kv_used", 0), "tok_s": ev.get("tok_s", 0), "gb_s": ev.get("gb_s", 0), "gemvs": ev.get("gemvs", 0), "gflops": ev.get("gflops", 0)}
                        for k in ("grbm", "grbm2", "vm_fault", "temp_c", "kv_used", "kv_max", "total_gemvs", "total_gflops"):
                            if k in ev:
                                self.info[k] = ev[k]
                        yield ev
                        break
                    yield ev
            finally:
                self.busy = False

    def shutdown(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.terminate()


class ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _normalize_openai_messages(messages):
    out = []
    for m in messages or []:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
                elif isinstance(p, str):
                    parts.append(p)
            content = "".join(parts)
        out.append({"role": role, "content": str(content)})
    return out


def make_handler(engine: GpuEngine):
    created_ts = int(time.time())

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _cors_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _model_id(self) -> str:
            return str(engine.info.get("model") or engine.model_path.stem)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._json(200, engine.status())
            elif path == "/v1/models":
                st = engine.status()
                mid = self._model_id()
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": mid,
                        "object": "model",
                        "created": created_ts,
                        "owned_by": "vulcan-rx470",
                        "vulcan": {
                            "engine": engine.engine,
                            "layers": st.get("layers"),
                            "dim": st.get("dim"),
                            "seq_len": st.get("seq_len"),
                            "vram_mb": st.get("vram_mb"),
                            "temp_c": st.get("temp_c"),
                        },
                    }],
                })
            else:
                self._json(404, {"error": {"message": f"not found: {path}", "type": "invalid_request_error"}})

        def _handle_openai_chat(self, req: dict):
            msgs = _normalize_openai_messages(req.get("messages"))
            if not msgs:
                self._json(400, {"error": {"message": "messages array is required", "type": "invalid_request_error"}})
                return

            max_tok = req.get("max_completion_tokens") or req.get("max_tokens") or 512
            stream = bool(req.get("stream", False))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
            stop_raw = req.get("stop")
            stops = [stop_raw] if isinstance(stop_raw, str) else ([s for s in stop_raw if isinstance(s, str) and s] if isinstance(stop_raw, list) else [])

            gen_req = {
                "messages": msgs,
                "prompt": msgs[-1]["content"],
                "max_tokens": max_tok,
                "temperature": req.get("temperature", 0.6),
                "top_p": req.get("top_p", 0.9),
                "top_k": req.get("top_k", 40),
                "repeat_penalty": req.get("repeat_penalty", 1.1),
                "thinking": req.get("thinking", False),
            }
            if req.get("seed") is not None:
                gen_req["seed"] = req["seed"]

            cmpl_id = f"chatcmpl-vulcan-{int(time.time() * 1000)}"
            model_id = str(req.get("model") or self._model_id())
            now_ts = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._cors_headers()
                self.end_headers()
                self.close_connection = True

                def send_chunk(obj: dict):
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                prompt_tokens = 0
                completion_tokens = 0
                accum = ""
                sent_role = False
                finish_reason = "stop"
                try:
                    for ev in engine.generate_stream(gen_req):
                        etype = ev.get("type")
                        if etype == "prompt_done":
                            prompt_tokens = int(ev.get("prompt_tokens", 0))
                        elif etype == "token":
                            txt = ev.get("text", "")
                            completion_tokens += 1
                            accum += txt
                            hit_stop = None
                            for s in stops:
                                idx = accum.find(s)
                                if idx != -1:
                                    hit_stop = s
                                    break
                            if hit_stop is not None:
                                engine.stop_active()
                                finish_reason = "stop"
                                break
                            if txt:
                                delta = {"content": txt}
                                if not sent_role:
                                    delta = {"role": "assistant", "content": txt}
                                    sent_role = True
                                send_chunk({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": now_ts,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                })
                        elif etype == "done":
                            if ev.get("tokens", 0) >= int(max_tok) and not ev.get("stopped"):
                                finish_reason = "length"
                            send_chunk({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": now_ts,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            })
                            if include_usage:
                                send_chunk({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": now_ts,
                                    "model": model_id,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens,
                                    },
                                })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    engine.stop_active()
                return

            # Non-streaming OpenAI response
            prompt_tokens = 0
            prefill_tok_s = 0.0
            prefill_ms = 0.0
            completion_tokens = 0
            parts = []
            done_ev = {}
            finish_reason = "stop"
            for ev in engine.generate_stream(gen_req):
                etype = ev.get("type")
                if etype == "prompt_done":
                    prompt_tokens = int(ev.get("prompt_tokens", 0))
                    prefill_tok_s = float(ev.get("prefill_tok_s", 0.0))
                    prefill_ms = float(ev.get("prefill_ms", 0.0))
                elif etype == "token":
                    parts.append(ev.get("text", ""))
                    completion_tokens += 1
                    if stops:
                        joined = "".join(parts)
                        for s in stops:
                            idx = joined.find(s)
                            if idx != -1:
                                parts = [joined[:idx]]
                                engine.stop_active()
                                break
                elif etype == "done":
                    done_ev = ev
                    if ev.get("tokens", 0) >= int(max_tok) and not ev.get("stopped"):
                        finish_reason = "length"
                elif etype == "error":
                    self._json(500, {"error": {"message": ev.get("message", "engine error"), "type": "server_error"}})
                    return

            self._json(200, {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": now_ts,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(parts)},
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "vulcan_stats": {
                    "decode_tok_s": done_ev.get("tok_s", 0.0),
                    "prefill_tok_s": prefill_tok_s,
                    "prefill_ms": prefill_ms,
                    "gddr5_gb_s": done_ev.get("gb_s", 0.0),
                    "temp_c": done_ev.get("temp_c"),
                    "kv_used": done_ev.get("kv_used"),
                    "vm_fault": done_ev.get("vm_fault"),
                },
            })

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/stop":
                engine.stop_active()
                self._json(200, {"ok": True})
                return
            if path == "/api/reset":
                engine.reset_kv()
                self._json(200, {"ok": True})
                return
            if path not in ("/api/generate", "/v1/chat/completions"):
                self._json(404, {"error": {"message": f"not found: {path}", "type": "invalid_request_error"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._json(400, {"error": {"message": f"bad json: {e}", "type": "invalid_request_error"}})
                return

            if path == "/v1/chat/completions":
                self._handle_openai_chat(req)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
            self.close_connection = True

            try:
                for ev in engine.generate_stream(req):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                engine.stop_active()

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Vulcan Studio — RX 470 8GB Bare-Metal Live Chat UI & OpenAI API")
    ap.add_argument("--engine", choices=["llama31", "mistral7b", "qwen3", "stories15m"], default="llama31")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_STORIES_TOK)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    defaults = {"llama31": DEFAULT_LLAMA31, "mistral7b": DEFAULT_MISTRAL, "qwen3": DEFAULT_QWEN, "stories15m": DEFAULT_STORIES}
    model = args.model or defaults[args.engine]
    if not model.exists():
        hints = {
            "llama31": (
                "Supported quants: Q4_K_M, Q4_0, Q6_K (requires 8 GB VRAM card).\n"
                "  Example (abliterated Heretic build tested in Vulcan benchmarks):\n"
                "    hf download mradermacher/gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy-GGUF \\\n"
                "      gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy.Q4_K_M.gguf --local-dir amd-bridge/models\n"
                "  Or pass any standard Llama-3.1-8B Q4_K_M GGUF via:\n"
                "    python3 amd-bridge/tools/vulcan-chat.py --engine llama31 --model /path/to/model.Q4_K_M.gguf --open"
            ),
            "mistral7b": (
                "Supported quants: Q4_K_M, Q4_0, Q6_K (requires 8 GB VRAM card).\n"
                "  Pass any Mistral-7B-Instruct-v0.2 Q4_K_M GGUF via:\n"
                "    python3 amd-bridge/tools/vulcan-chat.py --engine mistral7b --model /path/to/model.Q4_K_M.gguf --open"
            ),
            "qwen3": (
                "Supported quants: Q4_0 or Q4_1 ONLY (NOT Q4_K_M! Fits on 4 GB and 8 GB cards).\n"
                "  Example:\n"
                "    python3 amd-bridge/tools/vulcan-chat.py --engine qwen3 --model /path/to/Qwen3-4B-Q4_0.gguf --open"
            ),
            "stories15m": (
                "Needs llama2.c stories15M.bin + tokenizer.bin in amd-bridge/models/.\n"
                "  See docs/SETUP.md Section 5 for download commands."
            ),
        }
        print(f"ERROR: Model file not found: {model}\n", file=sys.stderr)
        print(f"Models are not bundled in git. For --engine {args.engine}:", file=sys.stderr)
        print(f"  {hints[args.engine]}\n", file=sys.stderr)
        print("See docs/SETUP.md Section 5 for full model download commands.", file=sys.stderr)
        sys.exit(1)
    if args.engine == "stories15m" and not args.tokenizer.exists():
        print(f"ERROR: Tokenizer file not found: {args.tokenizer}", file=sys.stderr)
        print("Download tokenizer.bin into amd-bridge/models/ or pass --tokenizer /path/to/tokenizer.bin", file=sys.stderr)
        sys.exit(1)
    engine = GpuEngine(args.engine, model, args.tokenizer)
    url = f"http://{args.host}:{args.port}"
    print(f"\nVulcan Studio ({args.engine}: {model.name}) ready at {url}", flush=True)
    print(f"  OpenAI API:   {url}/v1  (GET /v1/models, POST /v1/chat/completions)", flush=True)
    print(f"  VRAM weights: {engine.info['vram_mb']:.1f} MiB @ {engine.info['vram_base']}", flush=True)

    server = ThreadingServer((args.host, args.port), make_handler(engine))
    signal.signal(signal.SIGINT, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    if args.open:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        engine.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
