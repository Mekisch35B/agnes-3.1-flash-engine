#pragma once

namespace agnes {

inline constexpr const char* kWebUiHtml = R"AGNESHTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Agnes 3.1 Flash — Engine Console</title>
<style>
  :root {
    --bg: #070a12;
    --bg-glow: #0d1728;
    --panel: rgba(16, 22, 36, 0.86);
    --panel-solid: #111726;
    --panel2: #171f33;
    --panel3: #1d2740;
    --border: rgba(120, 145, 190, 0.18);
    --border-strong: rgba(120, 155, 220, 0.34);
    --text: #eaf1fb;
    --muted: #8fa0bd;
    --faint: #66758f;
    --accent: #6aa7ff;
    --accent-strong: #4b8dff;
    --accent2: #4ade80;
    --warn: #fbbf24;
    --danger: #f87171;
    --violet: #a78bfa;
    --think: rgba(26, 36, 60, 0.72);
    --radius: 14px;
    --radius-sm: 9px;
    --shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    font-family: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
    color: var(--text);
    background:
      radial-gradient(1100px 520px at 12% -10%, rgba(73, 130, 255, 0.16), transparent 60%),
      radial-gradient(900px 520px at 100% 0%, rgba(167, 139, 250, 0.10), transparent 55%),
      var(--bg);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  ::selection { background: rgba(106, 167, 255, 0.35); }
  ::-webkit-scrollbar { width: 9px; height: 9px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(120, 145, 190, 0.24); border-radius: 99px; border: 2px solid transparent; background-clip: padding-box; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(120, 145, 190, 0.42); background-clip: padding-box; border: 2px solid transparent; }

  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 11px 18px;
    background: rgba(10, 14, 24, 0.75);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
    z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 11px; min-width: 0; }
  .logo {
    width: 30px; height: 30px; border-radius: 9px; flex: none;
    background: linear-gradient(135deg, #5b9dff, #8b7cf6 55%, #4ade80);
    display: grid; place-items: center;
    font-weight: 800; color: #06101f; font-size: 15px;
    box-shadow: 0 4px 14px rgba(91, 157, 255, 0.35);
  }
  .brand-text { display: flex; flex-direction: column; line-height: 1.2; min-width: 0; }
  .brand-title { font-weight: 650; font-size: 14px; letter-spacing: 0.01em; white-space: nowrap; }
  .brand-sub { font-size: 10.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .status-wrap { display: flex; align-items: center; gap: 6px; margin-left: 4px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent2); box-shadow: 0 0 0 3px rgba(74, 222, 128, 0.14); transition: all .25s; }
  .dot.off { background: var(--danger); box-shadow: 0 0 0 3px rgba(248, 113, 113, 0.14); }
  .badge { font-size: 10.5px; padding: 3px 9px; border-radius: 99px; background: rgba(23, 31, 51, 0.85); border: 1px solid var(--border); color: var(--muted); white-space: nowrap; }
  .header-actions { display: flex; gap: 7px; flex: none; }

  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 12px; font-family: inherit; cursor: pointer;
    transition: border-color .15s, background .15s, transform .05s;
  }
  button:hover { border-color: var(--border-strong); background: var(--panel3); }
  button:active { transform: translateY(1px); }
  button:disabled { opacity: 0.5; cursor: default; }
  button.primary {
    background: linear-gradient(135deg, #5b9dff, #4b8dff);
    color: #061021; border-color: transparent; font-weight: 650; padding: 0 18px;
    box-shadow: 0 4px 16px rgba(75, 141, 255, 0.28);
  }
  button.primary:hover { background: linear-gradient(135deg, #6fabff, #5a98ff); }
  button.danger { color: var(--danger); }

  /* Layout */
  .main { flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) 352px; min-height: 0; }
  @media (max-width: 1000px) { .main { grid-template-columns: minmax(0, 1fr); } .side { display: none; } }

  /* Chat */
  .chat-col { display: flex; flex-direction: column; min-height: 0; min-width: 0; }
  .messages {
    flex: 1; overflow-y: auto; padding: 26px 22px 10px;
    display: flex; flex-direction: column; gap: 16px; scroll-behavior: smooth;
  }
  .messages > * { width: 100%; max-width: 900px; margin-left: auto; margin-right: auto; }
  .empty-state {
    text-align: center; color: var(--muted); padding: 44px 16px; display: flex; flex-direction: column; align-items: center; gap: 10px;
  }
  .empty-state .big { font-size: 19px; font-weight: 600; color: var(--text); letter-spacing: 0.01em; }
  .empty-state .hint { font-size: 12.5px; max-width: 440px; line-height: 1.55; }
  .msg {
    padding: 13px 16px; border-radius: var(--radius); line-height: 1.62; font-size: 14px;
    white-space: pre-wrap; word-break: break-word;
    animation: rise .18s ease-out;
  }
  @keyframes rise { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: none; } }
  .msg.user {
    align-self: flex-end; margin-left: auto; width: fit-content; max-width: min(720px, 88%);
    background: linear-gradient(150deg, rgba(52, 105, 198, 0.55), rgba(45, 83, 158, 0.45));
    border: 1px solid rgba(110, 165, 255, 0.34);
    box-shadow: 0 6px 18px rgba(20, 50, 110, 0.18);
  }
  .msg.assistant {
    align-self: flex-start; margin-right: auto; width: 100%;
    background: var(--panel); border: 1px solid var(--border);
    box-shadow: var(--shadow); backdrop-filter: blur(8px);
  }
  .msg.assistant::before {
    content: ""; display: block; width: 28px; height: 3px; border-radius: 99px;
    background: linear-gradient(90deg, var(--accent), var(--violet)); margin-bottom: 10px; opacity: 0.9;
  }
  .msg p { margin: 0 0 9px; }
  .msg p:last-child { margin-bottom: 0; }
  .msg pre {
    background: #070b13; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 13px; overflow-x: auto; font-size: 12.5px; margin: 9px 0;
    font-family: var(--mono); line-height: 1.55; white-space: pre;
  }
  .msg code { font-family: var(--mono); font-size: 12.5px; background: rgba(106, 167, 255, 0.13); padding: 1px 5px; border-radius: 5px; }
  .msg pre code { background: none; padding: 0; font-size: inherit; }
  .msg ul { margin: 6px 0 10px; padding-left: 22px; }
  .msg li { margin: 3px 0; }
  .msg h1, .msg h2, .msg h3 { margin: 13px 0 7px; line-height: 1.3; font-weight: 650; }
  .msg h1 { font-size: 17px; } .msg h2 { font-size: 15.5px; } .msg h3 { font-size: 14.5px; color: #cfe0fb; }
  .msg a { color: var(--accent); }
  details.think {
    background: var(--think); border: 1px solid rgba(106, 167, 255, 0.18);
    border-radius: 10px; padding: 8px 11px; margin-bottom: 11px;
  }
  details.think summary {
    cursor: pointer; font-size: 11.5px; color: var(--accent); font-weight: 550;
    user-select: none; list-style: none; display: flex; align-items: center; gap: 6px;
  }
  details.think summary::-webkit-details-marker { display: none; }
  details.think summary::before { content: "▸"; font-size: 10px; transition: transform .15s; }
  details.think[open] summary::before { transform: rotate(90deg); }
  details.think .tbody { margin-top: 8px; font-size: 12.5px; color: var(--muted); white-space: pre-wrap; line-height: 1.6; max-height: 340px; overflow-y: auto; }
  .typing { display: inline-flex; gap: 4px; align-items: center; color: var(--muted); font-size: 13px; }
  .typing span { width: 5px; height: 5px; border-radius: 50%; background: var(--accent); opacity: .45; animation: pulse 1.1s infinite ease-in-out; }
  .typing span:nth-child(2) { animation-delay: .16s; }
  .typing span:nth-child(3) { animation-delay: .32s; }
  @keyframes pulse { 0%, 80%, 100% { opacity: .25; transform: scale(.85); } 40% { opacity: 1; transform: scale(1); } }

  /* Composer */
  .composer { padding: 10px 22px 18px; }
  .composer-box {
    max-width: 900px; margin: 0 auto;
    background: rgba(15, 21, 35, 0.92); border: 1px solid var(--border);
    border-radius: 16px; padding: 10px 12px 10px; box-shadow: 0 12px 34px rgba(0, 0, 0, 0.35);
    backdrop-filter: blur(12px);
  }
  .composer-box:focus-within { border-color: var(--border-strong); }
  .controls-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 11.5px; color: var(--muted); padding-bottom: 8px; }
  .pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 3px 7px;
    background: rgba(23, 31, 51, 0.7); border: 1px solid var(--border); border-radius: 8px;
  }
  .pill label { color: var(--muted); }
  select, input[type=number] {
    background: transparent; color: var(--text); border: none; font-size: 11.5px; font-family: inherit;
    padding: 1px 2px; outline: none;
  }
  select option { background: var(--panel-solid); }
  input[type=number] { width: 54px; -moz-appearance: textfield; }
  .tool-btn {
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; font-size: 11.5px;
    background: rgba(23, 31, 51, 0.7); border: 1px solid var(--border); border-radius: 8px; color: var(--muted); cursor: pointer;
  }
  .tool-btn:hover { color: var(--text); border-color: var(--border-strong); }
  .img-preview { font-size: 11px; color: var(--accent2); margin-left: auto; }
  .input-row { display: flex; gap: 9px; align-items: flex-end; }
  textarea {
    flex: 1; resize: none; background: transparent; color: var(--text); border: none; outline: none;
    padding: 7px 4px; font-size: 14.5px; font-family: inherit; line-height: 1.5;
    min-height: 40px; max-height: 190px;
  }
  textarea::placeholder { color: var(--faint); }
  #sendBtn { height: 40px; border-radius: 10px; }

  /* Telemetry sidebar */
  .side {
    border-left: 1px solid var(--border); background: rgba(10, 14, 24, 0.55);
    overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 12px 13px; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
  }
  .card h3 {
    margin: 0 0 10px 0; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.09em;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center; font-weight: 650;
  }
  .card h3 span { font-weight: 500; letter-spacing: 0; color: var(--faint); font-size: 10.5px; }
  .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; }
  .kpi { background: rgba(7, 10, 18, 0.65); border: 1px solid rgba(120, 145, 190, 0.10); border-radius: 10px; padding: 8px 4px 7px; text-align: center; }
  .kpi .v { font-size: 17px; font-weight: 650; color: var(--text); font-variant-numeric: tabular-nums; }
  .kpi .l { font-size: 9.5px; color: var(--muted); margin-top: 2px; letter-spacing: 0.03em; text-transform: uppercase; }
  .bar-row { margin-bottom: 8px; font-size: 11px; }
  .bar-row:last-child { margin-bottom: 0; }
  .bar-row .top { display: flex; justify-content: space-between; margin-bottom: 4px; color: var(--muted); }
  .bar { height: 6px; background: rgba(7, 10, 18, 0.7); border-radius: 99px; overflow: hidden; }
  .bar > div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #4b8dff, #6aa7ff); transition: width 0.3s ease; }
  .bar.ram > div { background: linear-gradient(90deg, #8b7cf6, #a78bfa); }
  .bar.hit > div { background: linear-gradient(90deg, #34c97b, #4ade80); }
  .bar.mtp > div { background: linear-gradient(90deg, #e0a51c, #fbbf24); }
  .btn-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 9px; }
  .btn-grid button { padding: 5px 4px; font-size: 11.5px; border-radius: 8px; }
  .heatmap { display: grid; grid-template-columns: repeat(8, 1fr); gap: 3px; margin-top: 6px; }
  .cell {
    height: 17px; border-radius: 4px; font-size: 8.5px; display: flex; align-items: center; justify-content: center;
    background: #1a2236; color: #c1cde3; border: 1px solid transparent; cursor: default;
    transition: transform .12s;
  }
  .cell:hover { transform: scale(1.12); z-index: 1; }
  .cell.shared { border-color: rgba(251, 191, 36, 0.75); }
  .kv { display: flex; justify-content: space-between; gap: 8px; font-size: 11.5px; margin: 4px 0; color: var(--muted); }
  .kv b { color: var(--text); font-weight: 550; font-variant-numeric: tabular-nums; text-align: right; }
  .note { font-size: 10px; color: var(--faint); margin-top: 7px; line-height: 1.45; }
  .modal-bg { position: fixed; inset: 0; background: rgba(3, 6, 12, 0.72); backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center; z-index: 50; padding: 16px; }
  .modal { background: var(--panel-solid); border: 1px solid var(--border-strong); border-radius: 16px; padding: 18px; width: min(680px, 94vw); max-height: 84vh; overflow-y: auto; box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5); }
  .modal pre { background: #070b13; padding: 11px; border-radius: 9px; font-size: 11.5px; overflow-x: auto; border: 1px solid var(--border); font-family: var(--mono); line-height: 1.5; white-space: pre-wrap; word-break: break-word; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">A</div>
    <div class="brand-text">
      <div class="brand-title">Agnes 3.1 Flash</div>
      <div class="brand-sub">Bare-metal inference console</div>
    </div>
    <div class="status-wrap"><span class="dot" id="statusDot" title="Server status"></span></div>
    <span class="badge">SM89 · Q4_G32 + Q8_0</span>
    <span class="badge" id="hdrModel">127.0.0.1:8080</span>
  </div>
  <div class="header-actions">
    <button onclick="openSnippets()">API Snippets</button>
    <button onclick="clearChat()">Clear Chat</button>
  </div>
</header>

<div class="main">
  <div class="chat-col">
    <div class="messages" id="messages">
      <div class="empty-state" id="emptyState">
        <div class="big">Ask Agnes anything</div>
        <div class="hint">Type a message below, attach an image, or open the telemetry panel to watch the MoE expert cache, VRAM and decode speed live.</div>
      </div>
    </div>
    <div class="composer">
      <div class="composer-box">
        <div class="controls-row">
          <span class="pill"><label for="effort">Effort</label>
            <select id="effort">
              <option value="xhigh" selected>xhigh</option>
              <option value="high">high</option>
              <option value="medium">medium</option>
              <option value="low">low</option>
              <option value="off">off</option>
            </select>
          </span>
          <span class="pill"><label for="temp">Temp</label><input type="number" id="temp" value="0.7" min="0" max="2" step="0.1"></span>
          <span class="pill"><label for="maxTok">Max tok</label><input type="number" id="maxTok" value="8192" min="16" max="8192" step="32"></span>
          <label class="tool-btn" for="imgFile">+ Image
            <input type="file" id="imgFile" accept="image/*" style="display:none" onchange="onImagePick(this)">
          </label>
          <span class="img-preview" id="imgInfo"></span>
        </div>
        <div class="input-row">
          <textarea id="prompt" placeholder="Send a message…  (Enter to send, Shift+Enter for a new line)" rows="1"></textarea>
          <button class="primary" id="sendBtn" onclick="send()">Send</button>
        </div>
      </div>
    </div>
  </div>

  <aside class="side">
    <div class="card">
      <h3>Performance <span id="ctxText">0 / 8192</span></h3>
      <div class="kpis">
        <div class="kpi"><div class="v" id="kTps">0.0</div><div class="l">tok/s</div></div>
        <div class="kpi"><div class="v" id="kTtft">0</div><div class="l">TTFT ms</div></div>
        <div class="kpi"><div class="v" id="kReqs">0</div><div class="l">requests</div></div>
      </div>
      <div class="bar-row" style="margin-top:10px;">
        <div class="top"><span>Context usage</span><span id="ctxPct">0%</span></div>
        <div class="bar"><div id="barCtx" style="width:0%"></div></div>
      </div>
    </div>

    <div class="card">
      <h3>Memory &amp; Storage</h3>
      <div class="bar-row">
        <div class="top"><span>GPU VRAM</span><span id="tVram">--</span></div>
        <div class="bar"><div id="barVram" style="width:0%"></div></div>
      </div>
      <div class="bar-row">
        <div class="top"><span>Host RAM</span><span id="tRam">--</span></div>
        <div class="bar ram"><div id="barRam" style="width:0%"></div></div>
      </div>
      <div class="kv"><span>N-Gram Reads</span><b id="tNgSsd">0</b></div>
      <div class="kv"><span>N-Gram RAM Hit</span><b id="tNgHit">0.0%</b></div>
      <div class="kv"><span>Expert SSD / RAM Reads</span><b id="tExpIO">0 / 0</b></div>
    </div>

    <div class="card">
      <h3>Expert Residency <span id="tResCap">0/0</span></h3>
      <div class="bar-row">
        <div class="top"><span>Cache Hit Rate</span><span id="tHit">0.0%</span></div>
        <div class="bar hit"><div id="barHit" style="width:0%"></div></div>
      </div>
      <div class="kv"><span>Evictions</span><b id="tEvict">0</b></div>
      <div class="kv"><span>Prefetches (hit/issued)</span><b id="tPref">0 / 0</b></div>
      <div class="kv"><span>PCIe Stall (recent / total)</span><b id="tStall">0.0 / 0.0 ms</b></div>
      <div class="kv"><span>Avg H2D Latency</span><b id="tH2d">0 µs</b></div>
      <div class="note">Hot experts by layer (yellow border = shared layers)</div>
      <div class="heatmap" id="heatmap"></div>
    </div>

    <div class="card">
      <h3>MTP Speculative <span id="tMtpState">off</span></h3>
      <div class="bar-row">
        <div class="top"><span>Acceptance Rate</span><span id="tMtpAcc">0.0%</span></div>
        <div class="bar mtp"><div id="barMtp" style="width:0%"></div></div>
      </div>
      <div class="btn-grid">
        <button onclick="setMtp('auto')">Auto</button>
        <button onclick="setMtp('on')">On</button>
        <button onclick="setMtp('off')">Off</button>
      </div>
    </div>

    <div class="card">
      <h3>Profile</h3>
      <div class="btn-grid">
        <button onclick="saveProfile()">Save</button>
        <button onclick="inspectProfile()">Inspect</button>
        <button class="danger" onclick="resetProfile()">Reset</button>
      </div>
    </div>
  </aside>
</div>

<div class="modal-bg" id="modalBg" onclick="if(event.target===this)this.style.display='none'">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong id="modalTitle">Info</strong>
      <button onclick="document.getElementById('modalBg').style.display='none'">Close</button>
    </div>
    <div id="modalBody"></div>
  </div>
</div>

<script>
let history = [];
let pendingImage = null;
const API_KEY = new URLSearchParams(location.search).get('api_key') || '';
const AUTH_HDR = API_KEY ? {'Authorization': 'Bearer ' + API_KEY} : {};
let busy = false;
let abortCtl = null;
const $ = id => document.getElementById(id);

function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

function renderMd(s) {
  if (!s) return '';
  const parts = s.split(/(```[\s\S]*?```)/g);
  return parts.map(p => {
    if (p.startsWith('```')) {
      let inner = p.slice(3, -3).replace(/^[a-zA-Z0-9_+-]*\n/, '');
      return '<pre><code>' + esc(inner) + '</code></pre>';
    }
    let h = esc(p);
    h = h.replace(/^### (.+)$/gm, '<h3>$1</h3>').replace(/^## (.+)$/gm, '<h2>$1</h2>').replace(/^# (.+)$/gm, '<h1>$1</h1>');
    h = h.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    h = h.replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>').replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<i>$2</i>');
    h = h.replace(/^\s*[-*] (.+)$/gm, '<li>$1</li>');
    h = h.replace(/(?:<li>.*<\/li>\n?)+/g, m => '<ul>' + m + '</ul>');
    return h;
  }).join('');
}

function growInput() {
  const t = $('prompt');
  t.style.height = 'auto';
  t.style.height = Math.min(190, Math.max(40, t.scrollHeight)) + 'px';
}

function onImagePick(inp) {
  const f = inp.files[0];
  if (!f) { pendingImage = null; $('imgInfo').textContent = ''; return; }
  const r = new FileReader();
  r.onload = () => { pendingImage = r.result; $('imgInfo').textContent = '📎 ' + f.name; };
  r.readAsDataURL(f);
}

function clearChat() {
  if (busy) { if (abortCtl) abortCtl.abort(); }
  history = []; pendingImage = null; busy = false;
  $('sendBtn').disabled = false; $('sendBtn').textContent = 'Send';
  $('imgInfo').textContent = ''; $('imgFile').value = '';
  $('messages').innerHTML = '<div class="empty-state" id="emptyState"><div class="big">Ask Agnes anything</div><div class="hint">Type a message below, attach an image, or open the telemetry panel to watch the MoE expert cache, VRAM and decode speed live.</div></div>';
}

$('prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
$('prompt').addEventListener('input', growInput);

async function send() {
  if (busy) return;
  const text = $('prompt').value.trim();
  if (!text && !pendingImage) return;
  busy = true; $('sendBtn').disabled = true; $('prompt').value = ''; growInput();
  const empty = $('emptyState'); if (empty) empty.remove();

  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = (pendingImage ? '[Image attached] ' : '') + text;
  $('messages').appendChild(uDiv);

  const content = pendingImage
    ? [{type:'text', text}, {type:'image_url', image_url:{url: pendingImage}}]
    : text;
  history.push({role:'user', content});
  pendingImage = null; $('imgInfo').textContent = ''; $('imgFile').value = '';

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  aDiv.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
  $('messages').appendChild(aDiv);
  scrollBottom();

  let fullThink = '', fullText = '', usage = null, finishReason = null;
  abortCtl = new AbortController();
  const t0 = performance.now();
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type':'application/json', ...AUTH_HDR},
      signal: abortCtl.signal,
      body: JSON.stringify({
        model: 'agnes-3.1-flash',
        messages: history,
        stream: true,
        temperature: parseFloat($('temp').value || '0.7'),
        max_tokens: parseInt($('maxTok').value || '8192', 10),
        chat_template_kwargs: { reasoning_effort: $('effort').value }
      })
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      let lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        const data = ln.slice(6).trim();
        if (data === '[DONE]') continue;
        try {
          const obj = JSON.parse(data);
          if (obj.usage && typeof obj.usage.tokens_per_sec === 'number') usage = obj.usage;
          if (obj.choices?.[0]?.finish_reason) finishReason = obj.choices[0].finish_reason;
          const d = obj.choices?.[0]?.delta || {};
          if (d.reasoning_content) fullThink += d.reasoning_content;
          if (d.content) fullText += d.content;
          let html = '';
          if (fullThink) html += `<details class="think" open><summary>Reasoning · ${fullThink.length} chars</summary><div class="tbody">${esc(fullThink)}</div></details>`;
          html += renderMd(fullText);
          aDiv.innerHTML = html || '<span class="typing"><span></span><span></span><span></span></span>';
          scrollBottom();
        } catch {}
      }
    }
    const secs = Math.max(0.001, (performance.now() - t0) / 1000);
    const meta = document.createElement('div');
    meta.className = 'note';
    meta.style.marginTop = '8px';
    if (usage) {
      meta.textContent = `${usage.tokens_per_sec.toFixed(1)} tok/s · ${usage.completion_tokens} tok · ${secs.toFixed(1)} s`;
    } else {
      const approxTok = Math.max(1, Math.round((fullThink.length + fullText.length) / 3.8));
      meta.textContent = `~${(approxTok / secs).toFixed(1)} tok/s · ${secs.toFixed(1)} s`;
    }
    aDiv.appendChild(meta);
    if (finishReason === 'length') {
      const cut = document.createElement('div');
      cut.className = 'note';
      cut.style.marginTop = '6px';
      cut.style.color = '#ffb454';
      cut.textContent = 'Reply stopped at the token limit and is incomplete. Raise Max tok or send "continue".';
      aDiv.appendChild(cut);
    }
    history.push({role:'assistant', content: fullText, reasoning_content: fullThink});
  } catch (e) {
    if (e && e.name === 'AbortError') {
      const meta = document.createElement('div'); meta.className = 'note'; meta.style.marginTop = '8px';
      meta.textContent = 'Stopped.';
      aDiv.appendChild(meta);
    } else {
      aDiv.textContent = 'Error: ' + e;
    }
  } finally {
    busy = false; $('sendBtn').disabled = false; abortCtl = null;
    $('prompt').focus();
  }
}

function scrollBottom() {
  const m = $('messages');
  m.scrollTop = m.scrollHeight;
}

function updateTelemetry(t) {
  $('statusDot').className = t.ready ? 'dot' : 'dot off';
  $('kTps').textContent = (t.tokens_per_sec || 0).toFixed(1);
  $('kTtft').textContent = Math.round(t.ttft_ms || 0);
  $('kReqs').textContent = t.total_requests || 0;
  $('ctxText').textContent = `${t.active_ctx || 0} / ${t.max_ctx || 8192}`;
  const ctxPct = Math.min(100, 100 * (t.active_ctx || 0) / Math.max(1, t.max_ctx || 1));
  $('barCtx').style.width = ctxPct + '%';
  $('ctxPct').textContent = ctxPct.toFixed(0) + '%';

  if (t.vram) {
    $('tVram').textContent = `${Math.round(t.vram.used_mb)} / ${Math.round(t.vram.total_mb)} MB`;
    $('barVram').style.width = Math.min(100, 100 * t.vram.used_mb / Math.max(1, t.vram.total_mb)) + '%';
  }
  if (t.ram) {
    $('tRam').textContent = `${(t.ram.used_mb/1024).toFixed(1)} / ${(t.ram.total_mb/1024).toFixed(1)} GB`;
    $('barRam').style.width = Math.min(100, 100 * t.ram.used_mb / Math.max(1, t.ram.total_mb)) + '%';
  }
  if (t.ssd) {
    $('tNgSsd').textContent = `${t.ssd.ngram_ssd_reads || 0} (${(t.ssd.ngram_ssd_mb||0).toFixed(1)} MB)`;
    $('tNgHit').textContent = (t.ssd.ngram_hit_rate_pct || 0).toFixed(1) + '%';
    $('tExpIO').textContent = `${t.ssd.expert_ssd_reads || 0} / ${t.ssd.expert_ram_reads || 0}`;
  }
  if (t.experts) {
    const e = t.experts;
    $('tResCap').textContent = `${e.resident_count} / ${e.cache_capacity}`;
    $('tHit').textContent = (e.hit_rate_pct || 0).toFixed(1) + '%';
    $('barHit').style.width = Math.min(100, e.hit_rate_pct || 0) + '%';
    $('tEvict').textContent = e.evictions || 0;
    $('tPref').textContent = `${e.prefetches_hit || 0} / ${e.prefetches_issued || 0}`;
    $('tStall').textContent = `${(e.pcie_stall_ms_recent||0).toFixed(1)} / ${(e.pcie_stall_ms_total||0).toFixed(1)} ms`;
    $('tH2d').textContent = Math.round(e.avg_h2d_us || 0) + ' µs';
    if (Array.isArray(e.heatmap)) {
      const hm = $('heatmap');
      hm.innerHTML = e.heatmap.slice(0, 40).map(row => {
        const res = row.resident || 0;
        const pct = Math.min(1, res / 128);
        const bg = `rgba(74, 222, 128, ${(0.08 + pct * 0.72).toFixed(2)})`;
        const topE = row.top?.[0] ? `E${row.top[0].e}` : '-';
        return `<div class="cell ${row.shared?'shared':''}" style="background:${bg}" title="Slot ${row.slot}: ${res} resident, top ${topE}">L${row.slot}</div>`;
      }).join('');
    }
  }
  if (t.mtp) {
    $('tMtpState').textContent = `${t.mtp.mode} · k=${t.mtp.draft_len}`;
    $('tMtpAcc').textContent = (t.mtp.acceptance_rate_pct || 0).toFixed(1) + '%';
    $('barMtp').style.width = Math.min(100, t.mtp.acceptance_rate_pct || 0) + '%';
  }
}

function connectTelemetry() {
  try {
    const url = API_KEY ? '/api/telemetry/stream?api_key=' + encodeURIComponent(API_KEY) : '/api/telemetry/stream';
    const es = new EventSource(url);
    es.onmessage = ev => { try { updateTelemetry(JSON.parse(ev.data)); } catch {} };
    es.onerror = () => { es.close(); setInterval(pollTelemetry, 1000); };
  } catch { setInterval(pollTelemetry, 1000); }
}
async function pollTelemetry() {
  try { const r = await fetch('/api/telemetry', {headers: AUTH_HDR}); updateTelemetry(await r.json()); } catch {}
}
connectTelemetry();

async function setMtp(mode) {
  await fetch('/api/control/mtp', {method:'POST', headers:{'Content-Type':'application/json', ...AUTH_HDR}, body: JSON.stringify({mode})});
  pollTelemetry();
}
async function saveProfile() {
  const r = await fetch('/api/profile/save', {method:'POST', headers: AUTH_HDR});
  const j = await r.json();
  alert(j.ok ? 'Expert profile saved!' : ('Failed: ' + j.error));
}
async function resetProfile() {
  if (!confirm('Reset learned expert frequency profile?')) return;
  await fetch('/api/profile/reset', {method:'POST', headers: AUTH_HDR});
  pollTelemetry();
}
async function inspectProfile() {
  const r = await fetch('/api/profile', {headers: AUTH_HDR});
  const j = await r.json();
  $('modalTitle').textContent = 'Learned Expert Frequency Profile';
  $('modalBody').innerHTML = '<pre>' + esc(JSON.stringify(j, null, 2).slice(0, 12000)) + '</pre>';
  $('modalBg').style.display = 'flex';
}
function openSnippets() {
  const sn = [
    ['OpenAI Chat Completions', `curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"agnes-3.1-flash","messages":[{"role":"user","content":"Hello!"}],"stream":true}'`],
    ['Anthropic Messages API', `curl http://127.0.0.1:8080/v1/messages -H "Content-Type: application/json" -d '{"model":"agnes-3.1-flash","max_tokens":256,"messages":[{"role":"user","content":"Hi"}]}'`],
    ['Responses API', `curl http://127.0.0.1:8080/v1/responses -H "Content-Type: application/json" -d '{"model":"agnes-3.1-flash","input":"Explain FlashAttention","reasoning":{"effort":"medium"}}'`],
    ['Strata Telemetry', `curl http://127.0.0.1:8080/api/telemetry`]
  ];
  $('modalTitle').textContent = 'API Endpoint Snippets';
  $('modalBody').innerHTML = sn.map(([t, c]) => `<div style="margin-bottom:12px;"><div style="font-size:12px;color:var(--accent);margin-bottom:5px;">${t}</div><pre>${esc(c)}</pre><button style="margin-top:6px;" onclick="navigator.clipboard.writeText(${JSON.stringify(c)})">Copy</button></div>`).join('');
  $('modalBg').style.display = 'flex';
}
</script>
</body>
</html>
)AGNESHTML";

} // namespace agnes
