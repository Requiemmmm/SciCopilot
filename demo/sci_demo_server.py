#!/usr/bin/env python3
"""Zero-dependency interactive Web UI comparing baselines vs SciCOPILOT across 3 backbones on SciWorkflow-Bench."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
ART_ROOT = ROOT / "artifacts"
SAMPLE_ROOT = ROOT / "demo" / "data"

MODEL_DIRS = {
    "qwen3_32b": ("Qwen3-32B (32B Open-Source)", "sci_benchmark_v3_1200"),
    "glm4_9b": ("GLM-4-9B-0414 (9B Cross-Family Open-Source)", "sci_benchmark_glm4_9b_1200"),
    "gpt6_luna": ("GPT-6-Luna (Proprietary API)", "sci_benchmark_gpt6_luna_1200"),
}

ALL_METHODS = [
    ("zero_shot", "Zero-shot Prompting"),
    ("grouped", "Grouped Prompting"),
    ("step_wise", "Step-wise Prompting"),
    ("grouped_repair", "Grouped + Blind Audit Repair"),
    ("vanilla_copilot", "Vanilla COPILOT (EMNLP'26)"),
    ("scicopilot_no_gate", "SciCOPILOT w/o Scope Gating"),
    ("scicopilot_no_dlm", "SciCOPILOT w/o Draft (Plan+AR)"),
    ("scicopilot_ar_draft", "SciCOPILOT w/ AR Anchored Draft"),
    ("scicopilot_gen_only", "SciCOPILOT (Gen-Only)"),
    ("scicopilot_full", "SciCOPILOT (Full)"),
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>SciCOPILOT — 科学研究全流程可控生成与可靠性增强演示系统</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  header { padding: 18px 28px; background: linear-gradient(90deg, #1e293b, #0f172a); border-bottom: 1px solid #334155; }
  header h1 { margin: 0; font-size: 20px; color: #38bdf8; }
  header p { margin: 6px 0 0; font-size: 13px; color: #94a3b8; }
  .toolbar { display: flex; gap: 12px; padding: 14px 28px; background: #1e293b; align-items: center; flex-wrap: wrap; }
  select, button { background: #0f172a; color: #f8fafc; border: 1px solid #475569; padding: 7px 12px; border-radius: 6px; font-size: 13px; }
  button { background: #0284c7; border-color: #0284c7; cursor: pointer; font-weight: 600; }
  button:hover { background: #0369a1; }
  .prompt-box { margin: 16px 28px; padding: 14px 18px; background: #1e293b; border-radius: 8px; border-left: 4px solid #38bdf8; font-size: 13px; line-height: 1.6; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; padding: 0 28px 28px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; overflow: hidden; }
  .card h2 { margin: 0 0 10px; font-size: 16px; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; align-items: center; }
  .badge { padding: 3px 8px; border-radius: 4px; font-size: 12px; display: inline-block; margin-left: 4px; }
  .pass { background: #065f46; color: #6ee7b7; }
  .fail { background: #7f1d1d; color: #fca5a5; }
  pre { background: #0b1120; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; line-height: 1.45; max-height: 380px; color: #cbd5e1; }
  .meta { font-size: 12.5px; color: #cbd5e1; margin-bottom: 8px; line-height: 1.5; }
  code { background: #0b1120; padding: 2px 5px; border-radius: 4px; color: #7dd3fc; }
</style>
</head>
<body>
<header>
  <h1>SciCOPILOT：面向科学研究全流程的可控生成与可靠性增强框架</h1>
  <p>三基座跨家族全量实测（28,800 次隔离沙箱核验）：LLaDA-1.5 (双向扩散协议硬锚点) + Qwen3-32B / GLM-4-9B-0414 / GPT-6-Luna</p>
</header>
<div class="toolbar">
  <label>目标基座模型：<select id="modelSel" onchange="onFilterChange()">
    <option value="qwen3_32b">Qwen3-32B（32B 国产开源主力）</option>
    <option value="glm4_9b">GLM-4-9B-0414（9B 跨家族轻量开源）</option>
    <option value="gpt6_luna">GPT-6-Luna（商业/闭源 API 基座）</option>
  </select></label>
  <label>科研评测域：<select id="domainSel" onchange="onFilterChange()">
    <option value="sci_exp">SciExp-Code（可复现计算实验与真值核验）</option>
    <option value="sci_agent">SciAgent-Tools（科研智能体多步工具编排）</option>
  </select></label>
  <label>基线对照：<select id="baseSel" onchange="onBaseChange()"></select></label>
  <label>测试实例：<select id="caseSel" onchange="loadDetail()"></select></label>
  <button type="button" onclick="pickContrastCase()">随机抽取典型对比案例</button>
  <label>录屏推荐精选案例：<select id="presetSel" onchange="applyPreset(this.value)">
    <option value="">-- 一键跳转演示亮点案例 --</option>
    <option value="qwen3_32b|sci_exp|vanilla_copilot|sci_exp_120__cfg1">案例1 [折外数据泄漏拦截] Qwen3-32B · sci_exp_120__cfg1</option>
    <option value="qwen3_32b|sci_exp|grouped_repair|sci_exp_263__cfg2">案例2 [审稿补充4阶段防污染] Qwen3-32B · sci_exp_263__cfg2</option>
    <option value="gpt6_luna|sci_exp|grouped_repair|sci_exp_151__cfg0">案例3 [闭源模型4阶段控制变量] GPT-6-Luna · sci_exp_151__cfg0</option>
    <option value="glm4_9b|sci_exp|grouped_repair|sci_exp_120__cfg1">案例4 [9B小模型逆袭+指标防误用] GLM-4-9B · sci_exp_120__cfg1</option>
    <option value="qwen3_32b|sci_agent|grouped_repair|sci_agent_063__cfg1">案例5 [智能体动态越权拦截] Qwen3-32B · sci_agent_063__cfg1</option>
  </select></label>
</div>
<div class="prompt-box" id="promptBox">加载中...</div>
<div class="grid">
  <div class="card" id="leftCard"></div>
  <div class="card" id="rightCard"></div>
</div>
<script>
const METHOD_LABELS = {
  zero_shot: "Zero-shot Prompting",
  grouped: "Grouped Prompting",
  step_wise: "Step-wise Prompting",
  grouped_repair: "Grouped + Blind Audit Repair",
  vanilla_copilot: "Vanilla COPILOT (EMNLP'26)",
  scicopilot_no_gate: "SciCOPILOT w/o Scope Gating",
  scicopilot_no_dlm: "SciCOPILOT w/o Draft (Plan+AR)",
  scicopilot_ar_draft: "SciCOPILOT w/ AR Anchored Draft",
  scicopilot_gen_only: "SciCOPILOT (Gen-Only)"
};
let INDEX = {};

function esc(s) {
  return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

async function fetchIndex(mdl, dom, base) {
  const url = '/api/index?model=' + encodeURIComponent(mdl) + '&domain=' + encodeURIComponent(dom) + '&base=' + encodeURIComponent(base || 'grouped');
  const res = await fetch(url);
  return await res.json();
}

async function onFilterChange() {
  document.getElementById('presetSel').value = '';
  const mdl = document.getElementById('modelSel').value;
  const dom = document.getElementById('domainSel').value;
  const prevBase = document.getElementById('baseSel').value || 'grouped';
  const prevCase = document.getElementById('caseSel').value;
  INDEX = await fetchIndex(mdl, dom, prevBase);

  const bSel = document.getElementById('baseSel');
  bSel.innerHTML = '';
  (INDEX.avail_methods || []).forEach(m => {
    const opt = document.createElement('option');
    opt.value = m;
    opt.textContent = METHOD_LABELS[m] || m;
    bSel.appendChild(opt);
  });
  bSel.value = INDEX.active_base || 'grouped';

  const sel = document.getElementById('caseSel');
  sel.innerHTML = '';
  (INDEX.keys || []).forEach(k => {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = k;
    sel.appendChild(opt);
  });
  if (prevCase && (INDEX.keys || []).includes(prevCase)) sel.value = prevCase;
  await loadDetail();
}

async function onBaseChange() {
  const mdl = document.getElementById('modelSel').value;
  const dom = document.getElementById('domainSel').value;
  const base = document.getElementById('baseSel').value;
  INDEX = await fetchIndex(mdl, dom, base);
  await loadDetail();
}

async function pickContrastCase() {
  const pool = (INDEX.contrast_keys && INDEX.contrast_keys.length) ? INDEX.contrast_keys : (INDEX.keys || []);
  if (pool.length) {
    document.getElementById('caseSel').value = pool[Math.floor(Math.random() * pool.length)];
    await loadDetail();
  }
}

function badge(ok, label) {
  return '<span class="badge ' + (ok ? 'pass' : 'fail') + '">' + label + ': ' + (ok ? 'PASS' : 'FAIL') + '</span>';
}

function renderSide(el, title, item) {
  if (!item) {
    el.innerHTML = '<h2>' + esc(title) + '</h2><p>暂无记录</p>';
    return;
  }
  const v = item.verif || {};
  const badges = [
    badge(v.lexical_pa, '词法满足 LSR'),
    badge(!(v.lexical_dr || v.runtime_distractor_called), '零干扰污染 !DR')
  ];
  if ('executed_ok' in v) badges.push(badge(v.executed_ok, '沙箱执行 VER'));
  if ('scientific_valid' in v) badges.push(badge(v.scientific_valid, '科学真值 SVR'));

  let planHtml = '';
  if (item.plan && item.plan.length) {
    planHtml = '<div class="meta"><b>门控规划子任务：</b><br/>' +
      item.plan.map(t => '[' + esc(t.task_category || 'null') + '] -&gt; ' + esc(t.task_preference || 'unbound')).join('<br/>') +
      '</div>';
  }
  let lintHtml = '';
  if (v.lint_issues && v.lint_issues.length) {
    lintHtml = '<div class="meta" style="color:#fca5a5;"><b>静态方法学审计拦截：</b> ' + esc(v.lint_issues.join(' | ')) + '</div>';
  }
  let draftHtml = '';
  if (item.draft) {
    draftHtml = '<div class="meta"><b>LLaDA-1.5 受控去噪草稿：</b></div><pre>' + esc(item.draft) + '</pre>';
  }
  let metricHtml = '';
  if (v.expected_metrics) {
    metricHtml = '<div class="meta"><b>实验数值核验：</b> 实测=<code>' + esc(JSON.stringify(v.actual_metrics || {})) +
      '</code> | 标准真值=<code>' + esc(JSON.stringify(v.expected_metrics)) + '</code></div>';
  }
  if (v.trace_calls && v.trace_calls.length) {
    metricHtml += '<div class="meta"><b>沙箱动态 SDK 调用轨迹 (' + v.trace_calls.length + ' 步)：</b> <code>' +
      esc(v.trace_calls.join(' -> ')) + '</code></div>';
  }
  if (v.error) {
    const shortErr = String(v.error).trim().split('\n').slice(-2).join(' | ');
    metricHtml += '<div class="meta" style="color:#fca5a5;"><b>沙箱运行异常：</b> <code>' + esc(shortErr) + '</code></div>';
  }
  el.innerHTML = '<h2><span>' + esc(title) + '</span><span>' + badges.join(' ') + '</span></h2>' +
    planHtml + lintHtml + metricHtml + draftHtml +
    '<div class="meta"><b>最终生成输出：</b></div><pre>' + esc(item.output || '') + '</pre>';
}

async function loadDetail() {
  const mdl = document.getElementById('modelSel').value;
  const dom = document.getElementById('domainSel').value;
  const base = document.getElementById('baseSel').value;
  const key = document.getElementById('caseSel').value;
  if (!key) return;
  const url = '/api/case?model=' + encodeURIComponent(mdl) +
    '&domain=' + encodeURIComponent(dom) +
    '&base=' + encodeURIComponent(base) +
    '&key=' + encodeURIComponent(key);
  const res = await fetch(url);
  const pair = await res.json();
  const itemB = pair.base_item;
  const itemS = pair.sci_item;
  const ref = itemS || itemB;
  if (ref) {
    document.getElementById('promptBox').innerHTML =
      '<b>基座模型：</b> ' + esc(pair.model_label || '') +
      ' &nbsp;|&nbsp; <b>测试实例：</b> <code>' + esc(key) + '</code><br/>' +
      '<b>科研任务指令：</b> ' + esc(ref.prompt) + '<br/>' +
      '<b>激活阶段：</b> <code>' + esc(JSON.stringify(ref.scenarios)) + '</code> &nbsp;|&nbsp; ' +
      '<b>实验室配置库（含干扰项）：</b> <code>' + esc(JSON.stringify(ref.pref)) + '</code>';
  }
  renderSide(document.getElementById('leftCard'), '基线方法：' + (METHOD_LABELS[base] || base), itemB);
  renderSide(document.getElementById('rightCard'), 'SciCOPILOT (Full)', itemS);
}

async function applyPreset(val) {
  if (!val) return;
  const parts = val.split('|');
  if (parts.length !== 4) return;
  const [mdl, dom, base, key] = parts;
  document.getElementById('modelSel').value = mdl;
  document.getElementById('domainSel').value = dom;
  INDEX = await fetchIndex(mdl, dom, base);

  const bSel = document.getElementById('baseSel');
  bSel.innerHTML = '';
  (INDEX.avail_methods || []).forEach(m => {
    const opt = document.createElement('option');
    opt.value = m;
    opt.textContent = METHOD_LABELS[m] || m;
    bSel.appendChild(opt);
  });
  bSel.value = INDEX.active_base || base;

  const sel = document.getElementById('caseSel');
  sel.innerHTML = '';
  (INDEX.keys || []).forEach(k => {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = k;
    sel.appendChild(opt);
  });
  if ((INDEX.keys || []).includes(key)) sel.value = key;
  await loadDetail();
}

onFilterChange();
</script>
</body>
</html>
"""

BUNDLE_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def resolve_art_dir(model_key: str) -> Tuple[str, Path]:
    """Prefer locally regenerated full artifacts, then fall back to bundled samples."""
    order = [model_key, "qwen3_32b"] if model_key in MODEL_DIRS else ["qwen3_32b"]
    for key in order:
        label, dirname = MODEL_DIRS[key]
        for base in (ART_ROOT, SAMPLE_ROOT):
            path = base / dirname
            if path.exists():
                return label, path
    label, dirname = MODEL_DIRS["qwen3_32b"]
    return label, ART_ROOT / dirname


def load_domain_bundle(model_key: str, domain: str) -> Dict[str, Any]:
    cache_key = (model_key, domain)
    if cache_key in BUNDLE_CACHE:
        return BUNDLE_CACHE[cache_key]
    model_label, art_dir = resolve_art_dir(model_key)
    methods: Dict[str, Dict[str, Any]] = {}
    keys = []
    seen = set()
    for m, _ in ALL_METHODS:
        jf = art_dir / f"{domain}__{m}.jsonl"
        vf = art_dir / f"{domain}__{m}.verif.json"
        if not jf.exists() or not vf.exists():
            continue
        recs = [json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
        verifs = json.loads(vf.read_text(encoding="utf-8")).get("records", [])
        m_map = {}
        for r, v in zip(recs, verifs):
            k = f"{r['id']}__cfg{r.get('preference_config_index', 0)}"
            if k not in seen:
                seen.add(k)
                keys.append(k)
            resp = r.get("responses") or {}
            out = ""
            if "final_response" in resp:
                out = resp["final_response"][0]
            elif "llm" in resp:
                out = (resp["llm"].get("responses") or [""])[0]
            draft = ((resp.get("dlm") or {}).get("draft")) or ""
            plan = ((r.get("task_planning") or {}).get("taskList")) or []
            m_map[k] = {
                "prompt": r.get("prompt"),
                "scenarios": r.get("scenario"),
                "pref": r.get("preference_config"),
                "output": out,
                "draft": draft,
                "plan": plan,
                "verif": v,
            }
        methods[m] = m_map
    bundle = {"model": model_key, "model_label": model_label, "domain": domain, "keys": keys, "methods": methods}
    BUNDLE_CACHE[cache_key] = bundle
    return bundle


def build_index_payload(model_key: str, domain: str, base: str) -> Dict[str, Any]:
    bundle = load_domain_bundle(model_key, domain)
    methods = bundle["methods"]
    avail = [m for m in methods.keys() if m != "scicopilot_full"]
    active_base = base if base in avail else ("grouped" if "grouped" in avail else (avail[0] if avail else ""))
    base_map = methods.get(active_base, {})
    sci_map = methods.get("scicopilot_full", {})
    contrast_keys = [
        k
        for k in bundle["keys"]
        if (base_map.get(k, {}).get("verif", {}).get("lexical_pa"))
        and not (base_map.get(k, {}).get("verif", {}).get("scientific_valid"))
        and (sci_map.get(k, {}).get("verif", {}).get("scientific_valid"))
    ]
    return {
        "model": model_key,
        "model_label": bundle["model_label"],
        "domain": domain,
        "avail_methods": avail,
        "active_base": active_base,
        "keys": bundle["keys"],
        "contrast_keys": contrast_keys,
    }


def build_case_payload(model_key: str, domain: str, base: str, key: str) -> Dict[str, Any]:
    bundle = load_domain_bundle(model_key, domain)
    methods = bundle["methods"]
    return {
        "model": model_key,
        "model_label": bundle["model_label"],
        "domain": domain,
        "base": base,
        "key": key,
        "base_item": (methods.get(base) or {}).get(key),
        "sci_item": (methods.get("scicopilot_full") or {}).get(key),
    }


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/api/index":
            mdl = (qs.get("model") or ["qwen3_32b"])[0]
            dom = (qs.get("domain") or ["sci_exp"])[0]
            base = (qs.get("base") or ["grouped"])[0]
            self._send_json(build_index_payload(mdl, dom, base))
            return
        if parsed.path == "/api/case":
            mdl = (qs.get("model") or ["qwen3_32b"])[0]
            dom = (qs.get("domain") or ["sci_exp"])[0]
            base = (qs.get("base") or ["grouped"])[0]
            key = (qs.get("key") or [""])[0]
            self._send_json(build_case_payload(mdl, dom, base, key))
            return
        if parsed.path == "/api/domain":
            mdl = (qs.get("model") or ["qwen3_32b"])[0]
            dom = (qs.get("domain") or ["sci_exp"])[0]
            self._send_json(load_domain_bundle(mdl, dom))
            return
        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = 7865
    args = sys.argv[1:]
    if "--port" in args:
        idx = args.index("--port")
        if idx + 1 < len(args):
            port = int(args[idx + 1])
    elif args:
        port = int(args[0])
    print("Preloading 3-backbone SciWorkflow-Bench bundles into memory...", flush=True)
    for m_k in MODEL_DIRS:
        for d_k in ("sci_exp", "sci_agent"):
            load_domain_bundle(m_k, d_k)
    print(f"SciCOPILOT Demo UI ready and serving at http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), DemoHandler).serve_forever()
