#!/usr/bin/env python3
"""Merge sharded SciWorkflow-Bench V3 outputs (1,200 executable instances x 10 methods = 12,000 runs)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = ROOT
ART_ROOT = ROOT / "artifacts"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from pipeline.evaluation import extract_response_text, get_scenarios  # noqa: E402
from pipeline.science_protocols import audit_scientific_code_anti_patterns  # noqa: E402
from pipeline.scientific_verifier import extract_python_code  # noqa: E402

METHOD_ORDER = [
    ("zero_shot", "Zero-shot Prompting"),
    ("grouped", "Grouped Prompting"),
    ("step_wise", "Step-wise Prompting"),
    ("grouped_repair", "Grouped + Blind Audit Repair"),
    ("vanilla_copilot", "Vanilla COPILOT (EMNLP'26)"),
    ("scicopilot_no_gate", "SciCOPILOT w/o Scope Gating"),
    ("scicopilot_no_dlm", "SciCOPILOT w/o Draft (Plan+AR)"),
    ("scicopilot_ar_draft", "SciCOPILOT w/ AR Anchored Draft"),
    ("scicopilot_gen_only", "SciCOPILOT (Gen-Only, No Repair)"),
    ("scicopilot_full", "SciCOPILOT (Full + Blind Audit Repair)"),
]


def summarize(verifs: Sequence[Mapping[str, Any]], has_execution: bool = True) -> Dict[str, Any]:
    n = len(verifs)
    if n == 0:
        return {"count": 0}
    pa_hits = sum(1 for v in verifs if v.get("lexical_pa"))
    ia_hits = sum(int(v.get("lexical_ia", 0)) for v in verifs)
    ia_tot = sum(int(v.get("lexical_ia_total", 0)) for v in verifs)
    dr_hits = sum(1 for v in verifs if v.get("lexical_dr") or v.get("runtime_distractor_called"))
    out: Dict[str, Any] = {
        "count": n,
        "ACSR_PA": round(100.0 * pa_hits / n, 2),
        "ICSR_IA": round(100.0 * ia_hits / max(1, ia_tot), 2),
        "DAR_DR": round(100.0 * dr_hits / n, 2),
    }
    if has_execution:
        ver_hits = sum(1 for v in verifs if v.get("executed_ok") and v.get("metrics_file_ok", True))
        svr_hits = sum(1 for v in verifs if v.get("scientific_valid"))
        out["VER"] = round(100.0 * ver_hits / n, 2)
        out["SVR"] = round(100.0 * svr_hits / n, 2)
        out["Gap_LSR_SVR"] = round(out["ACSR_PA"] - out["SVR"], 2)
    return out


def refresh_strict_audit(domain: str, rec: Mapping[str, Any], ver: Mapping[str, Any]) -> Dict[str, Any]:
    v = dict(ver)
    if domain != "sci_exp":
        return v
    code = extract_python_code(extract_response_text(dict(rec)))
    pref = dict(rec.get("preference_config") or {})
    main_scenes = get_scenarios(dict(rec))
    distractor_scenes = [s for s in pref if s not in set(main_scenes)]
    active_pref = {s: pref[s] for s in main_scenes if s in pref}
    forb_pref = {s: pref[s] for s in distractor_scenes if s in pref}
    lint_issues = audit_scientific_code_anti_patterns(code, active_pref, forb_pref)
    v["lint_issues"] = lint_issues
    v["scientific_valid"] = bool(
        v.get("executed_ok")
        and v.get("metrics_file_ok")
        and v.get("numeric_match")
        and v.get("lexical_pa")
        and not v.get("lexical_dr")
        and not lint_issues
    )
    return v


def load_domain_method_shards(
    src_dirs: Sequence[Path], domain: str, method: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rec_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    ver_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for sdir in src_dirs:
        jf = sdir / f"{domain}__{method}.jsonl"
        vf = sdir / f"{domain}__{method}.verif.json"
        if not jf.exists() or not vf.exists():
            continue
        recs = [json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
        v_payload = json.loads(vf.read_text(encoding="utf-8"))
        vers = v_payload.get("records", [])
        if len(recs) != len(vers):
            continue
        for r, v in zip(recs, vers):
            k = (str(r.get("id")), int(r.get("preference_config_index", 0)))
            v_ref = refresh_strict_audit(domain, r, v)
            v_ref["num_stages"] = len(r.get("scenario") or r.get("scenarios") or [])
            rec_by_key[k] = r
            ver_by_key[k] = v_ref

    sorted_keys = sorted(rec_by_key.keys(), key=lambda x: (x[0], x[1]))
    return [rec_by_key[k] for k in sorted_keys], [ver_by_key[k] for k in sorted_keys]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-dirs",
        default="sci_benchmark_full,sci_v3_api_base,sci_v3_api_new,sci_v3_dlm_exp1,sci_v3_dlm_exp2,sci_v3_dlm_exp3,sci_v3_dlm_ag1",
    )
    parser.add_argument("--domains", default="sci_exp,sci_agent")
    parser.add_argument("--out-dir", default="sci_benchmark_v3_1200")
    args = parser.parse_args()

    src_dirs = [ART_ROOT / d.strip() for d in args.src_dirs.split(",") if d.strip()]
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    out_dir = ART_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, Any]] = {d: {} for d in domains}
    stage_breakdown: Dict[str, Dict[str, Dict[int, Any]]] = {d: {} for d in domains}
    overall_verifs_by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m, _ in METHOD_ORDER}

    for domain in domains:
        has_exec = domain in {"sci_exp", "sci_agent"}
        for method, _ in METHOD_ORDER:
            recs, verifs = load_domain_method_shards(src_dirs, domain, method)
            if not recs:
                continue
            out_jf = out_dir / f"{domain}__{method}.jsonl"
            out_vf = out_dir / f"{domain}__{method}.verif.json"
            with out_jf.open("w", encoding="utf-8") as handle:
                for r in recs:
                    handle.write(json.dumps(r, ensure_ascii=True) + "\n")

            dom_sum = summarize(verifs, has_execution=has_exec)
            out_vf.write_text(
                json.dumps({"summary": dom_sum, "records": verifs}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            summary[domain][method] = dom_sum
            overall_verifs_by_method[method].extend(verifs)

            by_stage: Dict[int, List[Dict[str, Any]]] = {}
            for v in verifs:
                st = int(v.get("num_stages", 0))
                by_stage.setdefault(st, []).append(v)
            stage_breakdown[domain][method] = {
                st: summarize(sub_v, has_execution=has_exec) for st, sub_v in sorted(by_stage.items())
            }

    overall: Dict[str, Any] = {}
    for method, _ in METHOD_ORDER:
        all_v = overall_verifs_by_method[method]
        if not all_v:
            continue
        overall[method] = summarize(all_v, has_execution=True)

    full_payload = {
        "domains": summary,
        "overall": overall,
        "stage_breakdown": stage_breakdown,
    }
    (out_dir / "summary_all.json").write_text(
        json.dumps(full_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    n_exp = next(iter(summary.get("sci_exp", {}).values()), {}).get("count", 0)
    n_agt = next(iter(summary.get("sci_agent", {}).values()), {}).get("count", 0)
    n_tot = n_exp + n_agt

    lines: List[str] = [
        f"# SciWorkflow-Bench 全量可执行���研基准实测总表（N={n_tot} 实例 | 10 方法 × {n_tot} = {n_tot*10:,} 次沙箱核验）",
        "",
        f"## 0. 双代码域全局综合表现（400 科研任务 × 3 干扰配置 = {n_tot} 可执行实例）",
        "",
        "| 方法 | 实例数 N | 词法满足率 LSR ↑ | 单项词法率 I-LSR ↑ | 无关配置误激活率 DAR ↓ | 沙箱可执行率 VER ↑ | **科学有效率 SVR ↑** | 词法-科学鸿沟 Δ(LSR-SVR) ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_key, label in METHOD_ORDER:
        o = overall.get(m_key)
        if not o:
            continue
        lines.append(
            f"| {label} | {o.get('count', 0)} | {o.get('ACSR_PA', 0):.2f}% | {o.get('ICSR_IA', 0):.2f}% | "
            f"{o.get('DAR_DR', 0):.2f}% | {o.get('VER', 0):.2f}% | **{o.get('SVR', 0):.2f}%** | {o.get('Gap_LSR_SVR', 0):.2f} pp |"
        )

    lines.extend(
        [
            "",
            f"## 1. 核心主力域：`SciExp-Code`（可复现科学计算与 ML 实验代码，280 题 / N={n_exp} 实例，占比 70%）",
            "",
            "| 方法 | 词法满足率 LSR ↑ | 单项词法率 I-LSR ↑ | 无关配置误激活率 DAR ↓ | 沙箱可执行率 VER ↑ | **科学有效率 SVR ↑** | 词法-科学鸿沟 Δ ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m_key, label in METHOD_ORDER:
        s = summary.get("sci_exp", {}).get(m_key)
        if not s:
            continue
        lines.append(
            f"| {label} | {s.get('ACSR_PA', 0):.2f}% | {s.get('ICSR_IA', 0):.2f}% | "
            f"{s.get('DAR_DR', 0):.2f}% | {s.get('VER', 0):.2f}% | **{s.get('SVR', 0):.2f}%** | {s.get('Gap_LSR_SVR', 0):.2f} pp |"
        )

    lines.extend(
        [
            "",
            f"## 2. 科研智能体工作流域：`SciAgent-Tools`（模拟运行时多步 MLOps 与工具调用协议编排，120 题 / N={n_agt} 实例，占比 30%）",
            "",
            "| 方法 | 词法满足率 LSR ↑ | 单项词法率 I-LSR ↑ | 无关工具越权率 DAR ↓ | 沙箱可执行率 VER ↑ | **调用协议有效率 SVR ↑** | 词法-科学鸿沟 Δ ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m_key, label in METHOD_ORDER:
        s = summary.get("sci_agent", {}).get(m_key)
        if not s:
            continue
        lines.append(
            f"| {label} | {s.get('ACSR_PA', 0):.2f}% | {s.get('ICSR_IA', 0):.2f}% | "
            f"{s.get('DAR_DR', 0):.2f}% | {s.get('VER', 0):.2f}% | **{s.get('SVR', 0):.2f}%** | {s.get('Gap_LSR_SVR', 0):.2f} pp |"
        )

    lines.extend(
        [
            "",
            "## 3. 科研实验复杂度分层剖析：`SciExp-Code` 跨阶段科学有效率 SVR (%) 随协议耦合阶段数（Stage 1→4）变化",
            "",
            "| 方法 | 1-Stage (N=120) SVR ↑ | 2-Stage (N=270) SVR ↑ | 3-Stage (N=285) SVR ↑ | **4-Stage (N=165) SVR ↑** | 4-Stage DAR ↓ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m_key, label in METHOD_ORDER:
        sb = stage_breakdown.get("sci_exp", {}).get(m_key)
        if not sb:
            continue
        s1 = sb.get(1, {}).get("SVR", 0.0)
        s2 = sb.get(2, {}).get("SVR", 0.0)
        s3 = sb.get(3, {}).get("SVR", 0.0)
        s4 = sb.get(4, {}).get("SVR", 0.0)
        dr4 = sb.get(4, {}).get("DAR_DR", 0.0)
        lines.append(f"| {label} | {s1:.2f}% | {s2:.2f}% | {s3:.2f}% | **{s4:.2f}%** | {dr4:.2f}% |")

    lines.extend(
        [
            "",
            "## 4. 智能体工具链深度分层剖析：`SciAgent-Tools` 跨阶段编排有效率 SVR (%) 随工具链深度（Stage 2→4）变化",
            "",
            "| 方法 | 2-Stage (N=105) SVR ↑ | 3-Stage (N=150) SVR ↑ | **4-Stage (N=105) SVR ↑** | 4-Stage DAR ↓ |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m_key, label in METHOD_ORDER:
        sb = stage_breakdown.get("sci_agent", {}).get(m_key)
        if not sb:
            continue
        s2 = sb.get(2, {}).get("SVR", 0.0)
        s3 = sb.get(3, {}).get("SVR", 0.0)
        s4 = sb.get(4, {}).get("SVR", 0.0)
        dr4 = sb.get(4, {}).get("DAR_DR", 0.0)
        lines.append(f"| {label} | {s2:.2f}% | {s3:.2f}% | **{s4:.2f}%** | {dr4:.2f}% |")

    report_md = "\n".join(lines) + "\n"
    (out_dir / "REPORT_TABLES.md").write_text(report_md, encoding="utf-8")
    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
