#!/usr/bin/env python3
"""Merge multi-backbone SciWorkflow-Bench V3.1 results (Qwen3-32B, GLM-4-9B, GPT-6-Luna)."""

from __future__ import annotations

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

MAIN_TABLE_METHODS = [
    ("zero_shot", "Zero-shot Prompting"),
    ("grouped", "Grouped Prompting"),
    ("step_wise", "Step-wise Prompting"),
    ("grouped_repair", "Grouped + Blind Audit Repair"),
    ("vanilla_copilot", "Vanilla COPILOT (EMNLP'26)"),
    ("scicopilot_gen_only", "SciCOPILOT (Gen-Only, No Repair)"),
    ("scicopilot_full", "SciCOPILOT (Full + Blind Audit Repair)"),
]

ALL_METHODS = [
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

MODEL_SPECS = [
    (
        "qwen3_32b",
        "Qwen3-32B (32B Open-Source)",
        ["sci_benchmark_v3_1200"],
        "sci_benchmark_v3_1200",
    ),
    (
        "glm4_9b",
        "GLM-4-9B-0414 (9B Open-Source)",
        ["glm4_9b_api", "glm4_9b_dlm_exp1", "glm4_9b_dlm_exp1a", "glm4_9b_dlm_exp1b", "glm4_9b_dlm_exp2a", "glm4_9b_dlm_exp2a_fast", "glm4_9b_dlm_exp2b", "glm4_9b_dlm_agt"],
        "sci_benchmark_glm4_9b_1200",
    ),
    (
        "gpt6_luna",
        "GPT-6-Luna (Proprietary API)",
        ["gpt6_luna_api", "gpt6_luna_dlm_s1", "gpt6_luna_dlm_s2", "gpt6_luna_dlm_s2_fast", "gpt6_luna_dlm_s3", "gpt6_luna_dlm_s3_fast", "gpt6_luna_dlm_agt", "gpt6_luna_dlm_agt1", "gpt6_luna_dlm_agt2"],
        "sci_benchmark_gpt6_luna_1200",
    ),
]


def summarize(verifs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(verifs)
    if n == 0:
        return {"count": 0}
    pa_hits = sum(1 for v in verifs if v.get("lexical_pa"))
    ia_hits = sum(int(v.get("lexical_ia", 0)) for v in verifs)
    ia_tot = sum(int(v.get("lexical_ia_total", 0)) for v in verifs)
    dr_hits = sum(1 for v in verifs if v.get("lexical_dr") or v.get("runtime_distractor_called"))
    ver_hits = sum(1 for v in verifs if v.get("executed_ok") and v.get("metrics_file_ok", True))
    svr_hits = sum(1 for v in verifs if v.get("scientific_valid"))
    out: Dict[str, Any] = {
        "count": n,
        "ACSR_PA": round(100.0 * pa_hits / n, 2),
        "ICSR_IA": round(100.0 * ia_hits / max(1, ia_tot), 2),
        "DAR_DR": round(100.0 * dr_hits / n, 2),
        "VER": round(100.0 * ver_hits / n, 2),
        "SVR": round(100.0 * svr_hits / n, 2),
    }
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


def merge_one_model(model_key: str, model_label: str, shard_names: Sequence[str], out_name: str) -> Dict[str, Any]:
    src_dirs = [ART_ROOT / s for s in shard_names]
    out_dir = ART_ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    is_inplace = len(shard_names) == 1 and shard_names[0] == out_name

    domains = ["sci_exp", "sci_agent"]
    summary: Dict[str, Dict[str, Any]] = {d: {} for d in domains}
    overall: Dict[str, Any] = {}
    stage_breakdown: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {d: {} for d in domains}
    verif_store: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for domain in domains:
        for m_key, _ in ALL_METHODS:
            recs, vers = load_domain_method_shards(src_dirs, domain, m_key)
            if not recs:
                continue
            verif_store[(domain, m_key)] = vers
            s = summarize(vers)
            summary[domain][m_key] = s
            by_stage: Dict[int, List[Dict[str, Any]]] = {}
            for v in vers:
                st = int(v.get("num_stages", 0))
                by_stage.setdefault(st, []).append(v)
            stage_breakdown[domain][m_key] = {st: summarize(vs) for st, vs in sorted(by_stage.items())}
            if not is_inplace:
                (out_dir / f"{domain}__{m_key}.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                    encoding="utf-8",
                )
                (out_dir / f"{domain}__{m_key}.verif.json").write_text(
                    json.dumps({"summary": s, "records": vers}, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

    for m_key, _ in ALL_METHODS:
        combined: List[Dict[str, Any]] = []
        for d in domains:
            combined.extend(verif_store.get((d, m_key), []))
        if combined:
            overall[m_key] = summarize(combined)

    payload = {
        "model_key": model_key,
        "model_label": model_label,
        "domains": summary,
        "overall": overall,
        "stage_breakdown": stage_breakdown,
    }
    if not is_inplace:
        (out_dir / "summary_all.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return payload


def main() -> int:
    multi_out = ART_ROOT / "sci_benchmark_multimodel_v3"
    multi_out.mkdir(parents=True, exist_ok=True)

    all_models: Dict[str, Any] = {}
    for m_key, m_label, shards, out_name in MODEL_SPECS:
        all_models[m_key] = merge_one_model(m_key, m_label, shards, out_name)

    (multi_out / "multimodel_summary.json").write_text(
        json.dumps(all_models, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines: List[str] = [
        "# SciWorkflow-Bench 三基座跨家族全量主表（3 Models × 1,200 可执行实例）",
        "",
        "## Table 1A: 双域综合主表（`SciWorkflow-Bench` Total, N = 1,200 可执行实例 / 模型）",
        "",
        "| 基座模型 | 方法 | N | LSR (PA) ↑ | I-LSR (IA) ↑ | DAR (DR) ↓ | VER ↑ | **SVR ↑** | Δ(LSR-SVR) ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_key, m_label, _, _ in MODEL_SPECS:
        ov = all_models[m_key]["overall"]
        for meth_key, meth_label in MAIN_TABLE_METHODS:
            o = ov.get(meth_key)
            if not o:
                continue
            lines.append(
                f"| `{m_label}` | {meth_label} | {o['count']} | {o['ACSR_PA']:.2f}% | {o['ICSR_IA']:.2f}% | "
                f"{o['DAR_DR']:.2f}% | {o['VER']:.2f}% | **{o['SVR']:.2f}%** | {o['Gap_LSR_SVR']:.2f} pp |"
            )

    lines.extend(
        [
            "",
            "## Table 1B: 分域详细主表（`SciExp-Code` N=840 vs. `SciAgent-Tools` N=360）",
            "",
            "| 基座模型 | 方法 | `SciExp` LSR ↑ | `SciExp` DAR ↓ | `SciExp` VER ↑ | **`SciExp` SVR ↑** | `SciAgent` LSR ↑ | `SciAgent` DAR ↓ | `SciAgent` VER ↑ | **`SciAgent` SVR ↑** |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m_key, m_label, _, _ in MODEL_SPECS:
        doms = all_models[m_key]["domains"]
        for meth_key, meth_label in MAIN_TABLE_METHODS:
            se = doms.get("sci_exp", {}).get(meth_key)
            sa = doms.get("sci_agent", {}).get(meth_key)
            if not se or not sa:
                continue
            lines.append(
                f"| `{m_label}` | {meth_label} | {se['ACSR_PA']:.2f}% | {se['DAR_DR']:.2f}% | {se['VER']:.2f}% | **{se['SVR']:.2f}%** | "
                f"{sa['ACSR_PA']:.2f}% | {sa['DAR_DR']:.2f}% | {sa['VER']:.2f}% | **{sa['SVR']:.2f}%** |"
            )

    lines.extend(
        [
            "",
            "## Table 1C: 跨阶段协议耦合复杂度分层（`SciExp-Code` Stage 1→4 SVR %）",
            "",
            "| 基座模型 | 方法 | 1-Stage (N=120) | 2-Stage (N=270) | 3-Stage (N=285) | **4-Stage (N=165)** | 4-Stage DAR ↓ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m_key, m_label, _, _ in MODEL_SPECS:
        sb_map = all_models[m_key]["stage_breakdown"].get("sci_exp", {})
        for meth_key, meth_label in MAIN_TABLE_METHODS:
            sb = sb_map.get(meth_key)
            if not sb:
                continue
            s1 = sb.get(1, {}).get("SVR", 0.0)
            s2 = sb.get(2, {}).get("SVR", 0.0)
            s3 = sb.get(3, {}).get("SVR", 0.0)
            s4 = sb.get(4, {}).get("SVR", 0.0)
            dr4 = sb.get(4, {}).get("DAR_DR", 0.0)
            lines.append(f"| `{m_label}` | {meth_label} | {s1:.2f}% | {s2:.2f}% | {s3:.2f}% | **{s4:.2f}%** | {dr4:.2f}% |")

    lines.extend(
        [
            "",
            "## Table 1D: 智能体工具编排复杂度分层（`SciAgent-Tools` Stage 2→4 SVR %）",
            "",
            "| 基座模型 | 方法 | 2-Stage (N=105) | 3-Stage (N=150) | **4-Stage (N=105)** | 4-Stage DAR ↓ |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for m_key, m_label, _, _ in MODEL_SPECS:
        sb_map = all_models[m_key]["stage_breakdown"].get("sci_agent", {})
        for meth_key, meth_label in MAIN_TABLE_METHODS:
            sb = sb_map.get(meth_key)
            if not sb:
                continue
            s2 = sb.get(2, {}).get("SVR", 0.0)
            s3 = sb.get(3, {}).get("SVR", 0.0)
            s4 = sb.get(4, {}).get("SVR", 0.0)
            dr4 = sb.get(4, {}).get("DAR_DR", 0.0)
            lines.append(f"| `{m_label}` | {meth_label} | {s2:.2f}% | {s3:.2f}% | **{s4:.2f}%** | {dr4:.2f}% |")

    md = "\n".join(lines) + "\n"
    (multi_out / "MULTIMODEL_TABLES.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
