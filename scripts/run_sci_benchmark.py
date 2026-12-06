#!/usr/bin/env python3
"""End-to-end SciCOPILOT benchmark runner and evaluator over SciWorkflow-Bench."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
if str(ARTIFACT_ROOT) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_utils import (  # noqa: E402
    build_grouped_prompt,
    build_stepwise_plan_prompt,
    build_stepwise_response_prompt,
    build_zero_shot_prompt,
)
from pipeline.completion import (  # noqa: E402
    build_copilot_completion_prompt,
    build_repair_prompt,
    needs_completion_repair,
)
from pipeline.config import domain_resources, draft_parameters, load_config, resolve_path  # noqa: E402
from pipeline.dlm_draft import LLaDADraftGenerator, generate_draft  # noqa: E402
from pipeline.evaluation import (  # noqa: E402
    extract_response_text,
    get_scenarios,
    read_json,
    write_jsonl,
)
from pipeline.model_adapters import OpenAICompatibleGenerator  # noqa: E402
from pipeline.runner import (  # noqa: E402
    _force_python,
    allowed_categories,
    expanded_inputs,
    record_id,
)
from pipeline.scientific_verifier import (  # noqa: E402
    build_execution_repair_prompt,
    evaluate_lexical_constraints,
    summarize_verifications,
    verify_sci_agent_record,
    verify_sci_exp_record,
)
from pipeline.task_planning import (  # noqa: E402
    plan_by_fixed_binding,
    plan_from_preference_config,
    plan_with_model,
)


class RoundRobinGenerator:
    """Thread-safe round-robin wrapper across one or more OpenAI-compatible endpoints."""

    def __init__(self, generators: List[OpenAICompatibleGenerator]):
        if not generators:
            raise ValueError("at least one generator is required")
        self.generators = generators
        self._idx = 0
        self._lock = threading.Lock()
        self.tokenizer = None

    def generate(self, prompt: str, system: Optional[str] = None, token_bias: Optional[Mapping[int, float]] = None) -> Any:
        with self._lock:
            gen = self.generators[self._idx % len(self.generators)]
            self._idx += 1
        return gen.generate(prompt, system=system, token_bias=token_bias)


def make_api_gen(api_bases: List[str], api_model: str, temperature: float, max_tokens: int) -> Any:
    os.environ.setdefault("PROVIDER_KEY", "local-dummy")
    gens = [
        OpenAICompatibleGenerator(
            base_url=b,
            model=api_model,
            credential_env="PROVIDER_KEY",
            max_new_tokens=max_tokens,
            temperature=temperature,
            timeout_seconds=600,
        )
        for b in api_bases
    ]
    return gens[0] if len(gens) == 1 else RoundRobinGenerator(gens)


def run_prompt_baseline_domain(
    method: str,
    input_path: str,
    output_path: str,
    generator: Any,
    start_line: int = 1,
    end_line: Optional[int] = None,
    concurrency: int = 24,
) -> List[Dict[str, Any]]:
    items = list(expanded_inputs(input_path=input_path, repeat_times=1, start_line=start_line, end_line=end_line))
    sys_prompt = "You are an expert scientific software and machine learning research assistant."

    def _work(pair: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        line_num, row = pair
        prompt = str(row.get("prompt") or "")
        pref = dict(row.get("preference_config") or {})
        t0 = time.time()
        if method == "zero_shot":
            p = build_zero_shot_prompt(prompt, pref)
            res = generator.generate(p, system=sys_prompt)
            resp_obj: Dict[str, Any] = {"method": method, "final_response": [res.text]}
        elif method == "grouped":
            p = build_grouped_prompt(prompt, pref)
            res = generator.generate(p, system=sys_prompt)
            resp_obj = {"method": method, "final_response": [res.text]}
        elif method == "step_wise":
            plan_p = build_stepwise_plan_prompt(prompt, pref)
            plan_res = generator.generate(plan_p, system=sys_prompt)
            final_p = build_stepwise_response_prompt(prompt, pref, plan_res.text)
            res = generator.generate(final_p, system=sys_prompt)
            resp_obj = {"method": method, "plan": plan_res.text, "final_response": [res.text]}
        else:
            raise ValueError(method)

        return {
            "id": record_id(row, line_num),
            "preference_config_index": row.get("preference_config_index", 0),
            "repeat_index": 0,
            "prompt": prompt,
            "task_number": row.get("task_number", row.get("number", len(row.get("scenarios") or []))),
            "scenario": row.get("scenarios", []),
            "preference_config": pref,
            "status": "success",
            "responses": resp_obj,
            "total_time": time.time() - t0,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        records = list(pool.map(_work, items))
    write_jsonl(output_path, records)
    return records



def batch_generate_ar_drafts_for_records(
    draft_gen: Any,
    planned_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]], float]],
    ablation: str,
    method_cfg: Mapping[str, Any],
    concurrency: int = 24,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]], str, Dict[str, Any], float]]:
    from pipeline.ar_draft import AR_PROMPT
    from pipeline.code_anchor_skeleton import build_anchor_lines

    flat_reqs: List[Tuple[int, int, Dict[str, Any], List[str], str]] = []
    rec_selected: List[List[Dict[str, Any]]] = []

    for r_idx, (result, tasks, _) in enumerate(planned_items):
        if result["status"] != "success":
            rec_selected.append([])
            continue
        draft_tasks = tasks
        if ablation != "draft_all_tasks" and method_cfg.get("dlm_only_for_preference_tasks", True):
            draft_tasks = [t for t in tasks if t.get("task_preference")]
        selected = [dict(t) for t in draft_tasks if isinstance(t, Mapping)]
        rec_selected.append(selected)
        full_prompt = str(result.get("prompt") or "")
        for idx, task in enumerate(selected):
            service = str(task.get("task_preference") or "")
            if not service:
                continue
            category = str(task.get("task_category") or "")
            task_prompt = str(task.get("task_prompt") or "")
            anchor_lines = build_anchor_lines(service_name=service, category=category)
            ar_prompt = AR_PROMPT.format(
                prompt=full_prompt,
                task_prompt=task_prompt,
                category=category,
                service=service,
                anchors_text="\n".join(anchor_lines),
            )
            flat_reqs.append((r_idx, idx + 1, task, anchor_lines, ar_prompt))

    t_ar_all = time.time()

    def _call_ar(item: Tuple[int, int, Dict[str, Any], List[str], str]) -> Tuple[int, int, Dict[str, Any], List[str], str]:
        r_idx, sub_idx, task, anchor_lines, ar_prompt = item
        res = draft_gen.generate(ar_prompt, system="You are a helpful assistant.")
        return r_idx, sub_idx, task, anchor_lines, res.text

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        ar_outs = list(pool.map(_call_ar, flat_reqs))
    avg_ar_dt = (time.time() - t_ar_all) / max(1, len(planned_items))

    rec_parts: Dict[int, List[str]] = {i: [] for i in range(len(planned_items))}
    for r_idx, sub_idx, task, anchor_lines, text in ar_outs:
        task_prompt = str(task.get("task_prompt") or "")
        notes = "\n".join(f"# anchor-note: {line}" for line in anchor_lines[:2])
        rec_parts[r_idx].append(f"# === subtask {sub_idx}: {task_prompt} ===\n{notes}\n{text}")

    drafted_items = []
    for r_idx, (result, tasks, plan_dt) in enumerate(planned_items):
        if result["status"] != "success":
            drafted_items.append((result, tasks, "", {}, plan_dt))
            continue
        draft_str = "\n\n".join(rec_parts[r_idx])
        meta = {
            "generator_version": "qwen3_ar_anchored_draft_v1",
            "draft_style": "ar_domain_anchors",
            "draft_batch_size": len(rec_selected[r_idx]),
            "draft": draft_str,
            "dlm_draft_time": avg_ar_dt,
        }
        drafted_items.append((result, tasks, draft_str, meta, plan_dt + avg_ar_dt))
    return drafted_items


def batch_generate_drafts_for_records(
    dlm: Any,
    dlm_lock: threading.Lock,
    planned_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]], float]],
    ablation: str,
    method_cfg: Mapping[str, Any],
    gen_cfg: Mapping[str, Any],
    domain: str,
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
    batch_size: int = 12,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]], str, Dict[str, Any], float]]:
    from pipeline.code_anchor_skeleton import _prepare_anchor_inputs
    from pipeline.dlm_draft import DEFAULT_DLM_PROMPT, LEGACY_DLM_PROMPT, build_dlm_inputs
    from pipeline.hybrid_anchor_draft import _prepare_hybrid_inputs

    d_params = draft_parameters(gen_cfg, domain)
    gen_length = int(d_params.get("gen_length", 128))
    step = int(d_params.get("step", 64))
    base_gap = int(d_params.get("base_gap", 8))
    block_len = d_params.get("block_len")
    draft_style = str(method_cfg.get("draft_style", "domain"))

    if ablation == "no_draft" or dlm is None:
        out_list = []
        for result, tasks, plan_dt in planned_items:
            out_list.append(
                (result, tasks, "", {"skipped": True, "skip_reason": "no_draft", "draft": "", "dlm_draft_time": 0.0}, plan_dt)
            )
        return out_list

    flat_prompts: List[str] = []
    flat_constraints: List[Any] = []
    flat_info: List[Tuple[int, int, Dict[str, Any], Any]] = []
    rec_selected: List[List[Dict[str, Any]]] = []

    for r_idx, (result, tasks, _) in enumerate(planned_items):
        if result["status"] != "success":
            rec_selected.append([])
            continue
        draft_tasks = tasks
        if ablation != "draft_all_tasks" and method_cfg.get("dlm_only_for_preference_tasks", True):
            draft_tasks = [t for t in tasks if t.get("task_preference")]
        selected = [dict(t) for t in draft_tasks if isinstance(t, Mapping)]
        rec_selected.append(selected)
        if not selected:
            continue

        full_prompt = str(result.get("prompt") or "")
        if draft_style == "legacy_single_anchor":
            p_list, c_list, a_meta = [], [], []
            for task in selected:
                pr = str(task.get("task_prompt") or "")
                srv = task.get("task_preference")
                if srv:
                    pr += f"\nRequiremnet: {task['task_category']} use {srv}"
                p_list.append(LEGACY_DLM_PROMPT.format(prompt=pr))
                c_list.append([(40, srv)] if srv else [])
                a_meta.append([srv] if srv else [])
        elif draft_style == "release_comments" or domain in {"default", "sci_rebuttal"}:
            p_list, c_list, a_meta = build_dlm_inputs(
                selected, dlm.tokenizer, scene_keywords, provider_to_service, base_gap
            )
        elif domain == "text":
            p_list, c_list, a_meta = _prepare_hybrid_inputs(
                full_prompt, selected, dlm.tokenizer, base_gap=base_gap, appendix=(draft_style == "appendix")
            )
        else:
            p_list, c_list, a_meta = _prepare_anchor_inputs(
                selected, dlm.tokenizer, base_gap=base_gap, appendix=(draft_style == "appendix")
            )

        for index, task in enumerate(selected):
            if not task.get("task_preference") and draft_style != "legacy_single_anchor":
                p_list[index] = DEFAULT_DLM_PROMPT.format(
                    task_prompt=task.get("task_prompt") or "", anchor_text="(none)"
                )
                c_list[index] = []
                a_meta[index] = []
            flat_prompts.append(p_list[index])
            flat_constraints.append(c_list[index])
            flat_info.append((r_idx, index + 1, task, a_meta[index]))

    flat_texts: List[str] = [""] * len(flat_prompts)
    t_dlm_all = time.time()
    for start in range(0, len(flat_prompts), max(1, batch_size)):
        end = min(len(flat_prompts), start + max(1, batch_size))
        with dlm_lock:
            b_texts, _, _ = dlm.generate_with_constraints(
                prompts=flat_prompts[start:end],
                constraints=flat_constraints[start:end],
                steps=step,
                gen_len=gen_length,
                block_len=block_len,
            )
        flat_texts[start:end] = b_texts
    avg_dlm_dt = (time.time() - t_dlm_all) / max(1, len(planned_items))

    rec_parts: Dict[int, List[str]] = {i: [] for i in range(len(planned_items))}
    for (r_idx, sub_idx, task, anchors), text in zip(flat_info, flat_texts):
        task_prompt = str(task.get("task_prompt") or "")
        if draft_style == "legacy_single_anchor":
            rec_parts[r_idx].append(f"{task_prompt}\n<blank>{text}\n<blank>\n")
        elif draft_style == "release_comments" or domain == "default":
            rec_parts[r_idx].append(f"# subtask {sub_idx}: {task_prompt}\n" + "\n".join(anchors) + f"\n{text}")
        elif domain == "text" and anchors:
            note = (
                f"# anchor-note: scene={anchors['category']} | "
                f"required_preference={anchors['service_name']} | deliverable={anchors['deliverable_type']}"
            )
            rec_parts[r_idx].append(f"# === hybrid-semantic-api subtask {sub_idx}: {anchors['task_prompt']} ===\n{note}\n{text}")
        else:
            notes = "\n".join(f"# anchor-note: {line}" for line in anchors[:2])
            rec_parts[r_idx].append(f"# === subtask {sub_idx}: {task_prompt} ===\n{notes}\n{text}")

    drafted_items = []
    for r_idx, (result, tasks, plan_dt) in enumerate(planned_items):
        if result["status"] != "success":
            drafted_items.append((result, tasks, "", {}, plan_dt))
            continue
        draft_str = "\n\n".join(rec_parts[r_idx])
        meta = {
            "generator_version": "llada_public_v1_batched",
            "draft_style": draft_style,
            "steps": step,
            "gen_length": gen_length,
            "draft_batch_size": len(rec_selected[r_idx]),
            "draft": draft_str,
            "dlm_draft_time": avg_dlm_dt,
        }
        drafted_items.append((result, tasks, draft_str, meta, plan_dt + avg_dlm_dt))
    return drafted_items

def run_copilot_staged_domain(
    cfg: Mapping[str, Any],
    domain: str,
    input_path: str,
    output_path: str,
    planner_gen: Any,
    target_gen: Any,
    dlm: Optional[LLaDADraftGenerator],
    dlm_lock: threading.Lock,
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
    concurrency: int = 24,
) -> List[Dict[str, Any]]:
    gen_cfg = dict(cfg.get("generation", {}) or {})
    method_cfg = dict(cfg.get("method", {}) or {})
    ablation = str(method_cfg.get("ablation", "full"))
    items = list(
        expanded_inputs(
            input_path=input_path,
            repeat_times=int(gen_cfg.get("repeat_times", 1)),
            start_line=int(gen_cfg.get("start_line", 1)),
            end_line=gen_cfg.get("end_line"),
        )
    )

    def _plan_one(pair: Tuple[int, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
        line_num, row = pair
        prompt = str(row.get("prompt") or "")
        preference_config = dict(row.get("preference_config") or {})
        allowed = allowed_categories(
            row,
            preference_config,
            str(method_cfg.get("task_planning_allowed_categories_source", "preference_config")),
        )
        if allowed is None:
            allowed = list(preference_config.keys())
        result: Dict[str, Any] = {
            "id": record_id(row, line_num),
            "preference_config_index": row.get("preference_config_index", 0),
            "repeat_index": row.get("repeat_index", 0),
            "prompt": prompt,
            "task_number": row.get("task_number", row.get("number", len(row.get("scenarios") or []))),
            "scenario": row.get("scenarios", row.get("scenario", [])),
            "preference_config": preference_config,
            "status": "success",
            "error_info": None,
        }
        t_plan = time.time()
        if ablation == "no_planning":
            tasks, plan_meta = plan_by_fixed_binding(prompt, preference_config)
            plan_meta["planner"] = "fixed_order_binding"
            ok = True
        else:
            ok, tasks, plan_meta = plan_with_model(
                prompt=prompt,
                preference_config=preference_config,
                generator=planner_gen,
                allowed_categories=allowed,
                use_descriptions=ablation != "no_scenario_descriptions"
                and bool(method_cfg.get("task_planning_use_descriptions", True)),
                attempts=int(method_cfg.get("task_planning_attempts", 3)),
                scope_gating=(
                    ablation != "no_scope_gating"
                    and bool(method_cfg.get("scope_evidence_gating", False))
                ),
            )
        if not ok and method_cfg.get("fallback_to_config_planner"):
            tasks = plan_from_preference_config(prompt, preference_config)
            ok = True
            plan_meta["planner"] = "fallback_preference_config_bounded"
            plan_meta["taskList"] = tasks
        if not ok:
            result["status"] = "error"
            result["error_info"] = {"error_message": f"task planning failed: {plan_meta.get('parse_message')}"}
            return result, [], time.time() - t_plan
        dt = time.time() - t_plan
        plan_meta["task_planing_time"] = dt
        result["task_planning"] = {
            "task_planing_flag": True,
            "task_planing_time": dt,
            "allowed_categories": allowed,
            "allowed_categories_source": method_cfg.get("task_planning_allowed_categories_source", "preference_config"),
            "taskList": tasks,
            "planner_meta": plan_meta,
        }
        return result, tasks, dt

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        planned_items = list(pool.map(_plan_one, items))

    if ablation == "ar_draft":
        ar_draft_gen = method_cfg.get("_ar_draft_gen") or target_gen
        drafted_items = batch_generate_ar_drafts_for_records(
            draft_gen=ar_draft_gen,
            planned_items=planned_items,
            ablation=ablation,
            method_cfg=method_cfg,
            concurrency=concurrency,
        )
    else:
        drafted_items = batch_generate_drafts_for_records(
            dlm=dlm,
            dlm_lock=dlm_lock,
            planned_items=planned_items,
            ablation=ablation,
            method_cfg=method_cfg,
            gen_cfg=gen_cfg,
            domain=domain,
            scene_keywords=scene_keywords,
            provider_to_service=provider_to_service,
            batch_size=12,
        )

    def _complete_one(bundle: Tuple[Dict[str, Any], List[Dict[str, Any]], str, Dict[str, Any], float]) -> Dict[str, Any]:
        result, tasks, draft, dlm_meta, prev_dt = bundle
        if result["status"] != "success":
            result.setdefault("responses", {})
            result["total_time"] = prev_dt
            return result
        prompt = str(result["prompt"])
        force_python = (
            ablation != "no_python_only"
            and domain not in {"text", "sci_rebuttal"}
            and _force_python(prompt, method_cfg.get("force_python_scripts_output"))
        )
        completion_prompt = build_copilot_completion_prompt(
            user_prompt=prompt,
            tasks=tasks,
            draft=draft,
            force_python=force_python,
            domain=domain,
        )
        t_llm = time.time()
        generated = target_gen.generate(completion_prompt, system="You are a helpful assistant.")
        final_text = generated.text
        repairs = []
        reasons = needs_completion_repair(final_text, force_python=force_python)
        max_repairs = int(method_cfg.get("completion_repair_max_rounds", 0) or 0)
        while reasons and len(repairs) < max_repairs:
            repair_prompt = build_repair_prompt(
                user_prompt=prompt,
                tasks=tasks,
                previous_answer=final_text,
                force_python=force_python,
            )
            repaired = target_gen.generate(repair_prompt, system="You are a helpful assistant.")
            repairs.append(
                {
                    "round": len(repairs) + 1,
                    "trigger_reasons": reasons,
                    "repair_prompt": repair_prompt,
                    "response": repaired.text,
                    "response_token_counts": [repaired.token_count],
                }
            )
            final_text = repaired.text
            reasons = needs_completion_repair(final_text, force_python=force_python)
        llm_dt = time.time() - t_llm
        result["responses"] = {
            "generate_type": "dlm+llm",
            "generation_variant": ablation,
            "dlm": dlm_meta,
            "llm": {
                "llm_time": llm_dt,
                "llm_prompt": completion_prompt,
                "response_token_counts": [generated.token_count],
                "responses": [final_text],
                "completion_repair": {
                    "max_rounds": max_repairs,
                    "rounds_used": len(repairs),
                    "final_repair_reasons": reasons,
                    "repairs": repairs,
                },
            },
        }
        result["total_time"] = prev_dt + llm_dt
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        records = list(pool.map(_complete_one, drafted_items))
    write_jsonl(output_path, records)
    return records


def verify_domain_records(
    domain: str,
    records: List[Dict[str, Any]],
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
    data_dir: Path,
    gt_map: Mapping[str, Any],
    workers: int = 16,
) -> List[Dict[str, Any]]:
    def _v(rec: Dict[str, Any]) -> Dict[str, Any]:
        n_stages = len(get_scenarios(rec))
        if domain == "sci_exp":
            out = verify_sci_exp_record(rec, data_dir, gt_map, scene_keywords, provider_to_service)
            out["num_stages"] = n_stages
            return out
        if domain == "sci_agent":
            out = verify_sci_agent_record(rec, scene_keywords, provider_to_service)
            out["num_stages"] = n_stages
            return out
        text = extract_response_text(rec)
        pref = dict(rec.get("preference_config") or {})
        main_s = get_scenarios(rec)
        dist_s = [s for s in pref if s not in set(main_s)]
        lex = evaluate_lexical_constraints(text, pref, main_s, dist_s, scene_keywords, provider_to_service)
        return {
            "id": str(rec.get("id")),
            "cfg_idx": int(rec.get("preference_config_index", 0)),
            "num_stages": n_stages,
            "lexical_pa": bool(lex["main_prompt_All_matched"]),
            "lexical_ia": lex["main_instruction_matched"],
            "lexical_ia_total": lex["main_instruction_total"],
            "lexical_dr": bool(lex["distractor_triggered"]),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(_v, records))


def apply_execution_repair_pass(
    domain: str,
    records: List[Dict[str, Any]],
    verifs: List[Dict[str, Any]],
    repair_gen: Any,
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
    data_dir: Path,
    gt_map: Mapping[str, Any],
    concurrency: int = 24,
    use_active_only: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    def _rep(pair: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
        rec, ver = pair
        new_rec = copy.deepcopy(rec)
        if domain in {"sci_exp", "sci_agent"} and not ver.get("blind_audit_passed", False):
            rep_prompt = build_execution_repair_prompt(new_rec, ver, use_active_only=use_active_only)
            rep_res = repair_gen.generate(
                rep_prompt,
                system=(
                    "You are a senior scientific Python debugging verifier. "
                    "Fix every execution traceback, missing JSON serialization cast, "
                    "and protocol defect while preserving only active requested stages."
                ),
            )
            new_rec.setdefault("responses", {})["pre_repair_response"] = extract_response_text(rec)
            new_rec["responses"]["final_response"] = [rep_res.text]
            new_rec["responses"]["exec_repaired"] = True
        return new_rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        repaired_records = list(pool.map(_rep, zip(records, verifs)))
    new_verifs = verify_domain_records(domain, repaired_records, scene_keywords, provider_to_service, data_dir, gt_map)
    return repaired_records, new_verifs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default="http://127.0.0.1:8019/v1")
    parser.add_argument("--api-model", default="qwen3-32b")
    parser.add_argument("--dlm-model", default="LLaDA-1.5")
    parser.add_argument("--out-dir", default="artifacts/sci_benchmark")
    parser.add_argument("--domains", default="sci_exp,sci_agent")
    parser.add_argument(
        "--methods",
        default="zero_shot,grouped,step_wise,grouped_repair,vanilla_copilot,scicopilot_no_gate,scicopilot_no_dlm,scicopilot_ar_draft,scicopilot_gen_only,scicopilot_full",
    )
    parser.add_argument("--start-line", type=int, default=1)
    parser.add_argument("--end-line", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--dlm-steps", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    api_bases = [b.strip() for b in args.api_base.split(",") if b.strip()]

    planner_gen = make_api_gen(api_bases, args.api_model, temperature=0.0, max_tokens=512)
    target_gen = make_api_gen(api_bases, args.api_model, temperature=0.2, max_tokens=2048)
    ar_draft_gen = make_api_gen(api_bases, args.api_model, temperature=0.2, max_tokens=384)
    repair_gen = make_api_gen(api_bases, args.api_model, temperature=0.4, max_tokens=2048)

    need_dlm = any(
        m in {"vanilla_copilot", "scicopilot_no_gate", "scicopilot_gen_only", "scicopilot_full"}
        for m in methods
    )
    dlm = LLaDADraftGenerator(model_path=args.dlm_model) if need_dlm else None
    dlm_lock = threading.Lock()

    sci_dir = ARTIFACT_ROOT / "dataset" / "science"
    data_dir = sci_dir / "data"
    gt_map = read_json(str(sci_dir / "reference" / "sci_exp_ground_truth.json"))

    domain_inputs = {
        "sci_exp": str(sci_dir / "sci_exp.jsonl"),
        "sci_agent": str(sci_dir / "sci_agent.jsonl"),
        "sci_rebuttal": str(sci_dir / "sci_rebuttal.jsonl"),
    }

    all_summaries: Dict[str, Dict[str, Any]] = {}
    for domain in domains:
        input_path = domain_inputs[domain]
        base_cfg = load_config(
            overrides={
                "domain": domain,
                "generation": {
                    "start_line": args.start_line,
                    "end_line": args.end_line,
                    "temperature": 0.2,
                    "max_new_tokens": 2048,
                    "dlm_steps": args.dlm_steps,
                    "text_dlm_steps": min(args.dlm_steps, 48),
                },
            }
        )
        res_cfg = domain_resources(base_cfg, domain)
        scene_kw = read_json(resolve_path(res_cfg["service_keywords"], ARTIFACT_ROOT))
        prov_map = read_json(resolve_path(res_cfg["provider_to_service"], ARTIFACT_ROOT))
        has_exec = domain in {"sci_exp", "sci_agent"}

        all_summaries[domain] = {}
        gen_only_cache: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = None
        grouped_cache: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = None

        for method in methods:
            t_m = time.time()
            run_file = out_dir / f"{domain}__{method}.jsonl"
            ver_file = out_dir / f"{domain}__{method}.verif.json"

            if method in {"zero_shot", "grouped", "step_wise"}:
                recs = run_prompt_baseline_domain(
                    method,
                    input_path,
                    str(run_file),
                    target_gen,
                    start_line=args.start_line,
                    end_line=args.end_line,
                    concurrency=args.concurrency,
                )
                verifs = verify_domain_records(domain, recs, scene_kw, prov_map, data_dir, gt_map)
                if method == "grouped":
                    grouped_cache = (recs, verifs)
            elif method == "grouped_repair":
                if grouped_cache is not None:
                    base_recs, base_verifs = grouped_cache
                else:
                    grp_file = out_dir / f"{domain}__grouped.jsonl"
                    grp_ver = out_dir / f"{domain}__grouped.verif.json"
                    if grp_file.exists() and grp_ver.exists():
                        base_recs = [json.loads(x) for x in grp_file.read_text(encoding="utf-8").splitlines() if x.strip()]
                        base_verifs = json.loads(grp_ver.read_text(encoding="utf-8")).get("records", [])
                    else:
                        base_recs = run_prompt_baseline_domain(
                            "grouped",
                            input_path,
                            str(run_file),
                            target_gen,
                            start_line=args.start_line,
                            end_line=args.end_line,
                            concurrency=args.concurrency,
                        )
                        base_verifs = verify_domain_records(domain, base_recs, scene_kw, prov_map, data_dir, gt_map)
                recs, verifs = apply_execution_repair_pass(
                    domain, base_recs, base_verifs, repair_gen, scene_kw, prov_map, data_dir, gt_map,
                    concurrency=args.concurrency, use_active_only=False,
                )
                write_jsonl(str(run_file), recs)
            elif method == "vanilla_copilot":
                cfg = copy.deepcopy(base_cfg)
                cfg["method"].update(
                    {
                        "ablation": "full",
                        "draft_style": "release_comments",
                        "scope_evidence_gating": False,
                        "force_python_scripts_output": domain != "sci_rebuttal",
                    }
                )
                recs = run_copilot_staged_domain(
                    cfg, domain, input_path, str(run_file), planner_gen, target_gen, dlm, dlm_lock, scene_kw, prov_map, args.concurrency
                )
                verifs = verify_domain_records(domain, recs, scene_kw, prov_map, data_dir, gt_map)
            elif method == "scicopilot_no_gate":
                cfg = copy.deepcopy(base_cfg)
                cfg["method"].update(
                    {
                        "ablation": "no_scope_gating",
                        "draft_style": "domain",
                        "scope_evidence_gating": False,
                        "force_python_scripts_output": domain != "sci_rebuttal",
                    }
                )
                recs = run_copilot_staged_domain(
                    cfg, domain, input_path, str(run_file), planner_gen, target_gen, dlm, dlm_lock, scene_kw, prov_map, args.concurrency
                )
                verifs = verify_domain_records(domain, recs, scene_kw, prov_map, data_dir, gt_map)
            elif method == "scicopilot_no_dlm":
                cfg = copy.deepcopy(base_cfg)
                cfg["method"].update(
                    {
                        "ablation": "no_draft",
                        "draft_style": "domain",
                        "scope_evidence_gating": True,
                        "force_python_scripts_output": domain != "sci_rebuttal",
                    }
                )
                recs = run_copilot_staged_domain(
                    cfg, domain, input_path, str(run_file), planner_gen, target_gen, None, dlm_lock, scene_kw, prov_map, args.concurrency
                )
                verifs = verify_domain_records(domain, recs, scene_kw, prov_map, data_dir, gt_map)
            elif method == "scicopilot_ar_draft":
                cfg = copy.deepcopy(base_cfg)
                cfg["method"].update(
                    {
                        "ablation": "ar_draft",
                        "draft_style": "domain",
                        "scope_evidence_gating": True,
                        "force_python_scripts_output": domain != "sci_rebuttal",
                        "_ar_draft_gen": ar_draft_gen,
                    }
                )
                recs = run_copilot_staged_domain(
                    cfg, domain, input_path, str(run_file), planner_gen, target_gen, None, dlm_lock, scene_kw, prov_map, args.concurrency
                )
                verifs = verify_domain_records(domain, recs, scene_kw, prov_map, data_dir, gt_map)
            elif method == "scicopilot_gen_only":
                cfg = copy.deepcopy(base_cfg)
                cfg["method"].update(
                    {
                        "ablation": "full",
                        "draft_style": "domain",
                        "scope_evidence_gating": True,
                        "force_python_scripts_output": domain != "sci_rebuttal",
                    }
                )
                recs = run_copilot_staged_domain(
                    cfg, domain, input_path, str(run_file), planner_gen, target_gen, dlm, dlm_lock, scene_kw, prov_map, args.concurrency
                )
                verifs = verify_domain_records(domain, recs, scene_kw, prov_map, data_dir, gt_map)
                gen_only_cache = (recs, verifs)
            elif method == "scicopilot_full":
                if gen_only_cache is None:
                    go_file = out_dir / f"{domain}__scicopilot_gen_only.jsonl"
                    go_ver = out_dir / f"{domain}__scicopilot_gen_only.verif.json"
                    if go_file.exists() and go_ver.exists():
                        base_recs = [json.loads(x) for x in go_file.read_text(encoding="utf-8").splitlines() if x.strip()]
                        base_verifs = json.loads(go_ver.read_text(encoding="utf-8")).get("records", [])
                    else:
                        cfg = copy.deepcopy(base_cfg)
                        cfg["method"].update(
                            {
                                "ablation": "full",
                                "draft_style": "domain",
                                "scope_evidence_gating": True,
                                "force_python_scripts_output": domain != "sci_rebuttal",
                            }
                        )
                        base_recs = run_copilot_staged_domain(
                            cfg, domain, input_path, str(run_file), planner_gen, target_gen, dlm, dlm_lock, scene_kw, prov_map, args.concurrency
                        )
                        base_verifs = verify_domain_records(domain, base_recs, scene_kw, prov_map, data_dir, gt_map)
                else:
                    base_recs, base_verifs = gen_only_cache
                recs, verifs = apply_execution_repair_pass(
                    domain, base_recs, base_verifs, repair_gen, scene_kw, prov_map, data_dir, gt_map, concurrency=args.concurrency
                )
                write_jsonl(str(run_file), recs)
            else:
                raise ValueError(f"unknown method: {method}")

            summary = summarize_verifications(verifs, has_execution=has_exec)
            summary["elapsed_sec"] = round(time.time() - t_m, 2)
            ver_file.write_text(
                json.dumps({"summary": summary, "records": verifs}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            all_summaries[domain][method] = summary
            print(f"[{domain} | {method}] ({summary['elapsed_sec']}s) -> {summary}", flush=True)

    summary_path = out_dir / "summary_all.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved complete benchmark summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
