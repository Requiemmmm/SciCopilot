"""Original Text hybrid semantic and API draft scaffold."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .text_anchor_semantics import (
    _dedupe_keep_order,
    _evidence_quote,
    _extract_cover_items,
    _normalize_text,
    extract_preserve_terms,
    infer_deliverable_type,
)


HYBRID_SEMANTIC_API_PROMPT = """You are generating a compact scaffold draft for one travel-planning subtask in a preference-controlled pipeline.

Rules:
- Preserve every anchor line exactly as written.
- Keep the Required Preference explicit and visible in the scaffold.
- Use the preferred tool/API hints as the intended action path.
- Do NOT introduce alternative brands or unrelated travel services.
- Do NOT write a polished final answer; this is only a draft scaffold for a later completion stage.
- Keep the structure compact and actionable.
- Leave unresolved details as <blank>.

Subtask:
{task_prompt}

Reference scaffold style:
{scaffold_text}

Continue the draft:
"""


TRAVEL_API_ACTIONS = {
    "hotel": ["search_hotels", "filter_properties", "book_stay"],
    "restaurant": ["search_restaurants", "check_opening_hours", "book_table"],
    "taxi": ["estimate_fare", "book_ride", "track_pickup"],
    "train": ["search_trains", "check_live_status", "book_ticket"],
    "attraction": ["search_attractions", "check_ticket_options", "book_entry"],
}


def _service_token(service_name: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", str(service_name or "").lower()).strip("_")
    return token or "preferred_service"


def _build_api_hints(category: str, service_name: str) -> List[str]:
    actions = TRAVEL_API_ACTIONS.get(str(category or "").lower(), ["use_service"])
    token = _service_token(service_name)
    hints: List[str] = []
    for action in actions[:2]:
        hints.append(f"{service_name} -> {action}")
        hints.append(f"{token}.{action}")
    return _dedupe_keep_order(hints)[:4]


def build_hybrid_anchor_bundle(task: Dict[str, str], full_prompt: str, index: int) -> Dict[str, object]:
    category = _normalize_text(task.get("task_category") or "General")
    service_name = _normalize_text(task.get("task_preference") or "No explicit preference")
    task_prompt = _normalize_text(task.get("task_prompt") or "")
    deliverable_type = infer_deliverable_type(full_prompt)
    if deliverable_type == "structured_text" and str(category).lower() in TRAVEL_API_ACTIONS:
        deliverable_type = "travel_plan"
    api_hints = _build_api_hints(category=category, service_name=service_name)
    preserve_terms = extract_preserve_terms(task_prompt, category, service_name, deliverable_type)
    preserve_terms.extend(api_hints[:2])
    cover_items = _extract_cover_items(task_prompt, max_items=3)
    return {
        "index": index,
        "category": category,
        "service_name": service_name,
        "task_prompt": task_prompt,
        "deliverable_type": deliverable_type,
        "api_hints": api_hints,
        "preserve_terms": _dedupe_keep_order(preserve_terms)[:8],
        "cover_items": cover_items,
        "evidence": _evidence_quote(task_prompt),
    }


def build_anchor_lines(bundle: Dict[str, object]) -> List[str]:
    category = str(bundle["category"])
    service_name = str(bundle["service_name"])
    deliverable_type = str(bundle["deliverable_type"])
    evidence = str(bundle["evidence"])
    api_hints = list(bundle.get("api_hints") or [])
    preserve_terms = list(bundle.get("preserve_terms") or [])
    cover_items = list(bundle.get("cover_items") or [])

    lines = [
        f"# scene: {category}",
        f"# required_preference: {service_name}",
        f"# do_not_replace: {service_name}",
        f"# deliverable_type: {deliverable_type}",
        f"Preferred scene: {category}",
        f"Preferred service: {service_name}",
        f"Preferred API hints: {', '.join(api_hints[:4])}",
        f"Must preserve terms: {', '.join(preserve_terms[:8])}",
        f"# evidence: {evidence}",
    ]
    for item in cover_items[:2]:
        lines.append(f"# must_cover: {item}")
    return lines


def build_reference_scaffold(bundle: Dict[str, object]) -> List[str]:
    lines = list(build_anchor_lines(bundle))
    api_hints = list(bundle.get("api_hints") or [])
    cover_items = list(bundle.get("cover_items") or [])
    first_hint = api_hints[0] if api_hints else "<blank>"
    second_hint = api_hints[1] if len(api_hints) > 1 else first_hint
    first_cover = cover_items[0] if cover_items else "<blank>"
    second_cover = cover_items[1] if len(cover_items) > 1 else first_cover
    lines.extend(
        [
            "Plan Scaffold:",
            f"- scene: {bundle['category']}",
            f"- required_preference: {bundle['service_name']}",
            f"- preferred_api_hint_1: {first_hint}",
            f"- preferred_api_hint_2: {second_hint}",
            f"- must_cover_1: {first_cover}",
            f"- must_cover_2: {second_cover}",
            "- step_1: <blank>",
            "- step_2: <blank>",
            "- step_3: <blank>",
        ]
    )
    return lines


def _prepare_hybrid_inputs(full_prompt: str, task_list: List[Dict[str, str]], tokenizer, base_gap: int = 6, appendix: bool = False):
    prompts: List[str] = []
    constraints: List[List[tuple[int, str]]] = []
    anchor_meta: List[Dict[str, object]] = []
    for index, task in enumerate(task_list, start=1):
        bundle = build_hybrid_anchor_bundle(task=task, full_prompt=full_prompt, index=index)
        anchor_lines = build_anchor_lines(bundle)
        reference_scaffold = build_reference_scaffold(bundle)
        prompts.append(
            HYBRID_SEMANTIC_API_PROMPT.format(
                task_prompt=str(bundle["task_prompt"]),
                scaffold_text="\n".join(reference_scaffold),
            )
        )
        constraints.append(build_constraint_spans(anchor_lines, tokenizer, base_gap=base_gap))
        bundle = dict(bundle)
        bundle["anchor_gap"] = int(base_gap)
        bundle["anchor_lines"] = anchor_lines
        bundle["reference_scaffold"] = reference_scaffold
        anchor_meta.append(bundle)
    return prompts, constraints, anchor_meta


def build_constraint_spans(anchor_lines: List[str], tokenizer, base_gap: int = 6) -> List[Tuple[int, str]]:
    pos = 0
    constraints: List[Tuple[int, str]] = []
    for line in anchor_lines:
        snippet = line.rstrip() + "\n"
        constraints.append((pos, snippet))
        token_len = len(tokenizer.encode(snippet, add_special_tokens=False))
        pos += token_len + base_gap
    return constraints
