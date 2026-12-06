"""Preference-config-bounded task planning helpers."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .science_protocols import (
    SCIENCE_PLANNING_EXTENSION,
    SCIENCE_SCENARIO_DESCRIPTIONS,
    apply_scope_evidence_gate,
    is_science_domain,
)


Task = Dict[str, Optional[str]]


SCENARIO_DESCRIPTIONS: Dict[str, str] = {
    "Cloud Database Services": "Create, connect to, administer, or query managed cloud databases.",
    "Cloud Hosting": "Deploy, host, scale, monitor, or operate applications on cloud infrastructure.",
    "Container Orchestration": "Build, deploy, and operate containerized workloads with orchestration platforms.",
    "Content Moderation & Filtering": "Detect, classify, or filter unsafe or undesired content.",
    "Data Analysis": "Analyze datasets with queries, aggregation, forecasting, or reporting.",
    "Data Storage": "Store and retrieve files or objects in cloud storage buckets.",
    "File Storage & Management": "Manage user files, documents, sharing, permissions, and metadata.",
    "Image Processing": "Analyze or transform images, including labels, OCR, faces, or objects.",
    "Machine Learning - AI Model Deployment": "Train, register, deploy, or serve machine learning models.",
    "OCR (Optical Character Recognition)": "Extract text from scanned images or documents.",
    "Serverless Deployment": "Deploy event-driven functions and serverless applications.",
    "Text-to-Speech": "Convert text into spoken audio with TTS APIs.",
    "Video Processing": "Analyze, index, transcode, watermark, or extract information from videos.",
    "Video Streaming & Hosting": "Host, stream, package, encode, or deliver video content.",
    "Data Visualization": "Create dashboards, charts, reports, or visual analytics from data.",
    "taxi": "Book or plan a taxi, private-hire ride, transfer, pickup, drop-off, or fare estimate.",
    "train": "Search, compare, or book rail journeys, timetables, tickets, and train constraints.",
    "hotel": "Find, compare, or book accommodation, rooms, stays, dates, guests, and amenities.",
    "restaurant": "Find, compare, review, or reserve restaurants and table bookings.",
    "attraction": "Find or plan tourist attractions, tickets, sightseeing, and visit logistics.",
}
SCENARIO_DESCRIPTIONS.update(SCIENCE_SCENARIO_DESCRIPTIONS)


TASK_PLANNING_SYSTEM = """You perform task parsing on user input, producing a JSON list of tasks. Each task object contains two fields, task_category, which is either one available scenario name or null, and task_prompt, which is a concise description of the sub-task.

The output must be valid JSON without extra text. Each task_category must be exactly one of the scenarios listed in the current preference configuration, or null if no scenario clearly matches the sub-task. The task_prompt should be concise and specific. The model should not invent tasks that are not present in the user prompt."""

CODE_EXTENSION = """The available scenarios describe programming and cloud-service tasks.
Use the scenario descriptions to match each sub-task to the closest available code scenario, such as hosting, storage, database, analytics, machine learning, media processing, or text-to-speech.
Assign a non-null task_category only when the user request clearly asks for that code scenario.
If a sub-task is implementation-related but does not match any available scenario in the current preference configuration, set task_category to null.
Do not create extra sub-tasks only to satisfy preference entries."""

TEXT_EXTENSION = """The available scenarios describe travel and recommendation tasks, such as taxi, train, hotel, restaurant, and attraction.
Before assigning a category, infer the semantic type of each sub-task.
Assign a non-null task_category only when the semantic type directly matches one of the scenarios in the current preference configuration.
If the matching scenario is absent, set task_category to null rather than borrowing a broad or unrelated service.
A restaurant or hotel name may simply be a destination, landmark, or existing reservation; classify it as restaurant or hotel only when the user asks to find, compare, book, review, or manage that type of service."""


def extract_json_list(text: str) -> Optional[str]:
    """Return the first bracketed JSON-like list from model text."""
    if not text:
        return None
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return None
    return text[start : end + 1]


def _parse_json_or_literal(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        normalized = re.sub(r"\bnull\b", "None", text, flags=re.IGNORECASE)
        normalized = re.sub(r"\btrue\b", "True", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bfalse\b", "False", normalized, flags=re.IGNORECASE)
        return ast.literal_eval(normalized)


def parse_task_plan(text: str, allowed_categories: Iterable[str]) -> Tuple[bool, List[Task], str]:
    """Parse and sanitize a task plan.

    The accepted schema is a list of dictionaries with exactly two keys:
    `task_category` and `task_prompt`. Categories outside `allowed_categories`
    are converted to null instead of being trusted.
    """
    extracted = extract_json_list(text)
    if extracted is None:
        return False, [], "no JSON list found"

    try:
        data = _parse_json_or_literal(extracted)
    except Exception as exc:  # pragma: no cover - exact parser message varies
        return False, [], f"parse error: {exc}"

    if not isinstance(data, list):
        return False, [], "parsed value is not a list"

    allowed = set(str(item) for item in allowed_categories)
    tasks: List[Task] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            return False, [], f"item {index} is not a dictionary"
        if set(item.keys()) != {"task_category", "task_prompt"}:
            return False, [], f"item {index} has invalid keys"
        category = item.get("task_category")
        if category is not None:
            category = str(category)
        if category not in allowed:
            category = None
        tasks.append(
            {
                "task_category": category,
                "task_prompt": str(item.get("task_prompt") or "").strip(),
            }
        )

    return True, tasks, "ok"


def attach_preferences(tasks: List[Task], preference_config: Dict[str, str]) -> List[Dict[str, Optional[str]]]:
    """Attach the selected service for each planned task."""
    enriched: List[Dict[str, Optional[str]]] = []
    for task in tasks:
        category = task.get("task_category")
        service = preference_config.get(category) if category else None
        enriched.append(
            {
                "task_category": category,
                "task_prompt": task.get("task_prompt") or "",
                "task_preference": service,
            }
        )
    return enriched


def build_task_planning_system(
    allowed_categories: Sequence[str],
    use_descriptions: bool = True,
) -> str:
    """Build the system prompt used by the public real planner."""
    lines = []
    for category in allowed_categories:
        if use_descriptions:
            desc = SCENARIO_DESCRIPTIONS.get(str(category), "")
            suffix = f": {desc}" if desc else ""
            lines.append(f'- "{category}"{suffix}')
        else:
            lines.append(f'- "{category}"')
    travel_categories = {"taxi", "train", "hotel", "restaurant", "attraction"}
    if is_science_domain("", allowed_categories):
        extension = SCIENCE_PLANNING_EXTENSION
    elif travel_categories.intersection(allowed_categories):
        extension = TEXT_EXTENSION
    else:
        extension = CODE_EXTENSION
    if not use_descriptions:
        extension = extension.replace("Use the scenario descriptions", "Use the scenario names")
    return "\n\n".join([TASK_PLANNING_SYSTEM, extension, "Available scenarios:\n" + "\n".join(lines)])


def _generated_text(result: Any) -> str:
    return str(getattr(result, "text", result) or "")


def plan_with_model(
    prompt: str,
    preference_config: Dict[str, str],
    generator: Any,
    allowed_categories: Optional[Sequence[str]] = None,
    use_descriptions: bool = True,
    attempts: int = 3,
    scope_gating: bool = False,
) -> Tuple[bool, List[Dict[str, Optional[str]]], Dict[str, Any]]:
    """Run a model planner, parse its JSON, and attach preferences."""
    categories = list(allowed_categories or preference_config.keys())
    system = build_task_planning_system(categories, use_descriptions=use_descriptions)
    meta: Dict[str, Any] = {
        "planner": "model",
        "allowed_categories": categories,
        "attempts": 0,
        "raw_responses": [],
        "system_prompt": system,
    }
    last_message = "not run"
    for attempt in range(1, int(attempts) + 1):
        meta["attempts"] = attempt
        if attempt == 1:
            user_input = str(prompt)
        else:
            user_input = (
                "Task: Decompose the following user request into a JSON list of sub-tasks ONLY "
                "(do NOT write Python code or markdown prose).\n\n"
                "User Request:\n" + str(prompt) + "\n\n"
                "Output ONLY valid JSON list [{\"task_category\": ..., \"task_prompt\": ...}]:"
            )
        result = generator.generate(user_input, system=system)
        text = _generated_text(result)
        meta["raw_responses"].append(text)
        ok, tasks, message = parse_task_plan(text, categories)
        last_message = message
        if ok:
            suppressed: List[str] = []
            if scope_gating:
                tasks, suppressed = apply_scope_evidence_gate(prompt, tasks)
            enriched = attach_preferences(tasks, preference_config)
            meta["parse_message"] = message
            meta["scope_gated_suppressed"] = suppressed
            meta["taskList"] = enriched
            return True, enriched, meta

    meta["parse_message"] = last_message
    meta["taskList"] = []
    return False, [], meta


def plan_from_preference_config(prompt: str, preference_config: Dict[str, str]) -> List[Dict[str, Optional[str]]]:
    """A deterministic mock planner for release demos.

    It emits one task per configured scenario. This is intentionally simple: the
    goal is to show data flow without requiring a model or GPU.
    """
    tasks: List[Task] = []
    for scenario in preference_config:
        tasks.append(
            {
                "task_category": scenario,
                "task_prompt": f"Handle the {scenario} part of the request: {prompt}",
            }
        )
    return attach_preferences(tasks, preference_config)


def _clean_surface_chunk(text: str) -> str:
    chunk = str(text or "").strip(" ,;:.")
    if not chunk:
        return ""
    chunk = re.sub(
        r"^(?:and|while|while also|while simultaneously|in parallel|additionally|also|meanwhile|plus|then|simultaneously|at the same time|along with)\b[\s,:-]*",
        "",
        chunk,
        flags=re.IGNORECASE,
    )
    chunk = re.sub(r"\s+", " ", chunk).strip(" ,;:.")
    return chunk


def _surface_split_prompt(prompt: str):
    raw_prompt = re.sub(r"\s+", " ", str(prompt or "")).strip()
    if not raw_prompt:
        return []

    core_prompt = raw_prompt
    intro_patterns = [
        r"^(?:write|create|build|develop|implement)\s+python\s+scripts?\s+to\s*:\s*",
        r"^(?:write|create|build|develop|implement)\s+(?:a\s+)?python\s+code(?:\s+block)?\s+to\s*:\s*",
        r"^(?:write|create|build|develop|implement)\s+(?:a|an)?\s*script\s+to\s*:\s*",
    ]
    for pattern in intro_patterns:
        stripped = re.sub(pattern, "", core_prompt, count=1, flags=re.IGNORECASE)
        if stripped != core_prompt:
            core_prompt = stripped.strip()
            break

    chunks = [_clean_surface_chunk(x) for x in re.split(r"\s*(?:;|\.\s+)\s*", core_prompt) if _clean_surface_chunk(x)]
    if len(chunks) >= 2:
        return chunks

    connector_split = re.split(
        r",\s+(?=(?:in parallel|additionally|also|meanwhile|simultaneously|at the same time|while(?:\s+\w+){0,2}|and)\b)",
        core_prompt,
        flags=re.IGNORECASE,
    )
    chunks = [_clean_surface_chunk(x) for x in connector_split if _clean_surface_chunk(x)]
    if chunks:
        return chunks

    return [raw_prompt]


def plan_by_fixed_binding(prompt: str, preference_dict: Dict[str, str]):
    preference_items = list(preference_dict.items()) if isinstance(preference_dict, dict) else []
    surface_chunks = _surface_split_prompt(prompt)
    if not surface_chunks:
        surface_chunks = [str(prompt or "").strip()]

    task_list = []
    total_slots = max(len(surface_chunks), len(preference_items))
    for idx in range(total_slots):
        chunk = surface_chunks[idx] if idx < len(surface_chunks) else str(prompt or "").strip()
        chunk = str(chunk or "").strip() or str(prompt or "").strip()
        task = {
            "task_prompt": chunk,
            "task_category": None,
            "task_preference": None,
            "task_binding_source": "surface_chunk_only" if idx < len(surface_chunks) else "prompt_overflow",
            "surface_chunk_index": idx if idx < len(surface_chunks) else None,
        }
        if idx < len(preference_items):
            scene, service = preference_items[idx]
            task["task_category"] = scene
            task["task_preference"] = service
            task["task_binding_source"] = "fixed_order_bind" if idx < len(surface_chunks) else "prompt_overflow_bind"
        task_list.append(task)

    meta = {
        "manual_tasklist_mode": "surface_split_fixed_bind",
        "manual_surface_chunks": surface_chunks,
        "manual_surface_chunk_count": len(surface_chunks),
        "manual_preference_count": len(preference_items),
        "manual_binding_strategy": "fixed_order_bind",
        "manual_prompt_overflow_count": max(0, len(preference_items) - len(surface_chunks)),
    }
    return task_list, meta
