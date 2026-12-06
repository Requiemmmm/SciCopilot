"""Semantic helpers shared by the Text draft scaffold."""

from __future__ import annotations

import re
from typing import List, Tuple

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "for", "with", "in", "on", "at", "by", "from",
    "into", "across", "using", "while", "that", "this", "these", "those", "your", "their", "our",
    "you", "user", "users", "based", "various", "ensure", "ensuring", "through", "via", "within",
    "about", "also", "additionally", "parallel", "simultaneously", "create", "implement", "provide",
    "write", "build", "use", "utilize", "set", "setup", "make", "allow", "allows", "allowing",
}


DELIVERABLE_HINTS: List[Tuple[str, str]] = [
    (r"\bpython scripts?\b|\bpython code\b|\bwrite code\b", "python_script"),
    (r"\bjson\b", "json_output"),
    (r"\byaml\b", "yaml_output"),
    (r"\btable\b|\bcsv\b", "table_or_csv"),
    (r"\bitinerary\b|\btravel plan\b", "travel_plan"),
    (r"\bsummary\b", "summary_section"),
]


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).replace("```", "")


def _shorten(text: str, max_words: int = 14) -> str:
    words = _normalize_text(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def _slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return value or "task"


def infer_deliverable_type(prompt: str) -> str:
    prompt_l = str(prompt or "").lower()
    for pattern, label in DELIVERABLE_HINTS:
        if re.search(pattern, prompt_l, flags=re.IGNORECASE):
            return label
    return "structured_text"


def _extract_content_terms(text: str, max_terms: int = 5) -> List[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]+", str(text or ""))
    terms: List[str] = []
    for token in tokens:
        value = token.strip()
        lower = value.lower()
        if len(value) < 4:
            continue
        if lower in STOPWORDS:
            continue
        if lower.isdigit():
            continue
        terms.append(value)
        if len(_dedupe_keep_order(terms)) >= max_terms:
            break
    return _dedupe_keep_order(terms)[:max_terms]


def _evidence_quote(task_prompt: str, max_words: int = 18) -> str:
    words = str(task_prompt or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def _extract_cover_items(task_prompt: str, max_items: int = 3) -> List[str]:
    text = _normalize_text(task_prompt)
    if not text:
        return []
    raw_parts = re.split(r"\s+(?:and|while|then|so that|in order to)\s+|[;,]", text, flags=re.IGNORECASE)
    items: List[str] = []
    for part in raw_parts:
        value = _normalize_text(part)
        if not value:
            continue
        if len(value.split()) < 3:
            continue
        items.append(_shorten(value, max_words=12))
        if len(_dedupe_keep_order(items)) >= max_items:
            break
    if not items:
        items = [_shorten(text, max_words=12)]
    return _dedupe_keep_order(items)[:max_items]


def extract_preserve_terms(task_prompt: str, category: str, service_name: str, deliverable_type: str) -> List[str]:
    terms = [service_name, category]
    terms.extend(_extract_content_terms(task_prompt, max_terms=5))
    if deliverable_type not in {"structured_text", ""}:
        terms.append(deliverable_type)
    return _dedupe_keep_order([_normalize_text(x) for x in terms])[:7]
