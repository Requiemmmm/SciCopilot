"""Autoregressive draft replacement with the original service-token boost."""

from __future__ import annotations

import math

from .code_anchor_skeleton import build_anchor_lines

AR_PROMPT = """You are the draft module inside a preference-controlled coding pipeline.

Generate ONLY a compact draft skeleton for the single subtask below. This draft will be passed to a separate final completion model, so do not produce the final answer.

Rules:
- Return ONLY a single fenced ```python``` code block.
- Include the required anchor lines/snippets exactly inside the code block.
- Preserve the required service name exactly: {service}
- Do not substitute another cloud provider or service.
- Keep unresolved implementation details as <blank>.
- Keep the draft compact.

Original user task:
{prompt}

Subtask:
{task_prompt}

Scene: {category}
Required service: {service}

Required anchor lines/snippets:
{anchors_text}

Draft skeleton:
"""


def generate_ar_draft(target, prompt, tasks, max_new_tokens=384, boost_factor=2.0):
    if getattr(target, "tokenizer", None) is None:
        raise ValueError("The AR draft requires a local target model for service-token bias.")
    parts, prompts, anchor_meta, token_counts = [], [], [], []
    for task in tasks:
        service = task.get("task_preference")
        if not service:
            continue
        index = len(parts) + 1
        task_prompt = task.get("task_prompt") or ""
        category = task.get("task_category") or ""
        anchor_lines = build_anchor_lines(service, category)
        ar_prompt = AR_PROMPT.format(
            prompt=prompt, task_prompt=task_prompt, category=category,
            service=service, anchors_text="\n".join(anchor_lines),
        )
        token_ids = {
            token
            for phrase in (service, service.lower())
            for token in target.tokenizer.encode(phrase, add_special_tokens=False)
        }
        bias = {token: math.log(boost_factor) for token in sorted(token_ids)}
        response = target.generate(
            ar_prompt, system="You are a helpful assistant.", token_bias=bias, max_new_tokens=max_new_tokens,
        )
        parts.append(
            f"# === ar-constrained subtask {index}: {task_prompt} ===\n"
            f"# anchor-note: scene={category} | required_service={service}\n{response.text}"
        )
        prompts.append(ar_prompt)
        anchor_meta.append({"anchor_lines": anchor_lines, "num_boosted_tokens": len(bias)})
        token_counts.append(response.token_count)
    draft = "\n\n".join(parts)
    return draft, {
        "generator_version": "copilot_ar_constrained_draft_v1",
        "draft_batch_size": len(parts),
        "draft_prompt": prompts,
        "anchor_meta": anchor_meta,
        "response_token_counts": token_counts,
        "draft": draft,
    }
