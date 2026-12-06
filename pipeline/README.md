# Pipeline

SciCOPILOT implementation. The runtime is organized around four stages:

1. **Scope & evidence gated planning** - decompose a multi-stage instruction into
   atomic sub-tasks, bind each to the evidence-aligned configuration and gate
   out unrequested distractor operators.
2. **Protocol-anchored diffusion drafting** - pin immutable, leakage-free
   protocol signatures and tool-call contracts at fixed mask positions, then
   denoise around them with the 8B bidirectional diffusion model `LLaDA-1.5`.
3. **Target-backbone completion** - any black-box or open-weight LLM completes
   domain details conditioned on the anchored skeleton, without weight access.
4. **Blind audit + sandbox repair** - static methodological anti-pattern audit
   (no ground-truth access), isolated execution, and a bounded repair loop.

| Module | Role |
|---|---|
| `task_planning.py` | Planning prompts/parsers, evidence alignment, scope gating and distractor suppression |
| `science_protocols.py` | Scientific protocol catalogue, leakage-free anchor skeletons, AST/regex anti-pattern auditor |
| `scientific_verifier.py` | Isolated sandbox execution, scientific CSV numeric checks, mocked-SDK trace probes, blind-audit repair prompts |
| `dlm_draft.py` | LLaDA-1.5 masked-denoising draft wrapper with protocol anchors |
| `ar_draft.py` | Same-anchor autoregressive draft (fair comparison baseline) |
| `hybrid_anchor_draft.py` | Hybrid semantic/API anchor preparation |
| `completion.py` | Completion and repair prompt builders for the target backbone |
| `model_adapters.py` | Local HuggingFace and OpenAI-compatible adapters |
| `runner.py` | End-to-end stage orchestration |
| `evaluation.py` | Record IO, extraction and trace helpers |
| `config.py` | Config merging, domain resource resolution, DLM draft parameters |
| `anchors.py` | Code/text anchor line builders |
| `code_anchor_skeleton.py` | Code skeleton and anchor input preparation |
| `code_service_metadata.py` | Service/tool metadata used by anchors |
| `text_anchor_semantics.py` | Text-domain semantic anchors |
| `demo_runner.py` | No-model mock path used for installation checks |

The benchmark entry point is `scripts/run_sci_benchmark.py`; the generic
`CopilotRunner` in `runner.py` is kept so the same pipeline can be exercised on
the original COPILOT JSONL schema.
