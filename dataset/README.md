# Dataset — SciWorkflow-Bench

SciWorkflow-Bench is an executable benchmark for scientific workflow generation.
Every prompt is paired with three preference configurations (one evidence-aligned
`main` configuration and two distractor variants) and is verified by running the
generated artifact in an isolated sandbox against leakage-free ground truth.

**400 research tasks × 3 configurations = 1,200 executable instances.**

| Split | File | Tasks | Instances | Role |
|---|---|---:|---:|---|
| SciExp-Code | `science/sci_exp.jsonl` | 280 | 840 | Reproducible scientific computing / ML experiment code |
| SciAgent-Tools | `science/sci_agent.jsonl` | 120 | 360 | Multi-step MLOps and research-agent tool orchestration |
| SciRebuttal | `science/sci_rebuttal.jsonl` | 40 | 120 | Text-compatible appendix split (not in the main benchmark) |

## SciExp-Code

- 280 tasks, split by protocol-coupling depth into
  `science/sci_exp_stage_1.jsonl` (40), `stage_2` (90), `stage_3` (95),
  `stage_4` (55).
- `exp_kind`: `cv_pipeline` (181), `hybrid_cv_stat` (51), `stat_testing` (48).
- Scenarios cover validation-split protocol, sentinel/missing imputation,
  feature-scaling pipeline, statistical hypothesis test, calibration/metric
  protocol, and multiple-testing correction.
- Every task binds one of 16 deterministic CSV fixtures under `science/data/`
  (tabular, time-series, paired-runs and grouped-cohort schemas).
- `science/reference/sci_exp_ground_truth.json` stores the exact numeric values
  produced by a leakage-free reference implementation, keyed by
  `<task_id>__cfg<k>`. The file is never mounted into the execution sandbox.

## SciAgent-Tools

120 tasks covering high-throughput inference engines, experiment tracking,
benchmark evaluation harnesses, distributed finetuning, dataset provenance,
checkpoint quantization, safety guardrails and hyperparameter sweep control.
Tool/SDK calls are validated against a mocked runtime trace.

## Record schema

| Field | Type | Description |
|---|---|---|
| `index` | int | Global row index |
| `id` | str | Task id (`sci_exp_001`, `sci_agent_063`) |
| `task_number` | int | Task ordinal (SciExp-Code only) |
| `scenarios` | list[str] | Activated scientific scenarios / protocol stages |
| `csv_name` | str | Bound CSV fixture (SciExp-Code only) |
| `exp_kind` | str | `cv_pipeline` / `hybrid_cv_stat` / `stat_testing` (SciExp-Code only) |
| `prompt` | str | Natural-language instruction, including explicit "do NOT do X" constraints |
| `preference_config` | list[dict] | Three `{scenario: operator}` configurations |
| `ground_truth_by_config` | list[dict] | Exact numeric ground truth per configuration (SciExp-Code only) |

## Determinism

The whole benchmark (JSONL splits, CSV fixtures and ground-truth values) is
regenerated deterministically by:

```bash
python scripts/build_science_benchmark.py
```

Checksums for the released splits are recorded in `manifest.json`.
