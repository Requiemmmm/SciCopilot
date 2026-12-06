# Scripts

Entry points for rebuilding and evaluating SciWorkflow-Bench.

| Script | Purpose |
|---|---|
| `build_science_benchmark.py` | Deterministically rebuild the whole benchmark: JSONL splits, 16 CSV fixtures and the leakage-free ground-truth table. |
| `run_sci_benchmark.py` | End-to-end generation + lexical audit + sandbox execution verification for 10 methods across `sci_exp` / `sci_agent`. |
| `baseline_utils.py` | Prompt builders for zero-shot, grouped and step-wise baselines (imported by the runner). |
| `check_ascii.py` | Verify release text/code files are pure ASCII where required. |
| `validate_jsonl.py` | Parse-check released or generated JSONL files. |

## Rebuild the dataset

```bash
python scripts/build_science_benchmark.py
```

Writes `dataset/science/sci_exp.jsonl`, `sci_agent.jsonl`, `sci_rebuttal.jsonl`,
the four stage-stratified splits, `data/*.csv` and
`reference/sci_exp_ground_truth.json`. The generator is seeded, so re-running it
must reproduce the checksums recorded in `dataset/manifest.json`.

## Run the benchmark

```bash
python scripts/run_sci_benchmark.py \
  --api-base http://127.0.0.1:8019/v1 \
  --api-model qwen3-32b \
  --dlm-model /path/to/LLaDA-1.5 \
  --domains sci_exp,sci_agent \
  --methods zero_shot,grouped,step_wise,grouped_repair,vanilla_copilot,scicopilot_gen_only,scicopilot_full \
  --start-line 1 --end-line 20 \
  --concurrency 24 \
  --out-dir artifacts/quickstart
```

Key options:

- `--api-base`: one or more comma-separated OpenAI-compatible endpoints
  (requests are round-robined).
- `--api-model`: served model name.
- `--dlm-model`: local LLaDA-1.5 checkpoint used by the diffusion drafter.
  Only loaded when a draft-using method is selected.
- `--domains`: `sci_exp`, `sci_agent` and/or `sci_rebuttal`.
- `--methods`: any comma-separated subset of
  `zero_shot, grouped, step_wise, grouped_repair, vanilla_copilot,
  scicopilot_no_gate, scicopilot_no_dlm, scicopilot_ar_draft,
  scicopilot_gen_only, scicopilot_full`.
- `--dlm-steps`: diffusion denoising steps (default 64).
- `--start-line` / `--end-line`: 1-based instance range for sharded runs.

API credentials are read from the environment variable named by `--credential-env`
(default `PROVIDER_KEY`).

## Outputs

For every `<domain>__<method>` pair the runner writes:

- `<domain>__<method>.jsonl` - full generation records, including the gate
  plan, diffusion draft, final output and per-record responses;
- `<domain>__<method>.verif.json` - per-instance sandbox verification
  (`lexical_pa`, `lexical_dr`, `executed_ok`, `numeric_match`,
  `scientific_valid`, `lint_issues`, `trace_calls`) plus a `summary` block.

`artifacts/` is git-ignored. To rebuild the aggregate tables from completed runs:

```bash
# merge shards of one backbone (paths are relative to artifacts/)
python tools/merge_sci_results.py --src-dirs shard_a,shard_b --out-dir sci_benchmark_v3_1200
# rebuild the cross-family tables (expects the published shard layout under artifacts/)
python tools/merge_multimodel_results.py
```

## Sanity checks

```bash
python scripts/check_ascii.py pipeline
python scripts/validate_jsonl.py dataset/science/sci_exp.jsonl
python scripts/check_pipeline_imports.py
```

> Note: the benchmark runner executes generated Python in an isolated sandbox.
> Run it in a disposable environment with no credentials and no private mounts.
