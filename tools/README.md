# Tools

Evaluation and aggregation utilities. All paths are resolved relative to the
repository root; large run artifacts live under `artifacts/` (git-ignored).

## `run_verifier_fault_injection.py`

Meta-evaluation of the scientific verifier: 8 hand-built positive/negative
samples (out-of-fold leakage, fabrication, discrete-prediction AUC misuse,
imported-but-uncalled modules, correct implementations, ...) are pushed through
the blind audit + sandbox verification pipeline. Expected outcome: 8/8 correct
(`100%`).

```bash
python tools/run_verifier_fault_injection.py
```

No model weights are required. Writes `artifacts/verifier_audit/`; the published
copy is `results/verifier_audit/`.

## `merge_sci_results.py`

Merges sharded runs of one backbone (default: Qwen3-32B, 10 methods) into a
single directory and emits `summary_all.json` + `REPORT_TABLES.md`.

```bash
python tools/merge_sci_results.py \
  --src-dirs sci_full_s1,sci_full_s2,sci_full_s3,sci_full_s4 \
  --out-dir sci_benchmark_v3_1200
```

`--src-dirs` and `--out-dir` are relative to `artifacts/`. Shards are expected
to contain `<domain>__<method>.jsonl` / `.verif.json` pairs produced by
`scripts/run_sci_benchmark.py`.

## `merge_multimodel_results.py`

Rebuilds the cross-family tables (`results/MULTIMODEL_TABLES.md`,
`results/multimodel_summary.json`) from the three backbones' full run
directories. It expects the shard directory names used for the published runs
under `artifacts/` (see `MODEL_SPECS` in the script); the raw 1,200-instance ×
10-method outputs are not shipped in this repository because of their size.
