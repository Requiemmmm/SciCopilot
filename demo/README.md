# Demo

Zero-dependency interactive Web UI for side-by-side comparison of baseline
prompting, Vanilla COPILOT and SciCOPILOT across the three backbones on
SciWorkflow-Bench. It renders the gate plan, the LLaDA-1.5 diffusion draft, the
final output and the per-instance sandbox verification badges
(`LSR` / `!DR` / `VER` / `SVR`).

```bash
python demo/sci_demo_server.py --port 7860
# open http://127.0.0.1:7860
```

No third-party packages are required (standard library only).

## Data

- `demo/data/` ships a **curated sample**: 5 representative instances per
  domain per backbone, each with every evaluated method (96 files, ~2.5 MB).
  The samples include the recording-friendly "contrast" cases (baseline is
  lexically compliant but scientifically invalid, while SciCOPILOT is valid).
- To browse the **full 1,200-instance** runs, regenerate them with
  `scripts/run_sci_benchmark.py` and place the per-model output directories
  under `artifacts/sci_benchmark_v3_1200`, `artifacts/sci_benchmark_glm4_9b_1200`
  and `artifacts/sci_benchmark_gpt6_luna_1200`. The server prefers `artifacts/`
  when present and falls back to `demo/data/`.

Each data directory stores `<domain>__<method>.jsonl` generation records and
`<domain>__<method>.verif.json` sandbox verification records.
