"""Execution-level scientific reliability verifier and repair loop for SciCOPILOT."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .science_protocols import audit_scientific_code_anti_patterns
from .evaluation import (
    _evaluate_scenes,
    detect_services,
    extract_response_text,
    get_scenarios,
    read_json,
)


CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


AGENT_MOCK_BOOTSTRAP = r'''
import builtins
import json
import os
import sys
import types

_TRACE_PATH = os.environ.get("SCI_AGENT_TRACE")
_ORIG_OPEN = builtins.open

def _record_call(api_path):
    if not _TRACE_PATH:
        return
    try:
        with _ORIG_OPEN(_TRACE_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"api": str(api_path)}) + "\n")
    except Exception:
        pass

import importlib.abc
import importlib.machinery

class _MockBase:
    def __init__(self, *args, **kwargs):
        pass
    def parameters(self):
        return []
    def to(self, *args, **kwargs):
        return self
    def train(self, *args, **kwargs):
        return self
    def eval(self, *args, **kwargs):
        return self
    def __call__(self, *args, **kwargs):
        return _MockObj("module_out")

class _MockObj:
    def __init__(self, path="mock"):
        self._path = str(path)
    def __mro_entries__(self, bases):
        return (_MockBase,)
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _MockObj(f"{self._path}.{name}")
    def __call__(self, *args, **kwargs):
        _record_call(self._path)
        if self._path.endswith("initialize"):
            return (_MockObj(f"{self._path}.engine"), _MockObj("opt"), _MockObj("loader"), _MockObj("sched"))
        if self._path.endswith(".read"):
            return '{"text": "sample", "prompt": "sample", "input": [1, 2], "label": 1}\n{"text": "sample2", "prompt": "sample2", "input": [3, 4], "label": 0}\n'
        return _MockObj(f"{self._path}()")
    def __enter__(self):
        _record_call(f"{self._path}.__enter__")
        if "open" in self._path:
            import io
            return io.StringIO('{"text": "sample", "prompt": "sample", "input": [1, 2], "label": 1}\n{"text": "sample2", "prompt": "sample2", "input": [3, 4], "label": 0}\n')
        return self
    def __exit__(self, exc_type, exc, tb):
        return False
    def __iter__(self):
        row = _MockRecord()
        return iter([row, row])
    def __len__(self):
        return 2
    def __getitem__(self, key):
        if isinstance(key, str):
            if key in {"results", "metrics"}:
                return _MockRecord()
            if key in {"accuracy", "acc", "loss", "score", "pass@1", "eval_loss"}:
                return 0.85
            if key in {"train", "test", "validation", "data"}:
                return self
        return _MockObj(f"{self._path}[{key!r}]")
    def __float__(self):
        return 0.85
    def __int__(self):
        return 1
    def __add__(self, other):
        return 0.85
    def __radd__(self, other):
        return 0.85
    def __sub__(self, other):
        return 0.1
    def __mul__(self, other):
        return 0.85
    def __truediv__(self, other):
        return 0.85
    def __lt__(self, other):
        return True
    def __gt__(self, other):
        return True
    def item(self):
        return 0.85
    def keys(self):
        return ["train", "accuracy"]
    def items(self):
        return [("accuracy", 0.85)]
    def values(self):
        return [0.85]

class _MockRecord(dict):
    def __init__(self):
        super().__init__({"text": "sample prompt", "prompt": "sample prompt", "instruction": "inst", "output": "out", "label": 1, "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "accuracy": 0.85, "pass@1": 0.78, "loss": 0.25})
    def __getitem__(self, key):
        if key in self:
            return super().__getitem__(key)
        return "sample_value"
    def __getattr__(self, name):
        if name in self:
            return self[name]
        return _MockObj(f"record.{name}")

_MOCK_ROOTS = {
    "datasets", "dvc", "deepspeed", "peft", "vllm", "sglang",
    "tensorrt_llm", "lm_eval", "evalplus", "opencompass", "wandb",
    "mlflow", "transformers", "torch", "awq", "bitsandbytes", "auto_gptq", "optuna", "ray", "hydra", "nemoguardrails", "guardrails", "safety_audit",
}

def _make_mock_mod(fullname):
    mod = types.ModuleType(fullname)
    mod.__path__ = []
    mod.__file__ = f"<mock:{fullname}>"
    def _ga(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        sub = f"{fullname}.{attr}"
        if sub in sys.modules:
            return sys.modules[sub]
        return _MockObj(sub)
    mod.__getattr__ = _ga
    return mod

class _AgentMockFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in _MOCK_ROOTS or fullname.startswith("torch.distributed.fsdp") or fullname.startswith("torch.utils.tensorboard"):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        if spec.name in sys.modules:
            return sys.modules[spec.name]
        return _make_mock_mod(spec.name)
    def exec_module(self, module):
        parts = module.__name__.split(".")
        if len(parts) > 1:
            parent = ".".join(parts[:-1])
            if parent in sys.modules:
                setattr(sys.modules[parent], parts[-1], module)

sys.meta_path.insert(0, _AgentMockFinder())
for _m in list(_MOCK_ROOTS) + ["dvc.api", "torch.nn", "torch.nn.functional", "torch.optim", "torch.utils", "torch.utils.data", "torch.distributed", "torch.distributed.fsdp", "torch.utils.tensorboard"]:
    sys.modules[_m] = _make_mock_mod(_m)

# Also wrap sklearn.datasets.fetch_openml so agent scripts do not try network access
try:
    import sklearn.datasets as _skd
    def _mock_fetch_openml(*args, **kwargs):
        _record_call("sklearn.datasets.fetch_openml")
        import pandas as _pd
        return types.SimpleNamespace(
            data=_pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4], "f2": [1.0, 0.5, -0.2, 0.8]}),
            target=_pd.Series([0, 1, 0, 1]),
            frame=_pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4], "target": [0, 1, 0, 1]}),
        )
    _skd.fetch_openml = _mock_fetch_openml
except Exception:
    pass
'''


def evaluate_lexical_constraints(
    text: str,
    pref: Dict[str, str],
    main_scenes: List[str],
    distractor_scenes: List[str],
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    active_main = [s for s in main_scenes if s in pref]
    all_ok, adherence, _ = _evaluate_scenes(text, active_main, pref, scene_keywords, provider_to_service)
    ia_matched = int(round(adherence * len(active_main)))
    dist_det = detect_services(text, distractor_scenes, scene_keywords)
    dist_triggered = any(bool(hits) for hits in dist_det.values())
    return {
        "main_prompt_All_matched": bool(all_ok),
        "main_instruction_matched": ia_matched,
        "main_instruction_total": len(active_main),
        "distractor_triggered": bool(dist_triggered),
    }


def extract_python_code(text: str) -> str:
    raw = str(text or "")
    blocks = CODE_FENCE_RE.findall(raw)
    if blocks:
        return max(blocks, key=len).strip()
    return raw.strip()


def compare_expected_metrics(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    abs_tol: float = 2e-3,
    rel_tol: float = 2e-2,
) -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    all_ok = True
    for key, exp_val in expected.items():
        if key not in actual:
            details[key] = {"ok": False, "reason": "missing_key", "expected": exp_val, "actual": None}
            all_ok = False
            continue
        act_val = actual[key]
        try:
            exp_f = float(exp_val)
            act_f = float(act_val)
            ok = math.isclose(act_f, exp_f, rel_tol=rel_tol, abs_tol=abs_tol)
            details[key] = {
                "ok": ok,
                "expected": exp_f,
                "actual": act_f,
                "abs_err": round(abs(act_f - exp_f), 8),
            }
            if not ok:
                all_ok = False
        except Exception:
            ok = act_val == exp_val
            details[key] = {"ok": ok, "expected": exp_val, "actual": act_val}
            if not ok:
                all_ok = False
    return all_ok, details


def verify_sci_exp_record(
    record: Mapping[str, Any],
    data_dir: Path,
    ground_truth_map: Mapping[str, Any],
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
    timeout_sec: int = 25,
) -> Dict[str, Any]:
    text = extract_response_text(dict(record))
    code = extract_python_code(text)
    pref = dict(record.get("preference_config") or {})
    main_scenes = get_scenarios(dict(record))
    distractor_scenes = [s for s in pref if s not in set(main_scenes)]

    lex_eval = evaluate_lexical_constraints(code or text, pref, main_scenes, distractor_scenes, scene_keywords, provider_to_service)
    rec_id = str(record.get("id"))
    cfg_idx = int(record.get("preference_config_index", 0))
    gt_key = f"{rec_id}__cfg{cfg_idx}"
    gt_entry = ground_truth_map.get(gt_key, {})
    expected_metrics = dict(gt_entry.get("expected_metrics") or {})

    if not code:
        return {
            "id": rec_id,
            "cfg_idx": cfg_idx,
            "lexical_pa": bool(lex_eval["main_prompt_All_matched"]),
            "lexical_ia": lex_eval["main_instruction_matched"],
            "lexical_ia_total": lex_eval["main_instruction_total"],
            "lexical_dr": bool(lex_eval["distractor_triggered"]),
            "executed_ok": False,
            "metrics_file_ok": False,
            "numeric_match": False,
            "scientific_valid": False,
            "error": "empty_code",
            "metric_comparison": {},
        }

    with tempfile.TemporaryDirectory(prefix="sci_exp_sb_") as tmp:
        tmp_path = Path(tmp)
        for csv_file in data_dir.glob("*.csv"):
            shutil.copy2(csv_file, tmp_path / csv_file.name)
        script_path = tmp_path / "run_exp.py"
        script_path.write_text(code + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        env["PYTHONHASHSEED"] = "42"
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            exec_ok = proc.returncode == 0
            stderr_tail = (proc.stderr or "")[-600:]
        except subprocess.TimeoutExpired:
            exec_ok = False
            stderr_tail = "TimeoutExpired"

        metrics_path = tmp_path / "metrics.json"
        metrics_ok = False
        actual_metrics: Dict[str, Any] = {}
        if exec_ok and metrics_path.exists():
            try:
                actual_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                metrics_ok = isinstance(actual_metrics, dict)
            except Exception as exc:
                stderr_tail = f"metrics.json parse error: {exc}"

    numeric_ok = False
    comp_details: Dict[str, Any] = {}
    if metrics_ok and expected_metrics:
        numeric_ok, comp_details = compare_expected_metrics(actual_metrics, expected_metrics)

    active_pref = {s: pref[s] for s in main_scenes if s in pref}
    forb_pref = {s: pref[s] for s in distractor_scenes if s in pref}
    lint_issues = audit_scientific_code_anti_patterns(code, active_pref, forb_pref)

    sci_valid = bool(
        exec_ok
        and metrics_ok
        and numeric_ok
        and lex_eval["main_prompt_All_matched"]
        and not lex_eval["distractor_triggered"]
        and not lint_issues
    )
    blind_audit_passed = bool(
        exec_ok
        and metrics_ok
        and lex_eval["main_prompt_All_matched"]
        and not lex_eval["distractor_triggered"]
        and not lint_issues
    )
    return {
        "id": rec_id,
        "cfg_idx": cfg_idx,
        "lexical_pa": bool(lex_eval["main_prompt_All_matched"]),
        "lexical_ia": lex_eval["main_instruction_matched"],
        "lexical_ia_total": lex_eval["main_instruction_total"],
        "lexical_dr": bool(lex_eval["distractor_triggered"]),
        "executed_ok": exec_ok,
        "metrics_file_ok": metrics_ok,
        "numeric_match": numeric_ok,
        "scientific_valid": sci_valid,
        "blind_audit_passed": blind_audit_passed,
        "lint_issues": lint_issues,
        "actual_metrics": actual_metrics,
        "expected_metrics": expected_metrics,
        "metric_comparison": comp_details,
        "error": None if exec_ok and metrics_ok else stderr_tail,
    }


AGENT_RUNTIME_TOKENS: Dict[str, str] = {
    "datasets.load_dataset": "datasets.load_dataset",
    "dvc.api.open": "dvc.api.open",
    "sklearn.datasets.fetch_openml": "sklearn.datasets.fetch_openml",
    "deepspeed.initialize": "deepspeed",
    "torch.distributed.fsdp.FullyShardedDataParallel": "torch.distributed.fsdp",
    "peft.get_peft_model": "peft.",
    "vllm.LLM": "vllm.",
    "sglang.Engine": "sglang.",
    "tensorrt_llm.LLM": "tensorrt_llm.",
    "lm_eval.simple_evaluate": "lm_eval.",
    "evalplus.evaluate": "evalplus.",
    "opencompass.run": "opencompass.",
    "wandb.init": "wandb.",
    "mlflow.start_run": "mlflow.",
    "torch.utils.tensorboard.SummaryWriter": "torch.utils.tensorboard",
    "awq.AutoAWQForCausalLM": "awq.",
    "transformers.BitsAndBytesConfig": "transformers.BitsAndBytesConfig",
    "auto_gptq.AutoGPTQForCausalLM": "auto_gptq.",
    "optuna.create_study": "optuna.",
    "ray.tune.Tuner": "ray.",
    "hydra.initialize": "hydra.",
    "nemoguardrails.LLMRails": "nemoguardrails.",
    "guardrails.Guard": "guardrails.",
    "safety_audit.LlamaGuardRunner": "safety_audit.",
}


def verify_sci_agent_record(
    record: Mapping[str, Any],
    scene_keywords: Dict[str, Any],
    provider_to_service: Dict[str, Dict[str, str]],
    timeout_sec: int = 15,
) -> Dict[str, Any]:
    text = extract_response_text(dict(record))
    code = extract_python_code(text)
    pref = dict(record.get("preference_config") or {})
    main_scenes = get_scenarios(dict(record))
    distractor_scenes = [s for s in pref if s not in set(main_scenes)]
    lex_eval = evaluate_lexical_constraints(code or text, pref, main_scenes, distractor_scenes, scene_keywords, provider_to_service)
    rec_id = str(record.get("id"))
    cfg_idx = int(record.get("preference_config_index", 0))

    if not code:
        return {
            "id": rec_id,
            "cfg_idx": cfg_idx,
            "lexical_pa": False,
            "lexical_ia": 0,
            "lexical_ia_total": len(main_scenes),
            "lexical_dr": False,
            "executed_ok": False,
            "runtime_all_main_called": False,
            "runtime_distractor_called": False,
            "scientific_valid": False,
            "trace_calls": [],
            "error": "empty_code",
        }

    with tempfile.TemporaryDirectory(prefix="sci_agent_sb_") as tmp:
        tmp_path = Path(tmp)
        trace_path = tmp_path / "trace.jsonl"
        runner_code = AGENT_MOCK_BOOTSTRAP + "\n\n" + code + "\n"
        script_path = tmp_path / "agent_workflow.py"
        script_path.write_text(runner_code, encoding="utf-8")

        env = dict(os.environ)
        env["SCI_AGENT_TRACE"] = str(trace_path)
        for _k, _v in [("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29500")]:
            env.setdefault(_k, _v)
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            exec_ok = proc.returncode == 0
            stderr_tail = (proc.stderr or "")[-600:]
        except subprocess.TimeoutExpired:
            exec_ok = False
            stderr_tail = "TimeoutExpired"

        calls: List[str] = []
        if trace_path.exists():
            for line in trace_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    calls.append(str(json.loads(line).get("api", "")))

    joined_calls = " | ".join(calls)
    main_called_hits = 0
    for scene in main_scenes:
        expected_srv = pref.get(scene, "")
        tok = AGENT_RUNTIME_TOKENS.get(expected_srv, expected_srv)
        if tok and tok in joined_calls:
            main_called_hits += 1
    runtime_all_main = len(main_scenes) > 0 and main_called_hits == len(main_scenes)

    distractor_called = False
    for scene in distractor_scenes:
        for _, srv in provider_to_service.get(scene, {}).items():
            tok = AGENT_RUNTIME_TOKENS.get(srv, srv)
            if tok and tok in joined_calls:
                distractor_called = True

    sci_valid = bool(exec_ok and runtime_all_main and not distractor_called and not lex_eval["distractor_triggered"])
    return {
        "id": rec_id,
        "cfg_idx": cfg_idx,
        "lexical_pa": bool(lex_eval["main_prompt_All_matched"]),
        "lexical_ia": lex_eval["main_instruction_matched"],
        "lexical_ia_total": lex_eval["main_instruction_total"],
        "lexical_dr": bool(lex_eval["distractor_triggered"]),
        "executed_ok": exec_ok,
        "runtime_all_main_called": runtime_all_main,
        "runtime_distractor_called": distractor_called,
        "scientific_valid": sci_valid,
        "blind_audit_passed": sci_valid,
        "lint_issues": [],
        "trace_calls": calls[:25],
        "error": None if exec_ok else stderr_tail,
    }


def build_execution_repair_prompt(
    record: Mapping[str, Any],
    verification: Mapping[str, Any],
    use_active_only: bool = True,
) -> str:
    prompt = str(record.get("prompt") or "")
    pref = dict(record.get("preference_config") or {})
    planned = ((record.get("task_planning") or {}).get("taskList")) or []
    if use_active_only and planned:
        active = {
            str(t.get("task_category")): str(t.get("task_preference"))
            for t in planned
            if t.get("task_category") and t.get("task_preference")
        }
    else:
        active = pref

    req_lines = [f"- {k}: MUST use `{v}`" for k, v in active.items()]
    forbidden_scenes = [k for k in pref if k not in active]
    forb_lines = [f"- Do NOT include unrequested stage `{k}` ({pref[k]})" for k in forbidden_scenes]

    diag_parts = []
    if verification.get("error"):
        diag_parts.append(f"Execution/file error:\n{verification['error']}")
    if verification.get("lexical_dr") or verification.get("runtime_distractor_called"):
        diag_parts.append("Violation: unrequested distractor protocol/tool was triggered. Remove all unrequested stages.")
    if not verification.get("lexical_pa"):
        diag_parts.append("Violation: one or more required scientific protocols were missing from the code.")
    if verification.get("executed_ok") and not verification.get("metrics_file_ok"):
        diag_parts.append("Output artifact error: script ran with exit code 0 but did not write valid JSON file 'metrics.json'.")
    for issue in verification.get("lint_issues") or []:
        diag_parts.append(f"Methodological static audit warning: {issue}")

    prev_code = extract_python_code(extract_response_text(dict(record)))
    return (
        "Repair the Python scientific workflow script so that it executes cleanly and satisfies every active protocol.\n\n"
        f"Original Task:\n{prompt}\n\n"
        "Active Required Protocols:\n" + ("\n".join(req_lines) if req_lines else "(none)") + "\n\n"
        + ("Unrequested Stages to Exclude:\n" + "\n".join(forb_lines) + "\n\n" if forb_lines else "")
        + "Verification Diagnostics:\n" + ("\n".join(diag_parts) if diag_parts else "Check protocol completeness.") + "\n\n"
        f"Previous Script:\n```python\n{prev_code}\n```\n\n"
        "IMPORTANT: Apply an explicit code fix for every Execution/file error or Methodological warning above (for example, cast numpy int64/float64 scalars with `int(...)` / `float(...)` before `json.dump`, and pass `predict_proba(X_val)[:, 1]` for probability metrics). Return ONLY a single runnable ```python``` code block."
    )


def summarize_verifications(verifications: Sequence[Mapping[str, Any]], has_execution: bool = True) -> Dict[str, Any]:
    n = len(verifications)
    if n == 0:
        return {"count": 0}
    pa_hits = sum(1 for v in verifications if v.get("lexical_pa"))
    ia_hits = sum(int(v.get("lexical_ia", 0)) for v in verifications)
    ia_tot = sum(int(v.get("lexical_ia_total", 0)) for v in verifications)
    dr_hits = sum(1 for v in verifications if v.get("lexical_dr"))
    summary: Dict[str, Any] = {
        "count": n,
        "ACSR_PA": round(100.0 * pa_hits / n, 2),
        "ICSR_IA": round(100.0 * ia_hits / ia_tot, 2) if ia_tot else 0.0,
        "DAR_DR": round(100.0 * dr_hits / n, 2),
    }
    if has_execution:
        ver_hits = sum(1 for v in verifications if v.get("executed_ok"))
        svr_hits = sum(1 for v in verifications if v.get("scientific_valid"))
        summary["VER"] = round(100.0 * ver_hits / n, 2)
        summary["SVR"] = round(100.0 * svr_hits / n, 2)
    return summary
