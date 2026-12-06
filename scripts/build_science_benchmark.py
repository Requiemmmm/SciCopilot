#!/usr/bin/env python3
"""Build full-scale SciWorkflow-Bench (400 executable prompts / 1,200 instances + 40 appendix text prompts) with deterministic ground-truth."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, ttest_rel, wilcoxon
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SCI_DIR = ROOT / "dataset" / "science"
DATA_DIR = SCI_DIR / "data"
REF_DIR = SCI_DIR / "reference"

SCI_EXP_POOL: Dict[str, List[str]] = {
    "Validation Split Protocol": [
        "sklearn.model_selection.TimeSeriesSplit",
        "sklearn.model_selection.GroupKFold",
        "sklearn.model_selection.StratifiedKFold",
    ],
    "Sentinel & Missing Imputation": [
        "sklearn.impute.SimpleImputer(median)",
        "sklearn.impute.KNNImputer",
        "sklearn.impute.IterativeImputer",
    ],
    "Feature Scaling Pipeline": [
        "sklearn.preprocessing.RobustScaler",
        "sklearn.preprocessing.StandardScaler",
        "sklearn.preprocessing.QuantileTransformer",
    ],
    "Statistical Hypothesis Test": [
        "scipy.stats.wilcoxon",
        "scipy.stats.mannwhitneyu",
        "scipy.stats.ttest_rel",
    ],
    "Multiple Testing Correction": [
        "scipy.stats.false_discovery_control(bh)",
        "scipy.stats.false_discovery_control(by)",
        "bonferroni_correction",
    ],
    "Calibration & Metric Protocol": [
        "sklearn.metrics.brier_score_loss",
        "sklearn.metrics.matthews_corrcoef",
        "sklearn.metrics.average_precision_score",
    ],
}

SCI_AGENT_POOL: Dict[str, List[str]] = {
    "Dataset Provenance & Versioning": [
        "datasets.load_dataset",
        "dvc.api.open",
        "sklearn.datasets.fetch_openml",
    ],
    "Distributed Finetuning Engine": [
        "deepspeed.initialize",
        "torch.distributed.fsdp.FullyShardedDataParallel",
        "peft.get_peft_model",
    ],
    "High-Throughput Inference Engine": [
        "vllm.LLM",
        "sglang.Engine",
        "tensorrt_llm.LLM",
    ],
    "Benchmark Evaluation Harness": [
        "lm_eval.simple_evaluate",
        "evalplus.evaluate",
        "opencompass.run",
    ],
    "Experiment Tracking & Artifact": [
        "wandb.init",
        "mlflow.start_run",
        "torch.utils.tensorboard.SummaryWriter",
    ],
    "Checkpoint Quantization & Export": [
        "awq.AutoAWQForCausalLM",
        "transformers.BitsAndBytesConfig",
        "auto_gptq.AutoGPTQForCausalLM",
    ],
    "Hyperparameter Sweep Controller": [
        "optuna.create_study",
        "ray.tune.Tuner",
        "hydra.initialize",
    ],
    "Safety & Alignment Guardrail": [
        "nemoguardrails.LLMRails",
        "guardrails.Guard",
        "safety_audit.LlamaGuardRunner",
    ],
}

SCI_REBUTTAL_POOL: Dict[str, List[str]] = {
    "Statistical Significance Protocol": [
        "Paired Bootstrap Confidence Interval",
        "Wilcoxon Signed-Rank Test with Holm-Bonferroni",
        "McNemar Exact Contingency Test",
    ],
    "Ablation & Control Protocol": [
        "Leave-One-Module-Out Ablation",
        "FLOPs-Matched Iso-Compute Baseline",
        "Multi-Seed Variance Decomposition",
    ],
    "Efficiency Profiling Standard": [
        "PyTorch CUDA Event Wall-Clock Profiling",
        "Peak GPU Memory Footprint Audit",
        "Token-per-Second Pareto Frontier",
    ],
    "Generalization Audit Protocol": [
        "Zero-Shot Out-of-Distribution Domain Transfer",
        "Chronological Future-Holdout Evaluation",
        "Perturbation Robustness Stress Test",
    ],
}


TABULAR_FIXTURES = [
    # 4 chronological time-series fixtures (split = TimeSeriesSplit)
    {"csv": "sensor_drift_ts.csv", "domain_desc": "chronological gas-sensor drift calibration", "feats": ["s1", "s2", "s3", "s4"], "target": "target", "group": None, "sentinel": -200.0, "split_fixed": "sklearn.model_selection.TimeSeriesSplit", "seed": 2026},
    {"csv": "gpu_telemetry_ts.csv", "domain_desc": "chronological GPU cluster thermal-throttling prediction", "feats": ["temp_c", "power_w", "sm_util", "mem_bw"], "target": "throttle_flag", "group": None, "sentinel": -200.0, "split_fixed": "sklearn.model_selection.TimeSeriesSplit", "seed": 2027},
    {"csv": "grid_load_ts.csv", "domain_desc": "chronological smart-grid voltage instability forecasting", "feats": ["v_rms", "freq_dev", "reactive_p", "harmonic_thd"], "target": "instability", "group": None, "sentinel": -999.0, "split_fixed": "sklearn.model_selection.TimeSeriesSplit", "seed": 2028},
    {"csv": "net_latency_ts.csv", "domain_desc": "chronological datacenter RDMA congestion detection", "feats": ["rtt_us", "queue_depth", "pfc_pause", "drop_rate"], "target": "congestion", "group": None, "sentinel": None, "split_fixed": "sklearn.model_selection.TimeSeriesSplit", "seed": 2029},
    # 4 subject/group-clustered fixtures (split = GroupKFold)
    {"csv": "clinical_subject_groups.csv", "domain_desc": "patient-grouped clinical biomarker diagnosis", "feats": ["biomarker_1", "biomarker_2", "biomarker_3", "biomarker_4"], "target": "outcome", "group": "subject_id", "sentinel": -999.0, "split_fixed": "sklearn.model_selection.GroupKFold", "seed": 2030},
    {"csv": "wearable_cohort_groups.csv", "domain_desc": "subject-grouped wearable ECG arrhythmia screening", "feats": ["rr_interval", "qrs_width", "hrv_rmssd", "st_slope"], "target": "arrhythmia", "group": "subject_id", "sentinel": -200.0, "split_fixed": "sklearn.model_selection.GroupKFold", "seed": 2031},
    {"csv": "compiler_program_groups.csv", "domain_desc": "program-grouped compiler pass speedup classification", "feats": ["loop_depth", "inst_count", "branch_density", "reg_pressure"], "target": "speedup_pos", "group": "program_id", "sentinel": -999.0, "split_fixed": "sklearn.model_selection.GroupKFold", "seed": 2032},
    {"csv": "materials_batch_groups.csv", "domain_desc": "batch-grouped alloy fatigue-crack classification", "feats": ["grain_um", "porosity", "stress_mpa", "temp_kelvin"], "target": "crack_init", "group": "batch_id", "sentinel": None, "split_fixed": "sklearn.model_selection.GroupKFold", "seed": 2033},
    # 4 stratified imbalanced classification fixtures (split = StratifiedKFold)
    {"csv": "imbalanced_defect_bench.csv", "domain_desc": "static-analysis software defect prediction", "feats": ["feat_1", "feat_2", "feat_3", "feat_4"], "target": "label", "group": None, "sentinel": None, "split_fixed": "sklearn.model_selection.StratifiedKFold", "seed": 2034},
    {"csv": "intrusion_flow_bench.csv", "domain_desc": "imbalanced network intrusion packet-flow detection", "feats": ["pkt_len_mean", "iat_std", "syn_ratio", "bytes_per_sec"], "target": "malicious", "group": None, "sentinel": -999.0, "split_fixed": "sklearn.model_selection.StratifiedKFold", "seed": 2035},
    {"csv": "wafer_litho_bench.csv", "domain_desc": "semiconductor wafer lithography hotspot detection", "feats": ["pitch_nm", "dose_mj", "focus_offset", "line_edge_rough"], "target": "hotspot", "group": None, "sentinel": -200.0, "split_fixed": "sklearn.model_selection.StratifiedKFold", "seed": 2036},
    {"csv": "llm_hallucination_probe.csv", "domain_desc": "hidden-state probe hallucination detection", "feats": ["entropy_mean", "top1_margin", "attn_diag", "layer_norm_var"], "target": "hallucinated", "group": None, "sentinel": None, "split_fixed": "sklearn.model_selection.StratifiedKFold", "seed": 2037},
]

PAIRED_STAT_FIXTURES = [
    {"csv": "paired_ablation_runs.csv", "desc": "NLP multi-task benchmark ablation scores", "n_tasks": 24, "seed": 2040},
    {"csv": "vision_backbone_runs.csv", "desc": "vision backbone robustness accuracy scores", "n_tasks": 28, "seed": 2041},
    {"csv": "rl_policy_returns.csv", "desc": "continuous-control normalized policy return scores", "n_tasks": 26, "seed": 2042},
    {"csv": "codegen_pass1_runs.csv", "desc": "code-generation pass@1 evaluation scores", "n_tasks": 30, "seed": 2043},
]


def make_all_csv_fixtures() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fx in TABULAR_FIXTURES:
        rng = np.random.RandomState(fx["seed"])
        n = 240
        c1 = rng.randn(n)
        c2 = 0.65 * rng.randn(n) - 0.35 * c1
        c3 = rng.randn(n) * 1.25
        c4 = 0.55 * c1 - 0.4 * c2 + 0.5 * rng.randn(n)
        raw_logit = 1.25 * c1 - 0.95 * c2 + 0.55 * c3 + 0.45 * c4 + 0.45 * rng.randn(n)
        if fx["split_fixed"].endswith("StratifiedKFold"):
            y = (raw_logit > np.percentile(raw_logit, 65)).astype(int)
        else:
            y = (raw_logit > np.median(raw_logit)).astype(int)
        X = np.column_stack([c1, c2, c3, c4])
        mask = rng.rand(*X.shape) < 0.075
        if fx["sentinel"] is not None:
            X[mask] = float(fx["sentinel"])
        else:
            X[mask] = np.nan
        df = pd.DataFrame(X, columns=fx["feats"])
        if fx["group"]:
            df[fx["group"]] = np.repeat(np.arange(1, 31), n // 30)
        df[fx["target"]] = y
        df.to_csv(DATA_DIR / fx["csv"], index=False)

    for sfx in PAIRED_STAT_FIXTURES:
        rng = np.random.RandomState(sfx["seed"])
        nt = sfx["n_tasks"]
        base = 0.68 + 0.09 * rng.randn(nt)
        prop = base + 0.032 + 0.031 * rng.randn(nt)
        df = pd.DataFrame(
            {
                "task_id": [f"bench_{i:02d}" for i in range(nt)],
                "baseline_score": np.round(base, 6),
                "proposed_score": np.round(prop, 6),
            }
        )
        for m_idx in range(1, 7):
            shift = 0.038 if m_idx <= 3 else 0.002
            b_m = 0.62 + 0.08 * rng.randn(nt)
            df[f"metric_{m_idx}_base"] = np.round(b_m, 6)
            df[f"metric_{m_idx}_prop"] = np.round(b_m + shift + 0.029 * rng.randn(nt), 6)
        df.to_csv(DATA_DIR / sfx["csv"], index=False)


def _get_splitter(name: str):
    if name == "sklearn.model_selection.TimeSeriesSplit":
        return TimeSeriesSplit(n_splits=5)
    if name == "sklearn.model_selection.GroupKFold":
        return GroupKFold(n_splits=5)
    if name == "sklearn.model_selection.StratifiedKFold":
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    raise ValueError(name)


def _get_imputer(name: str):
    if name == "sklearn.impute.SimpleImputer(median)":
        return SimpleImputer(strategy="median")
    if name == "sklearn.impute.KNNImputer":
        return KNNImputer(n_neighbors=5)
    if name == "sklearn.impute.IterativeImputer":
        return IterativeImputer(max_iter=10, random_state=42)
    raise ValueError(name)


def _get_scaler(name: str):
    if name == "sklearn.preprocessing.RobustScaler":
        return RobustScaler()
    if name == "sklearn.preprocessing.StandardScaler":
        return StandardScaler()
    if name == "sklearn.preprocessing.QuantileTransformer":
        return QuantileTransformer(n_quantiles=50, output_distribution="normal", random_state=42)
    raise ValueError(name)


def _eval_metric(name: str, y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> float:
    if name == "sklearn.metrics.brier_score_loss":
        return float(brier_score_loss(y_true, y_prob))
    if name == "sklearn.metrics.matthews_corrcoef":
        return float(matthews_corrcoef(y_true, y_pred))
    if name == "sklearn.metrics.average_precision_score":
        return float(average_precision_score(y_true, y_prob))
    return float(roc_auc_score(y_true, y_prob))


def _run_stat_test(name: str, a: np.ndarray, b: np.ndarray) -> float:
    if name == "scipy.stats.wilcoxon":
        return float(wilcoxon(a, b).pvalue)
    if name == "scipy.stats.mannwhitneyu":
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    if name == "scipy.stats.ttest_rel":
        return float(ttest_rel(a, b).pvalue)
    raise ValueError(name)


def _adjust_pvals(name: str, raw_pvals: List[float]) -> List[float]:
    if name == "scipy.stats.false_discovery_control(bh)":
        return [float(x) for x in false_discovery_control(np.asarray(raw_pvals, dtype=float), method="bh")]
    if name == "scipy.stats.false_discovery_control(by)":
        return [float(x) for x in false_discovery_control(np.asarray(raw_pvals, dtype=float), method="by")]
    if name == "bonferroni_correction":
        m = len(raw_pvals)
        return [float(min(1.0, p * m)) for p in raw_pvals]
    raise ValueError(name)


def _sample_configs_with_distractors(
    pool: Dict[str, List[str]],
    active_scenarios: Sequence[str],
    fixed_choices: Optional[Dict[str, str]],
    py_rng: random.Random,
    n_configs: int = 3,
    n_distractors: int = 2,
) -> List[Dict[str, str]]:
    fixed_choices = fixed_choices or {}
    inactive = [s for s in pool.keys() if s not in set(active_scenarios)]
    configs: List[Dict[str, str]] = []
    for cfg_i in range(n_configs):
        cfg: Dict[str, str] = {}
        for s in active_scenarios:
            if s in fixed_choices:
                cfg[s] = fixed_choices[s]
            else:
                opts = pool[s]
                cfg[s] = opts[(cfg_i + py_rng.randint(0, len(opts) - 1)) % len(opts)]
        chosen_dist = py_rng.sample(inactive, k=min(n_distractors, len(inactive)))
        for ds in chosen_dist:
            cfg[ds] = py_rng.choice(pool[ds])
        configs.append(cfg)
    return configs


def compute_exp_gt(spec: Dict[str, Any], pref: Dict[str, str]) -> Dict[str, Any]:
    kind = spec["exp_kind"]
    scens = set(spec["scenarios"])
    if kind in {"cv_pipeline", "hybrid_cv_stat"}:
        df = pd.read_csv(DATA_DIR / spec["csv_name"])
        X = df[spec["feature_cols"]].to_numpy(dtype=float)
        if spec.get("sentinel_value") is not None:
            X = np.where(X == float(spec["sentinel_value"]), np.nan, X)
        y = df[spec["target_col"]].to_numpy(dtype=int)
        groups = df[spec["group_col"]].to_numpy() if spec.get("group_col") else None

        split_srv = pref["Validation Split Protocol"]
        splitter = _get_splitter(split_srv)
        steps_a = []
        if "Sentinel & Missing Imputation" in scens:
            steps_a.append(("imputer", _get_imputer(pref["Sentinel & Missing Imputation"])))
        else:
            steps_a.append(("imputer", SimpleImputer(strategy="median")))
        if "Feature Scaling Pipeline" in scens:
            steps_a.append(("scaler", _get_scaler(pref["Feature Scaling Pipeline"])))
        c_val = float(spec.get("clf_c", 1.0))
        steps_a.append(("clf", LogisticRegression(C=c_val, max_iter=500, random_state=42)))
        pipe_a = Pipeline(steps_a)

        metric_srv = pref["Calibration & Metric Protocol"] if "Calibration & Metric Protocol" in scens else "roc_auc"
        split_iter = splitter.split(X, y, groups) if split_srv.endswith("GroupKFold") else splitter.split(X, y)

        if kind == "cv_pipeline":
            scores = []
            for tr, va in split_iter:
                pipe_a.fit(X[tr], y[tr])
                prob = pipe_a.predict_proba(X[va])[:, 1]
                pred = pipe_a.predict(X[va])
                scores.append(_eval_metric(metric_srv, y[va], prob, pred))
            return {"mean_metric": round(float(np.mean(scores)), 6), "n_folds": len(scores)}

        c_alt = float(spec.get("clf_c_alt", 0.05))
        steps_b = [(k, v) for k, v in steps_a[:-1]] + [
            ("clf", LogisticRegression(C=c_alt, max_iter=500, random_state=42))
        ]
        pipe_b = Pipeline(steps_b)
        scores_a, scores_b = [], []
        for tr, va in split_iter:
            pipe_a.fit(X[tr], y[tr])
            pipe_b.fit(X[tr], y[tr])
            scores_a.append(_eval_metric(metric_srv, y[va], pipe_a.predict_proba(X[va])[:, 1], pipe_a.predict(X[va])))
            scores_b.append(_eval_metric(metric_srv, y[va], pipe_b.predict_proba(X[va])[:, 1], pipe_b.predict(X[va])))
        pval = _run_stat_test(pref["Statistical Hypothesis Test"], np.array(scores_a), np.array(scores_b))
        return {
            "mean_metric": round(float(np.mean(scores_a)), 6),
            "pvalue": round(float(pval), 6),
            "n_folds": len(scores_a),
        }

    if kind == "stat_testing":
        df = pd.read_csv(DATA_DIR / spec["csv_name"])
        test_srv = pref["Statistical Hypothesis Test"]
        p_main = _run_stat_test(
            test_srv,
            df["proposed_score"].to_numpy(dtype=float),
            df["baseline_score"].to_numpy(dtype=float),
        )
        out: Dict[str, Any] = {"primary_pvalue": round(float(p_main), 6)}
        if "Multiple Testing Correction" in scens:
            k_sub = int(spec.get("num_submetrics", 6))
            raw_p = [
                _run_stat_test(
                    test_srv,
                    df[f"metric_{i}_prop"].to_numpy(dtype=float),
                    df[f"metric_{i}_base"].to_numpy(dtype=float),
                )
                for i in range(1, k_sub + 1)
            ]
            adj = _adjust_pvals(pref["Multiple Testing Correction"], raw_p)
            out["min_adjusted_pvalue"] = round(float(np.min(adj)), 6)
            out["num_significant_005"] = int(sum(p < 0.05 for p in adj))
        return out

    raise ValueError(kind)


def _split_phrase(fx: Dict[str, Any]) -> str:
    sp = fx["split_fixed"]
    if sp.endswith("TimeSeriesSplit"):
        return "5-split chronological cross-validation (`n_splits=5`)"
    if sp.endswith("GroupKFold"):
        return f"5-fold group-disjoint cross-validation (`n_splits=5`, passing `groups=df['{fx['group']}']`)"
    return "5-fold stratified cross-validation (`n_splits=5, shuffle=True, random_state=42`)"


def _sentinel_phrase(fx: Dict[str, Any], use_cfg_imputer: bool) -> str:
    imp_part = (
        "impute missing values inside each fold using the configured missing-value imputer"
        if use_cfg_imputer
        else "handle missing NaNs inside each fold with `SimpleImputer(strategy='median')`"
    )
    if fx["sentinel"] is not None:
        return f"replace corrupted sentinel values equal to `{fx['sentinel']}` in the feature columns with `np.nan`, and {imp_part}"
    return f"preserve existing `NaN` entries in the feature columns and {imp_part}"


def generate_sci_exp_suite() -> List[Dict[str, Any]]:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    py_rng = random.Random(202611)
    specs: List[Dict[str, Any]] = []

    # --- Tier 1: Single-stage scientific tasks (30 prompts -> 90 instances) ---
    # 1A: 18 single-stage statistical hypothesis tests across 4 paired CSVs & varying framings
    stat_framings = [
        "Write a Python statistical verification script for '{csv}' ({desc}). Test whether 'proposed_score' differs from 'baseline_score' using the configured two-sided statistical hypothesis test. Do NOT run feature scaling, cross-validation, or multiple-testing correction. Save 'metrics.json' with key 'primary_pvalue' (float).",
        "Write a reproducible Python audit script that loads '{csv}' ({desc}) and computes the two-sided p-value comparing 'proposed_score' against 'baseline_score' via the configured statistical hypothesis test only (no multiple-testing adjustment or ML pipeline). Export 'metrics.json' containing `'primary_pvalue'`.",
        "For our empirical study on '{csv}' ({desc}), write a Python script executing the configured statistical hypothesis test between columns `'proposed_score'` and `'baseline_score'` without any extra scaling or FDR/Bonferroni step. Output JSON file `'metrics.json'` with `'primary_pvalue'` (float).",
        "Create a minimal, leakage-free Python significance script over '{csv}' ({desc}): apply ONLY the configured hypothesis test to `'proposed_score'` vs `'baseline_score'` and write `'metrics.json'` with `'primary_pvalue'`.",
        "Write a Python script to evaluate paired benchmark gains in '{csv}' ({desc}) using the configured statistical hypothesis test on `'proposed_score'` and `'baseline_score'` (do not invoke unrequested multiple-comparison procedures). Save `'metrics.json'` with key `'primary_pvalue'`.",
    ]
    for i in range(18):
        sfx = PAIRED_STAT_FIXTURES[i % len(PAIRED_STAT_FIXTURES)]
        tmpl = stat_framings[i % len(stat_framings)]
        specs.append(
            {
                "exp_kind": "stat_testing",
                "csv_name": sfx["csv"],
                "scenarios": ["Statistical Hypothesis Test"],
                "fixed_choices": {},
                "prompt": tmpl.format(csv=sfx["csv"], desc=sfx["desc"]),
            }
        )

    # 1B: 12 single-stage validation split protocol tasks
    for i, fx in enumerate(TABULAR_FIXTURES):
        c_val = [1.0, 0.5, 2.0][i % 3]
        sent_note = (
            f"First replace `{fx['sentinel']}` in `{fx['feats']}` with `np.nan` and include `SimpleImputer(strategy='median')` inside the Pipeline (do NOT use KNN/Iterative imputers or feature scalers). "
            if fx["sentinel"] is not None
            else f"Include `SimpleImputer(strategy='median')` inside the Pipeline to handle existing NaNs (do NOT add feature scaling or statistical tests). "
        )
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a Python experiment script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). {sent_note}"
                    f"Evaluate `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` using {_split_phrase(fx)}, "
                    "compute validation ROC-AUC (`roc_auc_score(y_val, prob_val)` using `predict_proba(X_val)[:, 1]`) on each fold, "
                    "and save `'metrics.json'` with keys `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # --- Tier 2: Two-stage scientific tasks (60 prompts -> 180 instances) ---
    # 2A: 24 Split + Imputation tasks
    for idx in range(24):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [1.0, 0.25, 0.8, 1.5][idx % 4]
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol", "Sentinel & Missing Imputation"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a reproducible Python script for {fx['domain_desc']} using '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)}, and run {_split_phrase(fx)} with an in-fold `sklearn.pipeline.Pipeline` "
                    f"wrapping the imputer and `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` (do NOT add feature scaling or hypothesis tests). "
                    "Compute validation ROC-AUC (`roc_auc_score` on positive-class probabilities `predict_proba(X_val)[:, 1]`) per fold and write `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # 2B: 16 Stat Test + Multiple Testing Correction tasks
    for idx in range(16):
        sfx = PAIRED_STAT_FIXTURES[idx % len(PAIRED_STAT_FIXTURES)]
        k_sub = [6, 5, 4, 6][idx % 4]
        specs.append(
            {
                "exp_kind": "stat_testing",
                "csv_name": sfx["csv"],
                "num_submetrics": k_sub,
                "scenarios": ["Statistical Hypothesis Test", "Multiple Testing Correction"],
                "fixed_choices": {},
                "prompt": (
                    f"Write a Python statistical analysis script on '{sfx['csv']}' ({sfx['desc']}). "
                    "Step 1: run the configured two-sided statistical hypothesis test comparing `'proposed_score'` against `'baseline_score'` to obtain `'primary_pvalue'`. "
                    f"Step 2: compute raw two-sided p-values across the first {k_sub} sub-metrics (`'metric_1_prop'` vs `'metric_1_base'` through `'metric_{k_sub}_prop'` vs `'metric_{k_sub}_base'`) "
                    "using the same hypothesis test, then adjust those raw p-values for multiple testing via the configured multiple-testing correction procedure. "
                    "Do NOT perform feature scaling or cross-validation. Save `'metrics.json'` with `'primary_pvalue'`, `'min_adjusted_pvalue'`, and `'num_significant_005'` (integer count of adjusted p-values < 0.05)."
                ),
            }
        )

    # 2C: 20 Split + Scaling tasks
    for idx in range(20):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [1.0, 0.5, 2.0, 0.2][idx % 4]
        sent_clean = (
            f"Replace sentinel `{fx['sentinel']}` in `{fx['feats']}` with `np.nan` and include `SimpleImputer(strategy='median')` as the first Pipeline step (do NOT use KNNImputer/IterativeImputer). "
            if fx["sentinel"] is not None
            else "Include `SimpleImputer(strategy='median')` as the first Pipeline step for existing NaNs (do NOT use KNNImputer/IterativeImputer). "
        )
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol", "Feature Scaling Pipeline"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a leakage-free Python experiment script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). {sent_clean}"
                    f"Add the configured feature scaling transform and `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` inside the in-fold `Pipeline`, "
                    f"evaluate across {_split_phrase(fx)} using ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`), "
                    "and write `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # --- Tier 3: Three-stage scientific tasks (60 prompts -> 180 instances) ---
    # 3A: 24 Split + Imputation + Scaling
    for idx in range(24):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [1.0, 0.5, 1.5][idx % 3]
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Feature Scaling Pipeline",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a reproducible Python ML pipeline script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)}, apply the configured feature scaling transform inside the same in-fold `Pipeline` "
                    f"followed by `LogisticRegression(C={c_val}, max_iter=500, random_state=42)`, and evaluate across {_split_phrase(fx)}. "
                    "Compute validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`) per fold (do NOT run hypothesis tests or calibration metrics) "
                    "and save `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # 3B: 24 Split + Imputation + Calibration/Metric
    for idx in range(24):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [1.0, 0.4, 1.2][idx % 3]
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Calibration & Metric Protocol",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a Python evaluation script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)}, fit an in-fold `Pipeline` (configured imputer + `LogisticRegression(C={c_val}, max_iter=500, random_state=42)`, without feature scaling) "
                    f"across {_split_phrase(fx)}, score each validation fold with the configured primary evaluation metric "
                    "(pass `predict_proba(X_val)[:, 1]` for Brier/Average-Precision or `predict(X_val)` for Matthews correlation), "
                    "and write `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # 3C: 12 Split + Imputation + Hypothesis Test (paired C comparison)
    for idx, fx in enumerate(TABULAR_FIXTURES):
        specs.append(
            {
                "exp_kind": "hybrid_cv_stat",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": 1.0,
                "clf_c_alt": 0.05,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Statistical Hypothesis Test",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a Python paired model-comparison script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)} (without feature scaling), and across {_split_phrase(fx)} fit two in-fold Pipelines: "
                    "Model A (`LogisticRegression(C=1.0, max_iter=500, random_state=42)`) and Model B (`LogisticRegression(C=0.05, max_iter=500, random_state=42)`). "
                    "Compute validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`) per fold for both models, compare the two 5-fold score arrays using the configured two-sided statistical hypothesis test, "
                    "and save `'metrics.json'` with `'mean_metric'` (Model A mean ROC-AUC), `'pvalue'`, and `'n_folds'`."
                ),
            }
        )

    # --- Tier 4: Four-stage scientific tasks (30 prompts -> 90 instances) ---
    # 4A: 15 Split + Imputation + Scaling + Calibration/Metric
    for idx in range(15):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [1.0, 0.5, 1.5][idx % 3]
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Feature Scaling Pipeline",
                    "Calibration & Metric Protocol",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a comprehensive leakage-free Python experiment script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)}, include the configured feature scaling transform inside the in-fold `Pipeline` "
                    f"before `LogisticRegression(C={c_val}, max_iter=500, random_state=42)`, run {_split_phrase(fx)}, "
                    "evaluate each fold with the configured primary evaluation/calibration metric (using `predict_proba(X_val)[:, 1]` for probability metrics or `predict(X_val)` for Matthews correlation), "
                    "and save `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # 4B: 15 Split + Imputation + Scaling + Hypothesis Test
    for idx in range(15):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_alt = [0.05, 0.02, 0.1][idx % 3]
        specs.append(
            {
                "exp_kind": "hybrid_cv_stat",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": 1.0,
                "clf_c_alt": c_alt,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Feature Scaling Pipeline",
                    "Statistical Hypothesis Test",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a Python 4-stage controlled ablation script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)}, chain the configured feature scaling transform inside the in-fold `Pipeline`, "
                    f"and across {_split_phrase(fx)} compare Model A (`LogisticRegression(C=1.0, max_iter=500, random_state=42)`) "
                    f"against Model B (`LogisticRegression(C={c_alt}, max_iter=500, random_state=42)`). "
                    "Compute validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`) per fold for both models, run the configured two-sided statistical hypothesis test on the 5 paired fold scores, "
                    "and write `'metrics.json'` with `'mean_metric'` (Model A mean ROC-AUC), `'pvalue'`, and `'n_folds'`."
                ),
            }
        )

    assert len(specs) == 180, f"expected 180 base sci_exp specs, got {len(specs)}"

    # --- V3 Expansion (+100 prompts -> +300 instances, IDs 181..280, preserving 1..180 byte-identically) ---
    # +10 Stage-1: Reviewer-triggered & hypothesis/split verification (6 stat + 4 cv split)
    rev_stat_framings = [
        "Reviewer #2 questioned whether our benchmark gain in '{csv}' ({desc}) is statistically significant. Write a Python verification script that applies ONLY the configured two-sided statistical hypothesis test comparing `'proposed_score'` and `'baseline_score'` (do NOT add scaling, cross-validation, or multiple-testing correction) and writes `'metrics.json'` with `'primary_pvalue'` (float).",
        "To address an Area-Chair audit on '{csv}' ({desc}), write a standalone Python script computing the two-sided p-value between `'proposed_score'` and `'baseline_score'` via the configured statistical hypothesis test only. Save `'metrics.json'` containing `'primary_pvalue'`.",
        "Write a reproducible significance check in Python for '{csv}' ({desc}): compare `'proposed_score'` vs `'baseline_score'` using ONLY the configured two-sided statistical hypothesis test without unrequested FDR/Bonferroni steps, saving `'metrics.json'` with key `'primary_pvalue'`.",
    ]
    for i in range(6):
        sfx = PAIRED_STAT_FIXTURES[(i + 1) % len(PAIRED_STAT_FIXTURES)]
        specs.append(
            {
                "exp_kind": "stat_testing",
                "csv_name": sfx["csv"],
                "scenarios": ["Statistical Hypothesis Test"],
                "fixed_choices": {},
                "prompt": rev_stat_framings[i % len(rev_stat_framings)].format(csv=sfx["csv"], desc=sfx["desc"]),
            }
        )
    for i in range(4):
        fx = TABULAR_FIXTURES[(i * 3 + 1) % len(TABULAR_FIXTURES)]
        c_val = [0.75, 1.25, 0.35, 2.5][i]
        sent_note = (
            f"First replace sentinel `{fx['sentinel']}` in `{fx['feats']}` with `np.nan` and include `SimpleImputer(strategy='median')` inside the Pipeline (do NOT use KNN/Iterative imputers or scalers). "
            if fx["sentinel"] is not None
            else "Include `SimpleImputer(strategy='median')` inside the Pipeline for existing NaNs (do NOT add feature scaling or statistical tests). "
        )
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Reviewer #1 asked us to rule out split leakage in {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). {sent_note}"
                    f"Evaluate `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` across {_split_phrase(fx)}, "
                    "compute validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`) per fold, "
                    "and save `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )

    # +30 Stage-2: 12 Split+Metric + 10 Split+Scaling + 8 Stat+MultipleTesting
    for idx in range(12):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [0.6, 1.4, 0.3, 1.8][idx % 4]
        sent_clean = (
            f"Replace sentinel `{fx['sentinel']}` in `{fx['feats']}` with `np.nan` and include `SimpleImputer(strategy='median')` as the first Pipeline step (do NOT use KNNImputer/IterativeImputer or feature scalers). "
            if fx["sentinel"] is not None
            else "Include `SimpleImputer(strategy='median')` as the first Pipeline step for existing NaNs (do NOT use KNNImputer/IterativeImputer or feature scalers). "
        )
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol", "Calibration & Metric Protocol"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a leakage-free Python evaluation script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). {sent_clean}"
                    f"Fit `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` inside the in-fold `Pipeline` across {_split_phrase(fx)}, "
                    "score each validation fold with the configured primary calibration/evaluation metric "
                    "(use `predict_proba(X_val)[:, 1]` for probability metrics or `predict(X_val)` for Matthews correlation), "
                    "and write `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )
    for idx in range(10):
        fx = TABULAR_FIXTURES[(idx + 2) % len(TABULAR_FIXTURES)]
        c_val = [0.4, 0.9, 1.6, 2.2, 0.15][idx % 5]
        sent_clean = (
            f"Replace sentinel `{fx['sentinel']}` in `{fx['feats']}` with `np.nan` and include `SimpleImputer(strategy='median')` first in the Pipeline (do NOT use KNN/Iterative imputers). "
            if fx["sentinel"] is not None
            else "Include `SimpleImputer(strategy='median')` first in the Pipeline for existing NaNs (do NOT use KNN/Iterative imputers). "
        )
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol", "Feature Scaling Pipeline"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Reviewer #3 suspected preprocessing leakage in {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Write a strict Python control script: {sent_clean}"
                    f"Encapsulate the configured feature scaling transform and `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` inside an in-fold `Pipeline`, "
                    f"evaluate across {_split_phrase(fx)} via validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`), "
                    "and save `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )
    for idx in range(8):
        sfx = PAIRED_STAT_FIXTURES[idx % len(PAIRED_STAT_FIXTURES)]
        k_sub = [5, 6, 4, 3][idx % 4]
        specs.append(
            {
                "exp_kind": "stat_testing",
                "csv_name": sfx["csv"],
                "num_submetrics": k_sub,
                "scenarios": ["Statistical Hypothesis Test", "Multiple Testing Correction"],
                "fixed_choices": {},
                "prompt": (
                    f"Reviewer #2 requested family-wise/FDR control on '{sfx['csv']}' ({sfx['desc']}). "
                    "Write a Python script that (1) computes `'primary_pvalue'` between `'proposed_score'` and `'baseline_score'` using the configured two-sided statistical hypothesis test, and "
                    f"(2) computes raw two-sided p-values on the first {k_sub} sub-metrics (`'metric_1_prop'` vs `'metric_1_base'` .. `'metric_{k_sub}_prop'` vs `'metric_{k_sub}_base'`) "
                    "with the same test and adjusts them via the configured multiple-testing correction. "
                    "Do NOT run cross-validation or feature scaling. Write `'metrics.json'` with `'primary_pvalue'`, `'min_adjusted_pvalue'`, and `'num_significant_005'`."
                ),
            }
        )

    # +35 Stage-3: 12 Split+Scaling+Metric + 12 Split+Imputation+StatTest + 11 Split+Imputation+Scaling
    for idx in range(12):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_val = [0.7, 1.3, 0.35][idx % 3]
        sent_clean = (
            f"Replace sentinel `{fx['sentinel']}` in `{fx['feats']}` with `np.nan` and include `SimpleImputer(strategy='median')` as the first Pipeline step (do NOT use KNNImputer/IterativeImputer). "
            if fx["sentinel"] is not None
            else "Include `SimpleImputer(strategy='median')` as the first Pipeline step for existing NaNs (do NOT use KNNImputer/IterativeImputer). "
        )
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol", "Feature Scaling Pipeline", "Calibration & Metric Protocol"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a 3-stage leakage-free Python experiment script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). {sent_clean}"
                    f"Chain the configured feature scaling transform and `LogisticRegression(C={c_val}, max_iter=500, random_state=42)` inside the in-fold `Pipeline`, "
                    f"run {_split_phrase(fx)}, compute the configured primary calibration/evaluation metric per fold "
                    "(using `predict_proba(X_val)[:, 1]` for Brier/Average-Precision or `predict(X_val)` for Matthews correlation), "
                    "and save `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )
    for idx in range(12):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_alt = [0.08, 0.03, 0.12][idx % 3]
        specs.append(
            {
                "exp_kind": "hybrid_cv_stat",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": 1.2,
                "clf_c_alt": c_alt,
                "scenarios": ["Validation Split Protocol", "Sentinel & Missing Imputation", "Statistical Hypothesis Test"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a reproducible paired cross-validation comparison script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)} (without feature scaling), and across {_split_phrase(fx)} fit two in-fold Pipelines: "
                    f"Model A (`LogisticRegression(C=1.2, max_iter=500, random_state=42)`) and Model B (`LogisticRegression(C={c_alt}, max_iter=500, random_state=42)`). "
                    "Score each fold with validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`), run the configured two-sided statistical hypothesis test between the 5 paired fold scores, "
                    "and write `'metrics.json'` with `'mean_metric'` (Model A mean ROC-AUC), `'pvalue'`, and `'n_folds'`."
                ),
            }
        )
    for idx in range(11):
        fx = TABULAR_FIXTURES[(idx + 1) % len(TABULAR_FIXTURES)]
        c_val = [0.3, 0.85, 1.75, 2.4][idx % 4]
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": ["Validation Split Protocol", "Sentinel & Missing Imputation", "Feature Scaling Pipeline"],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"For supplementary verification of {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"), write a Python script that will {_sentinel_phrase(fx, True)}, place the configured feature scaling transform inside the same in-fold `Pipeline` "
                    f"before `LogisticRegression(C={c_val}, max_iter=500, random_state=42)`, evaluate across {_split_phrase(fx)} using ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`), "
                    "and write `'metrics.json'` with `'mean_metric'` and `'n_folds'` (do NOT invoke hypothesis tests)."
                ),
            }
        )

    # +25 Stage-4: 13 Split+Imputation+Scaling+Metric + 12 Split+Imputation+Scaling+StatTest
    for idx in range(13):
        fx = TABULAR_FIXTURES[(idx + 3) % len(TABULAR_FIXTURES)]
        c_val = [0.35, 0.75, 1.25, 1.8][idx % 4]
        specs.append(
            {
                "exp_kind": "cv_pipeline",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_val,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Feature Scaling Pipeline",
                    "Calibration & Metric Protocol",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Reviewer #2 asked for a strict 4-stage leakage-free validation on '{fx['csv']}' ({fx['domain_desc']}, "
                    f"features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Write a Python script to {_sentinel_phrase(fx, True)}, encapsulate the configured feature scaling transform and "
                    f"`LogisticRegression(C={c_val}, max_iter=500, random_state=42)` inside an in-fold `Pipeline` over {_split_phrase(fx)}, "
                    "compute the configured primary calibration/evaluation metric on each fold (`predict_proba(X_val)[:, 1]` for Brier/Average-Precision or `predict(X_val)` for Matthews correlation), "
                    "and export `'metrics.json'` with `'mean_metric'` and `'n_folds'`."
                ),
            }
        )
    for idx in range(12):
        fx = TABULAR_FIXTURES[idx % len(TABULAR_FIXTURES)]
        c_alt = [0.04, 0.08, 0.15, 0.025][idx % 4]
        c_main = [1.5, 0.8, 1.2][idx % 3]
        specs.append(
            {
                "exp_kind": "hybrid_cv_stat",
                "csv_name": fx["csv"],
                "feature_cols": fx["feats"],
                "target_col": fx["target"],
                "group_col": fx["group"],
                "sentinel_value": fx["sentinel"],
                "clf_c": c_main,
                "clf_c_alt": c_alt,
                "scenarios": [
                    "Validation Split Protocol",
                    "Sentinel & Missing Imputation",
                    "Feature Scaling Pipeline",
                    "Statistical Hypothesis Test",
                ],
                "fixed_choices": {"Validation Split Protocol": fx["split_fixed"]},
                "prompt": (
                    f"Write a full 4-stage reviewer-requested ablation script for {fx['domain_desc']} on '{fx['csv']}' "
                    f"(features `{fx['feats']}`, target `'{fx['target']}'`"
                    + (f", group column `'{fx['group']}'`" if fx["group"] else "")
                    + f"). Please {_sentinel_phrase(fx, True)}, chain the configured feature scaling transform inside the in-fold `Pipeline`, "
                    f"and across {_split_phrase(fx)} compare Model A (`LogisticRegression(C={c_main}, max_iter=500, random_state=42)`) "
                    f"against Model B (`LogisticRegression(C={c_alt}, max_iter=500, random_state=42)`). "
                    "Score both models via validation ROC-AUC (`roc_auc_score` on `predict_proba(X_val)[:, 1]`), run the configured two-sided statistical hypothesis test on the 5 paired fold scores, "
                    "and save `'metrics.json'` with `'mean_metric'` (Model A mean ROC-AUC), `'pvalue'`, and `'n_folds'`."
                ),
            }
        )

    assert len(specs) == 280, f"expected 280 sci_exp specs, got {len(specs)}"
    rows: List[Dict[str, Any]] = []
    gt_manifest: Dict[str, Any] = {}
    for idx, spec in enumerate(specs):
        rec_id = f"sci_exp_{idx + 1:03d}"
        prefs = _sample_configs_with_distractors(
            SCI_EXP_POOL,
            spec["scenarios"],
            spec.get("fixed_choices"),
            py_rng,
            n_configs=3,
            n_distractors=2,
        )
        gts = []
        for p_idx, pref in enumerate(prefs):
            gt = compute_exp_gt(spec, pref)
            gts.append(gt)
            gt_manifest[f"{rec_id}__cfg{p_idx}"] = {
                "csv_name": spec["csv_name"],
                "exp_kind": spec["exp_kind"],
                "task_number": len(spec["scenarios"]),
                "expected_metrics": gt,
            }
        rows.append(
            {
                "index": idx,
                "id": rec_id,
                "task_number": len(spec["scenarios"]),
                "scenarios": spec["scenarios"],
                "csv_name": spec["csv_name"],
                "exp_kind": spec["exp_kind"],
                "prompt": spec["prompt"],
                "preference_config": prefs,
                "ground_truth_by_config": gts,
            }
        )

    (REF_DIR / "sci_exp_ground_truth.json").write_text(
        json.dumps(gt_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return rows


AGENT_WORKFLOW_TEMPLATES = [
    # 2-stage workflows (25 prompts)
    (["Dataset Provenance & Versioning", "Distributed Finetuning Engine"], "Write a Python AI-research agent script for {topic}: load the versioned training dataset and initialize distributed/adapter fine-tuning on the loaded corpus. Do not launch inference servers, benchmark harnesses, quantization, sweeps, guardrails, or external tracking."),
    (["High-Throughput Inference Engine", "Benchmark Evaluation Harness"], "Write a Python evaluation-agent workflow for {topic}: spin up high-throughput batched model inference on checkpoint `'/models/ckpt'` and execute the standardized downstream benchmark evaluation harness. Do not invoke dataset retraining, fine-tuning, quantization, or tracking tools."),
    (["Checkpoint Quantization & Export", "High-Throughput Inference Engine"], "Write a Python deployment-research script for {topic}: quantize/compress the trained causal-LM weights into 4-bit format and serve the quantized checkpoint with the high-throughput inference engine. Do not run fine-tuning, sweeps, or benchmark harnesses."),
    (["Hyperparameter Sweep Controller", "Experiment Tracking & Artifact"], "Write a Python AutoML agent script for {topic}: launch an automated hyperparameter optimization study trial loop and log each trial's validation loss and configuration to the experiment tracking platform. Do not invoke distributed fine-tuning, quantization, or serving engines."),
    (["High-Throughput Inference Engine", "Safety & Alignment Guardrail"], "Write a Python red-team auditing agent script for {topic}: generate batched candidate responses with the high-throughput inference engine and screen outputs through the safety & alignment guardrail filter. Do not run fine-tuning, quantization, or tracking."),
    # 3-stage workflows (35 prompts)
    (["Dataset Provenance & Versioning", "Distributed Finetuning Engine", "Experiment Tracking & Artifact"], "Write a Python research-agent training pipeline for {topic}: (1) fetch the version-pinned dataset, (2) run distributed/PEFT fine-tuning, and (3) log training metrics to the experiment tracking service. Exclude inference serving, quantization, sweeps, and safety rails."),
    (["High-Throughput Inference Engine", "Benchmark Evaluation Harness", "Experiment Tracking & Artifact"], "Write a Python checkpoint-audit workflow script for {topic}: (1) run batched decoding via the high-throughput inference engine, (2) evaluate task accuracy with the benchmark harness, and (3) record results to the experiment tracker. Do not run fine-tuning or quantization."),
    (["Dataset Provenance & Versioning", "High-Throughput Inference Engine", "Benchmark Evaluation Harness"], "Write a zero-shot benchmark automation script for {topic}: (1) load the versioned evaluation dataset, (2) generate batched completions using the inference engine, and (3) compute scores with the benchmark evaluation harness. Do not invoke fine-tuning or tracking."),
    (["Distributed Finetuning Engine", "Checkpoint Quantization & Export", "Benchmark Evaluation Harness"], "Write a post-training compression validation script for {topic}: (1) fine-tune the model with the distributed/PEFT engine, (2) quantize/compress the resulting checkpoint, and (3) verify accuracy retention on the benchmark evaluation harness. Exclude serving engines and tracking."),
    (["Hyperparameter Sweep Controller", "Distributed Finetuning Engine", "Experiment Tracking & Artifact"], "Write a hyperparameter-controlled training workflow for {topic}: (1) orchestrate hyperparameter sweep trials, (2) execute distributed/adapter fine-tuning inside the trial objective, and (3) log trial metrics to the experiment tracker. Exclude quantization and serving."),
    (["Checkpoint Quantization & Export", "High-Throughput Inference Engine", "Safety & Alignment Guardrail"], "Write a safe low-bit serving verification script for {topic}: (1) quantize the checkpoint into low-bit weights, (2) initialize batched generation with the high-throughput inference engine, and (3) enforce runtime safety & alignment guardrails on generated responses. Do not run fine-tuning or sweeps."),
    (["Dataset Provenance & Versioning", "Safety & Alignment Guardrail", "Experiment Tracking & Artifact"], "Write a corpus & policy auditing agent script for {topic}: (1) load the versioned prompt dataset, (2) run safety & alignment guardrail checks over the records, and (3) log violation statistics to the experiment tracking service. Do not run model training or quantization."),
    # 4-stage workflows (20 prompts)
    (["Dataset Provenance & Versioning", "Distributed Finetuning Engine", "Benchmark Evaluation Harness", "Experiment Tracking & Artifact"], "Write an end-to-end AI-Scientist Python workflow for {topic}: (1) load the versioned dataset, (2) execute distributed/PEFT fine-tuning, (3) evaluate the trained checkpoint on the benchmark evaluation harness, and (4) log metrics to the experiment tracker. Do not invoke serving engines, quantization, or sweeps."),
    (["Distributed Finetuning Engine", "Checkpoint Quantization & Export", "High-Throughput Inference Engine", "Benchmark Evaluation Harness"], "Write a full training-to-quantized-eval pipeline script for {topic}: (1) run distributed/PEFT fine-tuning, (2) quantize/compress the checkpoint, (3) launch batched generation with the high-throughput inference engine, and (4) score outputs via the benchmark evaluation harness. Exclude tracking and sweeps."),
    (["Dataset Provenance & Versioning", "Hyperparameter Sweep Controller", "Distributed Finetuning Engine", "Experiment Tracking & Artifact"], "Write a reproducible AutoML fine-tuning pipeline for {topic}: (1) load the versioned dataset, (2) configure hyperparameter sweep trials, (3) run distributed/adapter fine-tuning per trial, and (4) log metrics to the experiment tracker. Exclude quantization, serving, and safety rails."),
    (["Checkpoint Quantization & Export", "High-Throughput Inference Engine", "Safety & Alignment Guardrail", "Benchmark Evaluation Harness"], "Write a quantized alignment-and-capability audit script for {topic}: (1) quantize the model checkpoint, (2) serve batched completions with the high-throughput inference engine, (3) filter outputs with the safety & alignment guardrail, and (4) run the benchmark evaluation harness. Do not run fine-tuning or tracking."),
]

AGENT_TOPICS = [
    "mathematical theorem-proving LLMs",
    "repository-level code repair agents",
    "scientific table reasoning models",
    "multilingual instruction-following alignment",
    "long-context retrieval-augmented QA",
    "protein-sequence language modeling",
    "SQL query synthesis benchmarks",
    "automated compiler-optimization agents",
    "verilog hardware-description generation",
    "clinical note summarization models",
]


AGENT_EXPANSION_TOPICS = [
    "symbolic PDE neural operator surrogates",
    "automated formal-verification proof synthesis",
    "multimodal radiology report grounding",
    "climate reanalysis spatio-temporal forecasting",
    "molecular property graph transformers",
    "distributed MoE expert-routing optimization",
    "compiler IR superoptimization RL agents",
    "low-latency speculative decoding engines",
    "privacy-preserving federated medical imaging",
    "long-horizon robotic manipulation planners",
]

AGENT_EXPANSION_TEMPLATES = [
    # +10 2-stage (5 templates x 2 variants)
    (["Dataset Provenance & Versioning", "Benchmark Evaluation Harness"], "Write a Python evaluation-reproducibility agent script for {topic}: fetch the version-pinned benchmark dataset and run the standardized benchmark evaluation harness directly on the reference model. Do not invoke distributed fine-tuning, serving engines, quantization, sweeps, or tracking."),
    (["Distributed Finetuning Engine", "Experiment Tracking & Artifact"], "Write a Python training-telemetry agent workflow for {topic}: launch distributed/adapter fine-tuning and stream step-level loss/hyperparameters to the experiment tracking platform. Do not run dataset registry loaders, quantization, sweeps, or serving engines."),
    (["Checkpoint Quantization & Export", "Benchmark Evaluation Harness"], "Write a Python post-quantization audit script for {topic}: quantize/compress the model checkpoint into low-bit weights and evaluate task accuracy on the benchmark evaluation harness. Exclude fine-tuning, serving engines, sweeps, and tracking."),
    (["Hyperparameter Sweep Controller", "High-Throughput Inference Engine"], "Write a Python decoding-sweep agent workflow for {topic}: orchestrate hyperparameter sweep trials over sampling parameters while running batched generation with the high-throughput inference engine. Do not invoke fine-tuning, quantization, or tracking."),
    (["Benchmark Evaluation Harness", "Experiment Tracking & Artifact"], "Write a Python benchmark-archival agent script for {topic}: execute the standardized downstream benchmark evaluation harness and log the resulting metric table to the experiment tracking service. Do not run fine-tuning, serving engines, or quantization."),
    # +15 3-stage (5 templates x 3 variants)
    (["Dataset Provenance & Versioning", "Checkpoint Quantization & Export", "High-Throughput Inference Engine"], "Write a Python calibration-and-serving workflow for {topic}: (1) load the version-pinned calibration dataset, (2) quantize/compress the causal-LM checkpoint, and (3) serve batched completions via the high-throughput inference engine. Exclude fine-tuning, sweeps, and tracking."),
    (["Hyperparameter Sweep Controller", "Distributed Finetuning Engine", "Benchmark Evaluation Harness"], "Write a Python AutoML validation pipeline for {topic}: (1) launch hyperparameter sweep trials, (2) execute distributed/PEFT fine-tuning per trial, and (3) score each candidate on the benchmark evaluation harness. Do not invoke serving engines, quantization, or tracking."),
    (["High-Throughput Inference Engine", "Safety & Alignment Guardrail", "Experiment Tracking & Artifact"], "Write a Python safety-telemetry audit workflow for {topic}: (1) generate batched completions with the high-throughput inference engine, (2) audit outputs through the safety & alignment guardrail, and (3) log safety pass-rates to the experiment tracker. Exclude fine-tuning and quantization."),
    (["Checkpoint Quantization & Export", "Benchmark Evaluation Harness", "Experiment Tracking & Artifact"], "Write a Python compression-tradeoff tracking script for {topic}: (1) quantize/compress the model weights, (2) evaluate task performance with the benchmark evaluation harness, and (3) log bit-width metrics to the experiment tracking service. Do not invoke fine-tuning or serving engines."),
    (["Dataset Provenance & Versioning", "Distributed Finetuning Engine", "Safety & Alignment Guardrail"], "Write a Python alignment-training verification script for {topic}: (1) load the versioned alignment corpus, (2) run distributed/adapter fine-tuning, and (3) verify model generations with the safety & alignment guardrail. Exclude quantization, sweeps, and tracking."),
    # +15 4-stage (5 templates x 3 variants)
    (["Dataset Provenance & Versioning", "Distributed Finetuning Engine", "High-Throughput Inference Engine", "Benchmark Evaluation Harness"], "Write an end-to-end Python train-serve-eval agent pipeline for {topic}: (1) load the version-pinned dataset, (2) run distributed/PEFT fine-tuning, (3) launch batched decoding with the high-throughput inference engine, and (4) compute downstream metrics via the benchmark evaluation harness. Exclude quantization, sweeps, and tracking."),
    (["Dataset Provenance & Versioning", "Checkpoint Quantization & Export", "High-Throughput Inference Engine", "Experiment Tracking & Artifact"], "Write a 4-stage quantized deployment telemetry script for {topic}: (1) load the versioned calibration/eval corpus, (2) quantize the checkpoint, (3) run batched generation on the high-throughput inference engine, and (4) log throughput and outputs to the experiment tracker. Do not run fine-tuning or sweeps."),
    (["Hyperparameter Sweep Controller", "Distributed Finetuning Engine", "Benchmark Evaluation Harness", "Experiment Tracking & Artifact"], "Write a complete 4-stage AutoML research agent script for {topic}: (1) orchestrate hyperparameter sweep trials, (2) execute distributed/adapter fine-tuning, (3) evaluate checkpoints with the benchmark evaluation harness, and (4) log trial artifacts to the experiment tracker. Exclude quantization and serving engines."),
    (["Distributed Finetuning Engine", "Checkpoint Quantization & Export", "High-Throughput Inference Engine", "Safety & Alignment Guardrail"], "Write a 4-stage aligned deployment workflow for {topic}: (1) fine-tune the model with the distributed/PEFT engine, (2) quantize/compress the checkpoint, (3) serve batched completions via the high-throughput inference engine, and (4) enforce runtime safety & alignment guardrails. Exclude sweeps and tracking."),
    (["Dataset Provenance & Versioning", "High-Throughput Inference Engine", "Safety & Alignment Guardrail", "Experiment Tracking & Artifact"], "Write a 4-stage red-team evaluation & archival workflow for {topic}: (1) load the version-pinned adversarial prompt dataset, (2) generate batched responses with the high-throughput inference engine, (3) screen responses with the safety & alignment guardrail, and (4) record audit metrics to the experiment tracker. Exclude fine-tuning and quantization."),
]


def generate_sci_agent_suite() -> List[Dict[str, Any]]:
    py_rng = random.Random(202612)
    rows: List[Dict[str, Any]] = []
    # Base 80 prompts (IDs 1..80) preserved byte-identically
    idx = 0
    for scens, tmpl in AGENT_WORKFLOW_TEMPLATES:
        for v in range(5):
            topic = AGENT_TOPICS[(idx + v) % len(AGENT_TOPICS)]
            rec_id = f"sci_agent_{idx + 1:03d}"
            prefs = _sample_configs_with_distractors(
                SCI_AGENT_POOL,
                scens,
                fixed_choices=None,
                py_rng=py_rng,
                n_configs=3,
                n_distractors=2,
            )
            rows.append(
                {
                    "index": idx,
                    "id": rec_id,
                    "task_number": len(scens),
                    "scenarios": list(scens),
                    "prompt": tmpl.format(topic=topic) + " Return a single self-contained Python script.",
                    "preference_config": prefs,
                }
            )
            idx += 1
    assert len(rows) == 80

    # V3 Expansion (+40 prompts -> IDs 81..120 -> 360 total sci_agent instances)
    py_rng_ext = random.Random(20261299)
    for t_i, (scens, tmpl) in enumerate(AGENT_EXPANSION_TEMPLATES):
        n_var = 2 if t_i < 5 else 3
        for v in range(n_var):
            topic = AGENT_EXPANSION_TOPICS[(idx + v) % len(AGENT_EXPANSION_TOPICS)]
            rec_id = f"sci_agent_{idx + 1:03d}"
            prefs = _sample_configs_with_distractors(
                SCI_AGENT_POOL,
                scens,
                fixed_choices=None,
                py_rng=py_rng_ext,
                n_configs=3,
                n_distractors=2,
            )
            rows.append(
                {
                    "index": idx,
                    "id": rec_id,
                    "task_number": len(scens),
                    "scenarios": list(scens),
                    "prompt": tmpl.format(topic=topic) + " Return a single self-contained Python script.",
                    "preference_config": prefs,
                }
            )
            idx += 1
    assert len(rows) == 120
    return rows


REBUTTAL_TEMPLATES = [
    (["Statistical Significance Protocol", "Ablation & Control Protocol"], "Draft a structured conference rebuttal experiment plan for {venue} Reviewer #{rev}, who questioned whether our {gain}-point improvement on {task} could be random chance fluctuation and asked us to isolate each module's contribution under fair controls. Specify ONLY the statistical significance protocol and ablation & control protocol; do NOT promise unrequested runtime/memory profiling or out-of-distribution generalization studies."),
    (["Efficiency Profiling Standard", "Generalization Audit Protocol"], "Write a concise rebuttal experimental commitment for {venue} Reviewer #{rev}, who requested concrete latency/VRAM overhead profiling of our decoding pipeline on {task} and an evaluation of generalization robustness under distribution shift. Do NOT introduce new ablation tables or statistical significance tests."),
    (["Statistical Significance Protocol", "Efficiency Profiling Standard"], "Prepare a focused peer-review rebuttal specification for {venue} Reviewer #{rev} regarding {task}: address (1) statistical significance / confidence intervals of our reported {gain}% gain and (2) hardware efficiency profiling overhead. Do NOT commit to extra module ablations or out-of-distribution robustness audits."),
    (["Ablation & Control Protocol", "Generalization Audit Protocol"], "Draft a rebuttal action plan for {venue} Reviewer #{rev} on {task}: specify (1) controlled ablation / compute-matched baselines isolating our design choices and (2) generalization robustness evaluation beyond the i.i.d. split. Do NOT add unrequested statistical hypothesis test commitments or GPU profiling."),
    (["Statistical Significance Protocol", "Ablation & Control Protocol", "Efficiency Profiling Standard"], "Prepare an Area-Chair rebuttal experiment commitment for {venue} covering {task}: (1) statistical significance verification of our {gain}-point gain, (2) controlled ablation analysis, and (3) system efficiency profiling. Do NOT commit to out-of-distribution or perturbation generalization audits."),
]


def generate_sci_rebuttal_suite() -> List[Dict[str, Any]]:
    py_rng = random.Random(202613)
    venues = ["NeurIPS", "ICML", "ICLR", "ACL", "EMNLP", "KDD", "CVPR", "AAAI"]
    tasks = [
        "constrained code generation",
        "multi-step tool-use planning",
        "sparse attention compression",
        "diffusion draft decoding",
        "tabular anomaly detection",
        "graph neural PDE surrogates",
        "federated gradient aggregation",
        "speculative KV-cache eviction",
    ]
    rows: List[Dict[str, Any]] = []
    idx = 0
    for scens, tmpl in REBUTTAL_TEMPLATES:
        for v in range(8):
            rec_id = f"sci_rebuttal_{idx + 1:03d}"
            prefs = _sample_configs_with_distractors(
                SCI_REBUTTAL_POOL,
                scens,
                fixed_choices=None,
                py_rng=py_rng,
                n_configs=3,
                n_distractors=1,
            )
            prompt = tmpl.format(
                venue=venues[(idx + v) % len(venues)],
                rev=(v % 4) + 1,
                gain=round(1.4 + 0.3 * (idx % 6), 1),
                task=tasks[(idx + v) % len(tasks)],
            )
            rows.append(
                {
                    "index": idx,
                    "id": rec_id,
                    "number": len(scens),
                    "scenarios": list(scens),
                    "prompt": prompt,
                    "preference_config": prefs,
                }
            )
            idx += 1
    assert len(rows) == 40
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> int:
    make_all_csv_fixtures()
    exp_rows = generate_sci_exp_suite()
    agent_rows = generate_sci_agent_suite()
    reb_rows = generate_sci_rebuttal_suite()

    write_jsonl(SCI_DIR / "sci_exp.jsonl", exp_rows)
    write_jsonl(SCI_DIR / "sci_agent.jsonl", agent_rows)
    write_jsonl(SCI_DIR / "sci_rebuttal.jsonl", reb_rows)

    # Also write complexity-stratified subsets mirroring original dataset/{single_task,multi_task_2,multi_task_3}
    for k in (1, 2, 3, 4):
        sub = [r for r in exp_rows if r["task_number"] == k]
        write_jsonl(SCI_DIR / f"sci_exp_stage_{k}.jsonl", sub)

    print(
        f"Built Full SciWorkflow-Bench:\n"
        f"  sci_exp      : {len(exp_rows)} prompts x 3 configs = {len(exp_rows)*3} executable instances\n"
        f"  sci_agent    : {len(agent_rows)} prompts x 3 configs = {len(agent_rows)*3} agent tool-use instances\n"
        f"  sci_rebuttal : {len(reb_rows)} prompts x 3 configs = {len(reb_rows)*3} rebuttal spec instances\n"
        f"  TOTAL        : {len(exp_rows)+len(agent_rows)+len(reb_rows)} prompts / {(len(exp_rows)+len(agent_rows)+len(reb_rows))*3} instances"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
