"""Scientific protocol anchors and scope-aware evidence gating for SciCOPILOT."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SCIENCE_SCENARIO_DESCRIPTIONS: Dict[str, str] = {
    # sci_exp: Reproducible scientific & ML experimentation
    "Validation Split Protocol": (
        "Cross-validation or chronological/grouped/stratified data splitting to prevent data leakage."
    ),
    "Sentinel & Missing Imputation": (
        "Handling missing values, NaNs, or sensor sentinel codes (such as -200 or -999) inside training folds."
    ),
    "Feature Scaling Pipeline": (
        "Feature normalization, standardization, or quantile scaling encapsulated inside a model pipeline."
    ),
    "Statistical Hypothesis Test": (
        "Hypothesis testing or p-value computation comparing paired or independent experimental measurements."
    ),
    "Multiple Testing Correction": (
        "Adjusting p-values across multiple hypotheses/metrics to control family-wise error or false discovery rate."
    ),
    "Calibration & Metric Protocol": (
        "Computing the validation evaluation metric, probability calibration score, or classification score per fold."
    ),
    # sci_agent: Research agent MLOps & tool orchestration
    "Dataset Provenance & Versioning": (
        "Loading, pinning, or verifying versioned benchmark datasets from a data registry."
    ),
    "Distributed Finetuning Engine": (
        "Configuring or launching distributed/parameter-efficient model training or fine-tuning."
    ),
    "High-Throughput Inference Engine": (
        "Serving or running batched LLM/model inference for evaluation."
    ),
    "Benchmark Evaluation Harness": (
        "Executing standardized academic evaluation benchmarks on a model or checkpoint."
    ),
    "Experiment Tracking & Artifact": (
        "Logging training/evaluation metrics, hyperparameters, or artifacts to an experiment tracker."
    ),
    "Checkpoint Quantization & Export": (
        "Compressing, quantizing, or exporting trained model weights (e.g., AWQ, GPTQ, or BitsAndBytes)."
    ),
    "Hyperparameter Sweep Controller": (
        "Running automated hyperparameter search, study trials, or sweep orchestration."
    ),
    "Safety & Alignment Guardrail": (
        "Auditing model inputs/outputs with safety guardrails or alignment filters before deployment."
    ),
    # sci_rebuttal: Structured peer-review rebuttal & experiment specification
    "Checkpoint Quantization & Export": (
        "quantiz", "4-bit", "8-bit", "int4", "int8", "compress checkpoint", "weight compression", "awq", "gptq", "export quantized",
    ),
    "Hyperparameter Sweep Controller": (
        "hyperparameter", "sweep", "study trial", "tuning search", "search space", "bayesian optimization", "hpo",
    ),
    "Safety & Alignment Guardrail": (
        "guardrail", "safety audit", "alignment filter", "toxicity check", "policy rail", "red-team", "moderation rail",
    ),
    "Statistical Significance Protocol": (
        "Committing to confidence intervals or significance tests in response to reviewer variance concerns."
    ),
    "Ablation & Control Protocol": (
        "Designing controlled module ablations, compute-matched baselines, or multi-seed sensitivity analyses."
    ),
    "Efficiency Profiling Standard": (
        "Measuring latency, GPU memory footprint, or throughput trade-offs requested by reviewers."
    ),
    "Generalization Audit Protocol": (
        "Evaluating out-of-distribution transfer, temporal holdout, or perturbation robustness."
    ),
}


# Trigger vocabulary for evidence-span gating: prevents distractor scenarios in
# preference_config from polluting controlled scientific workflows when the user
# prompt never requested that stage.
SCENARIO_EVIDENCE_TRIGGERS: Dict[str, Tuple[str, ...]] = {
    "Validation Split Protocol": (
        "cross-validation", "cross validation", "split", "fold", "chronological",
        "temporal", "subject", "patient", "group", "stratified", "holdout", "leakage",
    ),
    "Sentinel & Missing Imputation": (
        "missing", "impute", "imputation", "sentinel", "-200", "-999", "nan", "corrupted", "null value",
    ),
    "Feature Scaling Pipeline": (
        "scale", "scaling", "standardize", "normalize", "normalization", "scaler", "outlier-resistant", "quantile",
    ),
    "Statistical Hypothesis Test": (
        "hypothesis test", "significance test", "p-value", "p_value", "statistical test",
        "paired comparison", "non-parametric", "parametric test", "compare fold", "compare the two",
    ),
    "Multiple Testing Correction": (
        "multiple testing", "multiple-testing", "multiple comparison", "multiple hypotheses",
        "fdr", "false discovery", "family-wise", "adjusted p-value", "p_adjusted", "correct the p-values",
    ),
    "Calibration & Metric Protocol": (
        "calibration", "probability score", "brier", "imbalanced metric", "correlation coefficient",
        "precision-recall", "evaluation metric", "primary metric",
    ),
    "Dataset Provenance & Versioning": (
        "dataset", "corpus", "load data", "fetch benchmark", "data version", "revision", "provenance",
    ),
    "Distributed Finetuning Engine": (
        "fine-tune", "finetune", "finetuning", "train", "training", "sharded", "adapter", "distributed",
    ),
    "High-Throughput Inference Engine": (
        "inference", "serving", "batch generation", "decode", "throughput", "deploy model",
    ),
    "Benchmark Evaluation Harness": (
        "benchmark", "harness", "evaluate checkpoint", "eval suite", "downstream task", "pass@k",
    ),
    "Experiment Tracking & Artifact": (
        "track", "tracking", "log metrics", "experiment run", "artifact", "dashboard", "telemetry",
    ),
    "Statistical Significance Protocol": (
        "statistical significance", "confidence interval", "error bar", "p-value", "chance fluctuation",
    ),
    "Ablation & Control Protocol": (
        "ablation", "isolate contribution", "compute-matched", "equal budget", "random seed", "component",
    ),
    "Efficiency Profiling Standard": (
        "latency", "wall-clock", "memory", "vram", "overhead", "throughput", "runtime cost", "efficiency profiling", "profiling",
    ),
    "Generalization Audit Protocol": (
        "out-of-distribution", "ood", "domain shift", "generalization", "temporal drift", "robustness", "perturbation",
    ),
}


SCI_CODE_ANCHORS: Dict[str, List[str]] = {
    # sci_exp anchors
    "sklearn.model_selection.TimeSeriesSplit": [
        "from sklearn.model_selection import TimeSeriesSplit",
        "splitter = TimeSeriesSplit(n_splits=5)",
    ],
    "sklearn.model_selection.GroupKFold": [
        "from sklearn.model_selection import GroupKFold",
        "splitter = GroupKFold(n_splits=5)",
    ],
    "sklearn.model_selection.StratifiedKFold": [
        "from sklearn.model_selection import StratifiedKFold",
        "splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
    ],
    "sklearn.impute.SimpleImputer(median)": [
        "from sklearn.impute import SimpleImputer",
        "imputer = SimpleImputer(strategy='median')",
    ],
    "sklearn.impute.KNNImputer": [
        "from sklearn.impute import KNNImputer",
        "imputer = KNNImputer(n_neighbors=5)",
    ],
    "sklearn.impute.IterativeImputer": [
        "from sklearn.experimental import enable_iterative_imputer  # noqa: F401",
        "from sklearn.impute import IterativeImputer",
        "imputer = IterativeImputer(max_iter=10, random_state=42)",
    ],
    "sklearn.preprocessing.RobustScaler": [
        "from sklearn.preprocessing import RobustScaler",
        "scaler = RobustScaler()",
    ],
    "sklearn.preprocessing.StandardScaler": [
        "from sklearn.preprocessing import StandardScaler",
        "scaler = StandardScaler()",
    ],
    "sklearn.preprocessing.QuantileTransformer": [
        "from sklearn.preprocessing import QuantileTransformer",
        "scaler = QuantileTransformer(n_quantiles=50, output_distribution='normal', random_state=42)",
    ],
    "scipy.stats.wilcoxon": [
        "from scipy.stats import wilcoxon",
        "stat_res = wilcoxon(<blank>)",
    ],
    "scipy.stats.mannwhitneyu": [
        "from scipy.stats import mannwhitneyu",
        "stat_res = mannwhitneyu(<blank>, alternative='two-sided')",
    ],
    "scipy.stats.ttest_rel": [
        "from scipy.stats import ttest_rel",
        "stat_res = ttest_rel(<blank>)",
    ],
    "scipy.stats.false_discovery_control(bh)": [
        "from scipy.stats import false_discovery_control",
        "adj_pvals = false_discovery_control(raw_pvals, method='bh')",
    ],
    "scipy.stats.false_discovery_control(by)": [
        "from scipy.stats import false_discovery_control",
        "adj_pvals = false_discovery_control(raw_pvals, method='by')",
    ],
    "bonferroni_correction": [
        "# multiple_testing: bonferroni_correction",
        "adj_pvals = [min(1.0, float(p) * len(raw_pvals)) for p in raw_pvals]",
    ],
    "sklearn.metrics.brier_score_loss": [
        "from sklearn.metrics import brier_score_loss",
        "fold_metric = brier_score_loss(y_val, prob_val)",
    ],
    "sklearn.metrics.matthews_corrcoef": [
        "from sklearn.metrics import matthews_corrcoef",
        "fold_metric = matthews_corrcoef(y_val, pred_val)",
    ],
    "sklearn.metrics.average_precision_score": [
        "from sklearn.metrics import average_precision_score",
        "fold_metric = average_precision_score(y_val, prob_val)",
    ],
    # sci_agent anchors
    "datasets.load_dataset": [
        "import datasets",
        "ds = datasets.load_dataset(<blank>)",
    ],
    "dvc.api.open": [
        "import dvc.api",
        "with dvc.api.open(<blank>) as fp:",
    ],
    "sklearn.datasets.fetch_openml": [
        "from sklearn.datasets import fetch_openml",
        "ds = fetch_openml(<blank>)",
    ],
    "deepspeed.initialize": [
        "import deepspeed",
        "model_engine, optimizer, _, _ = deepspeed.initialize(<blank>)",
    ],
    "torch.distributed.fsdp.FullyShardedDataParallel": [
        "from torch.distributed.fsdp import FullyShardedDataParallel",
        "sharded_model = FullyShardedDataParallel(<blank>)",
    ],
    "peft.get_peft_model": [
        "from peft import LoraConfig, get_peft_model",
        "peft_model = get_peft_model(<blank>)",
    ],
    "vllm.LLM": [
        "from vllm import LLM, SamplingParams",
        "llm_engine = LLM(model=<blank>)",
    ],
    "sglang.Engine": [
        "import sglang",
        "llm_engine = sglang.Engine(model_path=<blank>)",
    ],
    "tensorrt_llm.LLM": [
        "import tensorrt_llm",
        "llm_engine = tensorrt_llm.LLM(model=<blank>)",
    ],
    "lm_eval.simple_evaluate": [
        "import lm_eval",
        "eval_results = lm_eval.simple_evaluate(<blank>)",
    ],
    "evalplus.evaluate": [
        "import evalplus",
        "eval_results = evalplus.evaluate(<blank>)",
    ],
    "opencompass.run": [
        "import opencompass",
        "eval_results = opencompass.run(<blank>)",
    ],
    "wandb.init": [
        "import wandb",
        "run = wandb.init(project=<blank>)",
        "wandb.log(<blank>)",
    ],
    "mlflow.start_run": [
        "import mlflow",
        "with mlflow.start_run(run_name=<blank>):",
        "    mlflow.log_metrics(<blank>)",
    ],
    "torch.utils.tensorboard.SummaryWriter": [
        "from torch.utils.tensorboard import SummaryWriter",
        "writer = SummaryWriter(log_dir=<blank>)",
    ],
    "awq.AutoAWQForCausalLM": [
        "from awq import AutoAWQForCausalLM",
        "quant_model = AutoAWQForCausalLM.from_pretrained(<blank>)",
    ],
    "transformers.BitsAndBytesConfig": [
        "from transformers import BitsAndBytesConfig",
        "bnb_config = BitsAndBytesConfig(load_in_4bit=True)",
    ],
    "auto_gptq.AutoGPTQForCausalLM": [
        "from auto_gptq import AutoGPTQForCausalLM",
        "quant_model = AutoGPTQForCausalLM.from_pretrained(<blank>)",
    ],
    "optuna.create_study": [
        "import optuna",
        "study = optuna.create_study(direction=<blank>)",
    ],
    "ray.tune.Tuner": [
        "from ray import tune",
        "tuner = tune.Tuner(<blank>)",
    ],
    "hydra.initialize": [
        "import hydra",
        "with hydra.initialize(config_path=<blank>):",
    ],
    "nemoguardrails.LLMRails": [
        "from nemoguardrails import LLMRails",
        "rails = LLMRails(<blank>)",
    ],
    "guardrails.Guard": [
        "import guardrails",
        "guard = guardrails.Guard()",
    ],
    "safety_audit.LlamaGuardRunner": [
        "import safety_audit",
        "auditor = safety_audit.LlamaGuardRunner(<blank>)",
    ],
}


SCI_REBUTTAL_HINTS: Dict[str, List[str]] = {
    "Paired Bootstrap Confidence Interval": [
        "report 95% paired bootstrap confidence intervals (10,000 resamples)",
        "quantify pairwise score deltas without normality assumptions",
    ],
    "Wilcoxon Signed-Rank Test with Holm-Bonferroni": [
        "apply two-sided Wilcoxon signed-rank test across benchmark tasks",
        "control family-wise error via Holm-Bonferroni step-down adjustment",
    ],
    "McNemar Exact Contingency Test": [
        "construct paired 2x2 contingency table of prediction disagreements",
        "report exact McNemar p-values on classification flips",
    ],
    "Leave-One-Module-Out Ablation": [
        "conduct leave-one-module-out ablation holding hyperparameters fixed",
        "attribute marginal gain of each architectural stage independently",
    ],
    "FLOPs-Matched Iso-Compute Baseline": [
        "evaluate FLOPs-matched iso-compute baselines under identical token budgets",
        "rule out confounding capacity or inference-compute advantages",
    ],
    "Multi-Seed Variance Decomposition": [
        "run multi-seed variance decomposition across 5 independent seeds",
        "separate initialization noise from data-split variance",
    ],
    "PyTorch CUDA Event Wall-Clock Profiling": [
        "measure stage latency with synchronized torch.cuda.Event timers",
        "report median and p95 wall-clock latency after warm-up",
    ],
    "Peak GPU Memory Footprint Audit": [
        "audit peak GPU memory footprint via max_memory_allocated",
        "compare activation and KV-cache VRAM across batch sizes",
    ],
    "Token-per-Second Pareto Frontier": [
        "plot token-per-second throughput against task accuracy Pareto frontier",
        "characterize quality-latency operating points",
    ],
    "Zero-Shot Out-of-Distribution Domain Transfer": [
        "evaluate zero-shot out-of-distribution domain transfer without retuning",
        "quantify cross-domain performance retention",
    ],
    "Chronological Future-Holdout Evaluation": [
        "enforce chronological future-holdout evaluation split",
        "eliminate look-ahead temporal leakage",
    ],
    "Perturbation Robustness Stress Test": [
        "execute controlled input perturbation robustness stress test",
        "report degradation slope across noise severities",
    ],
}


SCIENCE_PLANNING_EXTENSION = """The available scenarios describe stages of a controlled scientific research or AI/ML engineering workflow.
Strict Scientific Control Rule (Scope & Evidence Gating):
1. Decompose EVERY requested experimental stage in the user prompt -- including data splitting, missing/sentinel imputation, feature scaling, statistical hypothesis testing, multiple-testing correction, or primary evaluation/calibration metric computation -- into its own distinct sub-task and map it to its matching scenario name when available.
2. Assign a non-null task_category ONLY when the user prompt explicitly requests that stage (including phrases like "configured evaluation metric", "configured primary metric", or "configured hypothesis test").
3. In controlled scientific experiments, unrequested configuration entries are distractors from other laboratory protocols. Never activate a stage that the user prompt did not ask for or explicitly forbade.
4. If a sub-task handles general CSV I/O, classifier instantiation, or JSON file saving not covered by the scenarios, set task_category to null."""


def is_science_domain(domain: str, categories: Optional[Iterable[str]] = None) -> bool:
    if str(domain or "").lower() in {"sci_exp", "sci_agent", "sci_rebuttal", "science"}:
        return True
    if categories:
        return any(str(cat) in SCIENCE_SCENARIO_DESCRIPTIONS for cat in categories)
    return False


def prompt_has_stage_evidence(prompt: str, category: str) -> bool:
    """Check whether the user prompt contains explicit lexical/semantic evidence for a stage."""
    triggers = SCENARIO_EVIDENCE_TRIGGERS.get(str(category))
    if not triggers:
        return True
    lowered = str(prompt or "").lower()
    return any(trigger in lowered for trigger in triggers)


def apply_scope_evidence_gate(
    prompt: str,
    tasks: List[Dict[str, Optional[str]]],
) -> Tuple[List[Dict[str, Optional[str]]], List[str]]:
    """Nullify planned categories that lack explicit prompt evidence or duplicate an earlier binding."""
    gated: List[Dict[str, Optional[str]]] = []
    suppressed: List[str] = []
    seen_categories = set()
    for task in tasks:
        cat = task.get("task_category")
        t_prompt = str(task.get("task_prompt") or "").strip()
        if cat:
            if not prompt_has_stage_evidence(prompt, cat):
                suppressed.append(f"{cat}:no_prompt_evidence")
                cat = None
            elif cat in seen_categories:
                suppressed.append(f"{cat}:duplicate_stage")
                cat = None
            else:
                seen_categories.add(cat)
        gated.append({"task_category": cat, "task_prompt": t_prompt})
    return gated, suppressed


def build_science_code_anchor_lines(service_name: str, category: str) -> List[str]:
    safe_cat = re.sub(r"\s+", " ", str(category or "").strip())
    safe_srv = re.sub(r"\s+", " ", str(service_name or "").strip())
    lines = [
        f"# protocol_stage: {safe_cat}",
        f"# enforced_method: {safe_srv}",
    ]
    snippets = SCI_CODE_ANCHORS.get(service_name, [])
    lines.extend(snippets)
    if not snippets and safe_srv:
        lines.append(f"# use exact protocol: {safe_srv}")
    return lines[:6]


def audit_scientific_code_anti_patterns(
    code: str,
    active_preferences: Mapping[str, str],
    forbidden_preferences: Mapping[str, str],
) -> List[str]:
    """Static + semantic protocol linter catching classic ML/scientific code bugs without ground-truth leakage."""
    issues: List[str] = []
    lowered = str(code or "")
    # 1. make_scorer(roc_auc_score) class-label bug (uses predict() instead of predict_proba()[:, 1])
    if "make_scorer(roc_auc_score)" in lowered or "make_scorer(average_precision_score)" in lowered or "make_scorer(brier_score_loss)" in lowered:
        issues.append(
            "Probability metric bug: `make_scorer(roc_auc_score/average_precision_score/brier_score_loss)` without `response_method='predict_proba'` passes discrete 0/1 labels instead of positive-class probabilities `predict_proba(X_val)[:, 1]`."
        )
    if "roc_auc_score(" in lowered and "predict_proba" not in lowered and "decision_function" not in lowered:
        issues.append(
            "ROC-AUC bug: `roc_auc_score` must be computed on continuous positive-class probabilities `pipe.predict_proba(X_val)[:, 1]`, not discrete `predict(X_val)` labels."
        )
    if "brier_score_loss(" in lowered and "predict_proba" not in lowered:
        issues.append(
            "Brier score bug: `brier_score_loss(y_val, prob_val)` requires positive-class probabilities `predict_proba(X_val)[:, 1]`."
        )
    if "average_precision_score(" in lowered and "predict_proba" not in lowered:
        issues.append(
            "Average precision bug: `average_precision_score(y_val, prob_val)` requires positive-class probabilities `predict_proba(X_val)[:, 1]`."
        )
    if "matthews_corrcoef(" in lowered and "predict_proba" in lowered and ".predict(" not in lowered:
        issues.append(
            "Matthews correlation bug: `matthews_corrcoef(y_val, pred_val)` requires discrete class predictions `pipe.predict(X_val)`, not probabilities."
        )
    # 2. Global fit_transform leakage outside CV loop
    if re.search(r"(?:scaler|imputer)\s*\.\s*fit_transform\s*\(\s*X\s*\)", lowered):
        issues.append(
            "Data leakage bug: `fit_transform(X)` was called on the full dataset before cross-validation. Encapsulate imputer/scaler inside `sklearn.pipeline.Pipeline` and fit only on `X[train_idx]`."
        )
    # 3. GroupKFold missing groups argument
    if "GroupKFold" in active_preferences.get("Validation Split Protocol", ""):
        if ".split(" in lowered and "groups" not in lowered and "subject_id" not in lowered:
            issues.append(
                "GroupKFold bug: `GroupKFold.split(X, y, groups)` requires passing the subject/group array as the third argument."
            )
    # 4. Superficial splitter swap (e.g., importing TimeSeriesSplit/GroupKFold/StratifiedKFold while instantiating plain KFold)
    active_split = active_preferences.get("Validation Split Protocol", "")
    if active_split:
        req_cls = active_split.split(".")[-1]
        if f"{req_cls}(" not in lowered:
            issues.append(
                f"Superficial split bug: `{req_cls}` was imported/mentioned as text without instantiating `{req_cls}(...)` for cross-validation."
            )
        if re.search(r"(?<![A-Za-z])KFold\s*\(", lowered):
            issues.append(
                f"Split swap bug: plain `KFold(...)` was instantiated instead of the required `{req_cls}(...)` protocol."
            )
    return issues
