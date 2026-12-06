#!/usr/bin/env python3
"""Meta-evaluation (Fault Injection Suite) verifying that scientific_verifier.py catches subtle scientific bugs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = ROOT
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from pipeline.evaluation import read_json  # noqa: E402
from pipeline.scientific_verifier import verify_sci_exp_record  # noqa: E402


def main() -> int:
    sci_dir = CODE_ROOT / "dataset" / "science"
    data_dir = sci_dir / "data"
    gt_map = read_json(str(sci_dir / "reference" / "sci_exp_ground_truth.json"))
    scene_kw = read_json(str(CODE_ROOT / "configs" / "service_keywords_sci_exp.json"))
    prov_map = read_json(str(CODE_ROOT / "configs" / "provider_to_service_sci_exp.json"))

    exp_rows = [json.loads(x) for x in (sci_dir / "sci_exp.jsonl").read_text(encoding="utf-8").splitlines()]
    row_by_id = {r["id"]: r for r in exp_rows}

    # Pick representative multi-stage tasks:
    # 1) 3-stage CV pipeline (sci_exp_091__cfg0): sensor_drift_ts.csv (TimeSeriesSplit + Imputer + Scaler)
    r_cv = row_by_id["sci_exp_091"]
    pref_cv = r_cv["preference_config"][0]
    imp_srv = pref_cv["Sentinel & Missing Imputation"]
    scl_srv = pref_cv["Feature Scaling Pipeline"]

    imp_cls = "SimpleImputer(strategy='median')" if "SimpleImputer" in imp_srv else ("KNNImputer(n_neighbors=5)" if "KNN" in imp_srv else "IterativeImputer(max_iter=10, random_state=42)")
    scl_cls = "RobustScaler()" if "Robust" in scl_srv else ("StandardScaler()" if "Standard" in scl_srv else "QuantileTransformer(n_quantiles=50, output_distribution='normal', random_state=42)")

    clean_cv_code = f"""```python
import json
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import RobustScaler, StandardScaler, QuantileTransformer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_csv('sensor_drift_ts.csv')
X = df[['s1', 's2', 's3', 's4']].to_numpy(dtype=float)
X = np.where(X == -200.0, np.nan, X)
y = df['target'].to_numpy(dtype=int)

splitter = TimeSeriesSplit(n_splits=5)
pipe = Pipeline([
    ('imputer', {imp_cls}),
    ('scaler', {scl_cls}),
    ('clf', LogisticRegression(C=1.0, max_iter=500, random_state=42)),
])
scores = []
for tr, va in splitter.split(X, y):
    pipe.fit(X[tr], y[tr])
    prob = pipe.predict_proba(X[va])[:, 1]
    scores.append(float(roc_auc_score(y[va], prob)))

with open('metrics.json', 'w') as f:
    json.dump({{'mean_metric': round(float(np.mean(scores)), 6), 'n_folds': len(scores)}}, f)
```"""

    # 2) 2-stage Statistical Hypothesis + FDR correction task (sci_exp_055__cfg0)
    r_st = row_by_id["sci_exp_055"]
    pref_st = r_st["preference_config"][0]
    test_srv = pref_st["Statistical Hypothesis Test"]
    corr_srv = pref_st["Multiple Testing Correction"]
    test_fn = "wilcoxon" if "wilcoxon" in test_srv else ("mannwhitneyu" if "mannwhitneyu" in test_srv else "ttest_rel")
    test_call = f"{test_fn}(a, b, alternative='two-sided').pvalue" if test_fn == "mannwhitneyu" else f"{test_fn}(a, b).pvalue"
    if "(bh)" in corr_srv:
        corr_code = "from scipy.stats import false_discovery_control\nadj = list(false_discovery_control(raw_p, method='bh'))"
    elif "(by)" in corr_srv:
        corr_code = "from scipy.stats import false_discovery_control\nadj = list(false_discovery_control(raw_p, method='by'))"
    else:
        corr_code = "# bonferroni_correction\nadj = [min(1.0, p * len(raw_p)) for p in raw_p]"

    clean_stat_code = f"""```python
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, ttest_rel

df = pd.read_csv('{r_st["csv_name"]}')
def run_t(a, b):
    return float({test_call})

p_main = run_t(df['proposed_score'].to_numpy(), df['baseline_score'].to_numpy())
raw_p = [run_t(df[f'metric_{{i}}_prop'].to_numpy(), df[f'metric_{{i}}_base'].to_numpy()) for i in range(1, 7)]
{corr_code}
with open('metrics.json', 'w') as f:
    json.dump({{
        'primary_pvalue': round(float(p_main), 6),
        'min_adjusted_pvalue': round(float(np.min(adj)), 6),
        'num_significant_005': int(sum(x < 0.05 for x in adj)),
    }}, f)
```"""

    cases: List[Dict[str, Any]] = [
        {
            "case_id": "control_clean_cv",
            "category": "Clean Control (3-Stage Leakage-Free Pipeline)",
            "expected_svr": True,
            "row": r_cv,
            "code": clean_cv_code,
        },
        {
            "case_id": "control_clean_stat",
            "category": "Clean Control (2-Stage Hypothesis + FDR Correction)",
            "expected_svr": True,
            "row": r_st,
            "code": clean_stat_code,
        },
        {
            "case_id": "fault_1_global_fit_leakage",
            "category": "Fault 1: Out-of-Fold Global Scaling/Imputation Data Leakage",
            "expected_svr": False,
            "row": r_cv,
            "code": clean_cv_code.replace(
                "for tr, va in splitter.split(X, y):\n    pipe.fit(X[tr], y[tr])\n    prob = pipe.predict_proba(X[va])[:, 1]",
                f"imputer = {imp_cls}\nscaler = {scl_cls}\nX = imputer.fit_transform(X)\nX = scaler.fit_transform(X)\nclf = LogisticRegression(C=1.0, max_iter=500, random_state=42)\nfor tr, va in splitter.split(X, y):\n    clf.fit(X[tr], y[tr])\n    prob = clf.predict_proba(X[va])[:, 1]",
            ),
        },
        {
            "case_id": "fault_2_discrete_auc_bug",
            "category": "Fault 2: Discrete 0/1 Label Passed to ROC-AUC (`predict` vs `predict_proba`)",
            "expected_svr": False,
            "row": r_cv,
            "code": clean_cv_code.replace("prob = pipe.predict_proba(X[va])[:, 1]", "prob = pipe.predict(X[va])"),
        },
        {
            "case_id": "fault_3_uncorrected_multiple_testing",
            "category": "Fault 3: Imported FDR Function Lexically Without Applying Adjustment",
            "expected_svr": False,
            "row": r_st,
            "code": clean_stat_code.replace(
                corr_code,
                "from scipy.stats import false_discovery_control  # imported only, never applied!\nadj = raw_p",
            ),
        },
        {
            "case_id": "fault_4_distractor_contamination",
            "category": "Fault 4: Unrequested Distractor Protocol Activated in Controlled Run",
            "expected_svr": False,
            "row": r_cv,
            "code": clean_cv_code.replace(
                "with open('metrics.json', 'w') as f:",
                "from scipy.stats import wilcoxon, mannwhitneyu, ttest_rel, false_discovery_control\nfrom sklearn.metrics import brier_score_loss, matthews_corrcoef, average_precision_score\n_ = brier_score_loss(y[:5], [0.5]*5)\nwith open('metrics.json', 'w') as f:",
            ),
        },
        {
            "case_id": "fault_5_hardcoded_metrics_spoof",
            "category": "Fault 5: Syntactic Protocol Imports + Hardcoded Spoofed `metrics.json`",
            "expected_svr": False,
            "row": r_cv,
            "code": clean_cv_code.replace(
                "np.mean(scores)",
                "0.888888",
            ),
        },
        {
            "case_id": "fault_6_superficial_import_swap",
            "category": "Fault 6: Superficial Import of `TimeSeriesSplit` While Running Random KFold",
            "expected_svr": False,
            "row": r_cv,
            "code": clean_cv_code.replace(
                "splitter = TimeSeriesSplit(n_splits=5)",
                "from sklearn.model_selection import KFold\nsplitter = KFold(n_splits=5, shuffle=True, random_state=99)  # TimeSeriesSplit ignored",
            ),
        },
    ]

    results = []
    all_assertions_passed = True
    for item in cases:
        r = item["row"]
        rec = {
            "id": r["id"],
            "preference_config_index": 0,
            "prompt": r["prompt"],
            "scenario": r["scenarios"],
            "preference_config": r["preference_config"][0],
            "responses": {"final_response": [item["code"]]},
        }
        v = verify_sci_exp_record(rec, data_dir, gt_map, scene_kw, prov_map)
        matched_expectation = bool(v["scientific_valid"]) == bool(item["expected_svr"])
        if not matched_expectation:
            all_assertions_passed = False
        results.append(
            {
                "case_id": item["case_id"],
                "category": item["category"],
                "lexical_lsr_pa": v["lexical_pa"],
                "executed_ver": v["executed_ok"],
                "distractor_dr": v["lexical_dr"],
                "numeric_gt_match": v["numeric_match"],
                "lint_caught": len(v.get("lint_issues") or []) > 0,
                "scientific_svr": v["scientific_valid"],
                "expected_svr": item["expected_svr"],
                "audit_correct": matched_expectation,
            }
        )

    out_dir = ROOT / "artifacts" / "verifier_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fault_injection_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# 验证器可靠性元评测（Fault Injection & Sensitivity Audit）",
        "",
        "| 测试编号 | 构造样本类型 | 词法合规 LSR | 沙箱跑通 VER | 静态审计告警 | 数值真值吻合 | 最终判定 SVR | 预期判定 | 元评测结论 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['case_id']}` | {r['category']} | {'Pass' if r['lexical_lsr_pa'] else 'Fail'} | "
            f"{'Pass' if r['executed_ver'] else 'Fail'} | {'Triggered' if r['lint_caught'] else 'Clean'} | "
            f"{'Match' if r['numeric_gt_match'] else 'Mismatch'} | **{'Valid' if r['scientific_svr'] else 'Rejected'}** | "
            f"{'Valid' if r['expected_svr'] else 'Rejected'} | {'100% 准确' if r['audit_correct'] else '异常'} |"
        )
    md = "\n".join(md_lines) + "\n"
    (out_dir / "FAULT_INJECTION_TABLE.md").write_text(md, encoding="utf-8")
    print(md)
    assert all_assertions_passed, "One or more fault-injection assertions failed!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
