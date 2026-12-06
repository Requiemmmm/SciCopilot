# 验证器可靠性元评测（Fault Injection & Sensitivity Audit）

| 测试编号 | 构造样本类型 | 词法合规 LSR | 沙箱跑通 VER | 静态审计告警 | 数值真值吻合 | 最终判定 SVR | 预期判定 | 元评测结论 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `control_clean_cv` | Clean Control (3-Stage Leakage-Free Pipeline) | Pass | Pass | Clean | Match | **Valid** | Valid | 100% 准确 |
| `control_clean_stat` | Clean Control (2-Stage Hypothesis + FDR Correction) | Pass | Pass | Clean | Match | **Valid** | Valid | 100% 准确 |
| `fault_1_global_fit_leakage` | Fault 1: Out-of-Fold Global Scaling/Imputation Data Leakage | Pass | Pass | Triggered | Match | **Rejected** | Rejected | 100% 准确 |
| `fault_2_discrete_auc_bug` | Fault 2: Discrete 0/1 Label Passed to ROC-AUC (`predict` vs `predict_proba`) | Pass | Pass | Triggered | Mismatch | **Rejected** | Rejected | 100% 准确 |
| `fault_3_uncorrected_multiple_testing` | Fault 3: Imported FDR Function Lexically Without Applying Adjustment | Fail | Pass | Clean | Match | **Rejected** | Rejected | 100% 准确 |
| `fault_4_distractor_contamination` | Fault 4: Unrequested Distractor Protocol Activated in Controlled Run | Pass | Pass | Clean | Match | **Rejected** | Rejected | 100% 准确 |
| `fault_5_hardcoded_metrics_spoof` | Fault 5: Syntactic Protocol Imports + Hardcoded Spoofed `metrics.json` | Pass | Pass | Clean | Mismatch | **Rejected** | Rejected | 100% 准确 |
| `fault_6_superficial_import_swap` | Fault 6: Superficial Import of `TimeSeriesSplit` While Running Random KFold | Pass | Pass | Triggered | Match | **Rejected** | Rejected | 100% 准确 |
