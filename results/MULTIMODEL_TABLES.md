# SciWorkflow-Bench 三基座跨家族全量主表（3 Models × 1,200 可执行实例）

## Table 1A: 双域综合主表（`SciWorkflow-Bench` Total, N = 1,200 可执行实例 / 模型）

| 基座模型 | 方法 | N | LSR (PA) ↑ | I-LSR (IA) ↑ | DAR (DR) ↓ | VER ↑ | **SVR ↑** | Δ(LSR-SVR) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-32B (32B Open-Source)` | Zero-shot Prompting | 1200 | 92.17% | 94.22% | 90.42% | 40.50% | **1.83%** | 90.34 pp |
| `Qwen3-32B (32B Open-Source)` | Grouped Prompting | 1200 | 97.67% | 98.74% | 80.17% | 53.92% | **11.75%** | 85.92 pp |
| `Qwen3-32B (32B Open-Source)` | Step-wise Prompting | 1200 | 97.58% | 99.05% | 81.83% | 51.08% | **11.25%** | 86.33 pp |
| `Qwen3-32B (32B Open-Source)` | Grouped + Blind Audit Repair | 1200 | 98.50% | 99.45% | 65.17% | 73.83% | **30.00%** | 68.50 pp |
| `Qwen3-32B (32B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 1200 | 98.92% | 99.60% | 17.00% | 70.75% | **48.92%** | 50.00 pp |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 1200 | 99.83% | 99.91% | 14.17% | 83.92% | **66.08%** | 33.75 pp |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 1200 | 99.83% | 99.91% | 13.92% | 89.58% | **74.08%** | 25.75 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | Zero-shot Prompting | 1200 | 97.17% | 98.96% | 94.75% | 31.83% | **1.75%** | 95.42 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped Prompting | 1200 | 98.67% | 99.48% | 91.25% | 40.58% | **5.08%** | 93.59 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | Step-wise Prompting | 1200 | 97.58% | 99.11% | 79.42% | 45.08% | **10.50%** | 87.08 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped + Blind Audit Repair | 1200 | 98.33% | 99.35% | 83.67% | 50.75% | **11.17%** | 87.16 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 1200 | 97.50% | 98.99% | 35.50% | 58.08% | **32.58%** | 64.92 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 1200 | 89.67% | 91.86% | 18.42% | 61.92% | **40.83%** | 48.84 pp |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 1200 | 98.58% | 99.48% | 22.50% | 79.58% | **57.00%** | 41.58 pp |
| `GPT-6-Luna (Proprietary API)` | Zero-shot Prompting | 1200 | 93.50% | 97.17% | 81.08% | 63.50% | **9.92%** | 83.58 pp |
| `GPT-6-Luna (Proprietary API)` | Grouped Prompting | 1200 | 96.00% | 98.25% | 67.33% | 64.00% | **16.50%** | 79.50 pp |
| `GPT-6-Luna (Proprietary API)` | Step-wise Prompting | 1200 | 95.25% | 97.79% | 56.50% | 61.17% | **26.92%** | 68.33 pp |
| `GPT-6-Luna (Proprietary API)` | Grouped + Blind Audit Repair | 1200 | 96.50% | 98.59% | 70.75% | 70.58% | **22.08%** | 74.42 pp |
| `GPT-6-Luna (Proprietary API)` | Vanilla COPILOT (EMNLP'26) | 1200 | 97.42% | 98.99% | 17.00% | 68.75% | **50.00%** | 47.42 pp |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Gen-Only, No Repair) | 1200 | 97.75% | 99.11% | 16.08% | 72.92% | **57.83%** | 39.92 pp |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Full + Blind Audit Repair) | 1200 | 97.58% | 99.05% | 13.58% | 74.67% | **61.17%** | 36.41 pp |

## Table 1B: 分域详细主表（`SciExp-Code` N=840 vs. `SciAgent-Tools` N=360）

| 基座模型 | 方法 | `SciExp` LSR ↑ | `SciExp` DAR ↓ | `SciExp` VER ↑ | **`SciExp` SVR ↑** | `SciAgent` LSR ↑ | `SciAgent` DAR ↓ | `SciAgent` VER ↑ | **`SciAgent` SVR ↑** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-32B (32B Open-Source)` | Zero-shot Prompting | 95.24% | 89.29% | 41.90% | **2.50%** | 85.00% | 93.06% | 37.22% | **0.28%** |
| `Qwen3-32B (32B Open-Source)` | Grouped Prompting | 99.29% | 75.71% | 59.64% | **15.71%** | 93.89% | 90.56% | 40.56% | **2.50%** |
| `Qwen3-32B (32B Open-Source)` | Step-wise Prompting | 99.76% | 78.81% | 54.64% | **14.40%** | 92.50% | 88.89% | 42.78% | **3.89%** |
| `Qwen3-32B (32B Open-Source)` | Grouped + Blind Audit Repair | 100.00% | 57.26% | 85.95% | **39.88%** | 95.00% | 83.61% | 45.56% | **6.94%** |
| `Qwen3-32B (32B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 99.88% | 21.07% | 74.76% | **50.00%** | 96.67% | 7.50% | 61.39% | **46.39%** |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 99.88% | 17.86% | 92.26% | **73.10%** | 99.72% | 5.56% | 64.44% | **49.72%** |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 99.88% | 18.10% | 97.26% | **81.19%** | 99.72% | 4.17% | 71.67% | **57.50%** |
| `GLM-4-9B-0414 (9B Open-Source)` | Zero-shot Prompting | 99.29% | 93.69% | 28.10% | **2.38%** | 92.22% | 97.22% | 40.56% | **0.28%** |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped Prompting | 99.88% | 90.36% | 34.05% | **5.60%** | 95.83% | 93.33% | 55.83% | **3.89%** |
| `GLM-4-9B-0414 (9B Open-Source)` | Step-wise Prompting | 99.17% | 81.67% | 38.69% | **9.88%** | 93.89% | 74.17% | 60.00% | **11.94%** |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped + Blind Audit Repair | 99.88% | 84.17% | 55.24% | **12.38%** | 94.72% | 82.50% | 40.28% | **8.33%** |
| `GLM-4-9B-0414 (9B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 98.21% | 50.12% | 55.83% | **24.17%** | 95.83% | 1.39% | 63.33% | **52.22%** |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 98.81% | 25.83% | 63.45% | **44.29%** | 68.33% | 1.11% | 58.33% | **32.78%** |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 98.81% | 31.19% | 87.98% | **59.76%** | 98.06% | 2.22% | 60.00% | **50.56%** |
| `GPT-6-Luna (Proprietary API)` | Zero-shot Prompting | 99.88% | 84.88% | 90.71% | **14.17%** | 78.61% | 72.22% | 0.00% | **0.00%** |
| `GPT-6-Luna (Proprietary API)` | Grouped Prompting | 99.40% | 75.83% | 90.36% | **22.98%** | 88.06% | 47.50% | 2.50% | **1.39%** |
| `GPT-6-Luna (Proprietary API)` | Step-wise Prompting | 99.17% | 60.48% | 85.71% | **37.74%** | 86.11% | 47.22% | 3.89% | **1.67%** |
| `GPT-6-Luna (Proprietary API)` | Grouped + Blind Audit Repair | 100.00% | 68.45% | 98.81% | **30.71%** | 88.33% | 76.11% | 4.72% | **1.94%** |
| `GPT-6-Luna (Proprietary API)` | Vanilla COPILOT (EMNLP'26) | 99.17% | 22.14% | 97.50% | **70.95%** | 93.33% | 5.00% | 1.67% | **1.11%** |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Gen-Only, No Repair) | 99.40% | 20.48% | 100.00% | **79.05%** | 93.89% | 5.83% | 9.72% | **8.33%** |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Full + Blind Audit Repair) | 99.40% | 17.86% | 100.00% | **81.67%** | 93.33% | 3.61% | 15.56% | **13.33%** |

## Table 1C: 跨阶段协议耦合复杂度分层（`SciExp-Code` Stage 1→4 SVR %）

| 基座模型 | 方法 | 1-Stage (N=120) | 2-Stage (N=270) | 3-Stage (N=285) | **4-Stage (N=165)** | 4-Stage DAR ↓ |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-32B (32B Open-Source)` | Zero-shot Prompting | 4.17% | 2.96% | 2.11% | **1.21%** | 98.79% |
| `Qwen3-32B (32B Open-Source)` | Grouped Prompting | 25.00% | 13.70% | 16.49% | **10.91%** | 73.94% |
| `Qwen3-32B (32B Open-Source)` | Step-wise Prompting | 11.67% | 13.70% | 23.51% | **1.82%** | 94.55% |
| `Qwen3-32B (32B Open-Source)` | Grouped + Blind Audit Repair | 29.17% | 32.59% | 48.77% | **44.24%** | 47.27% |
| `Qwen3-32B (32B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 79.17% | 42.96% | 49.47% | **41.21%** | 7.88% |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 81.67% | 59.63% | 80.35% | **76.36%** | 7.27% |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 81.67% | 72.22% | 84.21% | **90.30%** | 8.48% |
| `GLM-4-9B-0414 (9B Open-Source)` | Zero-shot Prompting | 0.00% | 2.96% | 4.21% | **0.00%** | 100.00% |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped Prompting | 2.50% | 4.81% | 10.88% | **0.00%** | 100.00% |
| `GLM-4-9B-0414 (9B Open-Source)` | Step-wise Prompting | 8.33% | 7.04% | 18.95% | **0.00%** | 100.00% |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped + Blind Audit Repair | 9.17% | 12.96% | 17.19% | **5.45%** | 88.48% |
| `GLM-4-9B-0414 (9B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 40.00% | 13.33% | 32.63% | **15.76%** | 60.00% |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 48.33% | 36.30% | 42.81% | **56.97%** | 8.48% |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 67.50% | 54.81% | 51.93% | **75.76%** | 7.88% |
| `GPT-6-Luna (Proprietary API)` | Zero-shot Prompting | 4.17% | 19.63% | 21.40% | **0.00%** | 100.00% |
| `GPT-6-Luna (Proprietary API)` | Grouped Prompting | 33.33% | 27.04% | 28.07% | **0.00%** | 100.00% |
| `GPT-6-Luna (Proprietary API)` | Step-wise Prompting | 43.33% | 39.26% | 51.58% | **7.27%** | 91.52% |
| `GPT-6-Luna (Proprietary API)` | Grouped + Blind Audit Repair | 35.83% | 32.22% | 34.04% | **18.79%** | 78.18% |
| `GPT-6-Luna (Proprietary API)` | Vanilla COPILOT (EMNLP'26) | 75.83% | 62.59% | 80.00% | **65.45%** | 16.36% |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Gen-Only, No Repair) | 80.83% | 72.22% | 81.40% | **84.85%** | 15.15% |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Full + Blind Audit Repair) | 80.83% | 72.22% | 84.56% | **92.73%** | 7.27% |

## Table 1D: 智能体工具编排复杂度分层（`SciAgent-Tools` Stage 2→4 SVR %）

| 基座模型 | 方法 | 2-Stage (N=105) | 3-Stage (N=150) | **4-Stage (N=105)** | 4-Stage DAR ↓ |
|---|---|---:|---:|---:|---:|
| `Qwen3-32B (32B Open-Source)` | Zero-shot Prompting | 0.95% | 0.00% | **0.00%** | 96.19% |
| `Qwen3-32B (32B Open-Source)` | Grouped Prompting | 2.86% | 3.33% | **0.95%** | 89.52% |
| `Qwen3-32B (32B Open-Source)` | Step-wise Prompting | 1.90% | 6.00% | **2.86%** | 81.90% |
| `Qwen3-32B (32B Open-Source)` | Grouped + Blind Audit Repair | 2.86% | 8.67% | **8.57%** | 75.24% |
| `Qwen3-32B (32B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 55.24% | 46.00% | **38.10%** | 10.48% |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 60.95% | 48.67% | **40.00%** | 10.48% |
| `Qwen3-32B (32B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 65.71% | 58.00% | **48.57%** | 7.62% |
| `GLM-4-9B-0414 (9B Open-Source)` | Zero-shot Prompting | 0.00% | 0.67% | **0.00%** | 96.19% |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped Prompting | 1.90% | 3.33% | **6.67%** | 87.62% |
| `GLM-4-9B-0414 (9B Open-Source)` | Step-wise Prompting | 11.43% | 12.00% | **12.38%** | 63.81% |
| `GLM-4-9B-0414 (9B Open-Source)` | Grouped + Blind Audit Repair | 5.71% | 10.00% | **8.57%** | 77.14% |
| `GLM-4-9B-0414 (9B Open-Source)` | Vanilla COPILOT (EMNLP'26) | 63.81% | 52.00% | **40.95%** | 1.90% |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Gen-Only, No Repair) | 46.67% | 33.33% | **18.10%** | 2.86% |
| `GLM-4-9B-0414 (9B Open-Source)` | SciCOPILOT (Full + Blind Audit Repair) | 63.81% | 49.33% | **39.05%** | 3.81% |
| `GPT-6-Luna (Proprietary API)` | Zero-shot Prompting | 0.00% | 0.00% | **0.00%** | 61.90% |
| `GPT-6-Luna (Proprietary API)` | Grouped Prompting | 4.76% | 0.00% | **0.00%** | 37.14% |
| `GPT-6-Luna (Proprietary API)` | Step-wise Prompting | 4.76% | 0.00% | **0.95%** | 34.29% |
| `GPT-6-Luna (Proprietary API)` | Grouped + Blind Audit Repair | 4.76% | 1.33% | **0.00%** | 68.57% |
| `GPT-6-Luna (Proprietary API)` | Vanilla COPILOT (EMNLP'26) | 1.90% | 1.33% | **0.00%** | 7.62% |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Gen-Only, No Repair) | 16.19% | 6.67% | **2.86%** | 7.62% |
| `GPT-6-Luna (Proprietary API)` | SciCOPILOT (Full + Blind Audit Repair) | 26.67% | 10.00% | **4.76%** | 5.71% |
