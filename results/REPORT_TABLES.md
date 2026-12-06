# SciWorkflow-Bench 全量可执行科研基准实测总表（N=1200 实例 | 10 方法 × 1200 = 12,000 次沙箱核验）

## 0. 双代码域全局综合表现（400 科研任务 × 3 干扰配置 = 1200 可执行实例）

| 方法 | 实例数 N | 词法满足率 LSR ↑ | 单项词法率 I-LSR ↑ | 无关配置误激活率 DAR ↓ | 沙箱可执行率 VER ↑ | **科学有效率 SVR ↑** | 词法-科学鸿沟 Δ(LSR-SVR) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot Prompting | 1200 | 92.17% | 94.22% | 90.42% | 40.50% | **1.83%** | 90.34 pp |
| Grouped Prompting | 1200 | 97.67% | 98.74% | 80.17% | 53.92% | **11.75%** | 85.92 pp |
| Step-wise Prompting | 1200 | 97.58% | 99.05% | 81.83% | 51.08% | **11.25%** | 86.33 pp |
| Grouped + Blind Audit Repair | 1200 | 98.50% | 99.45% | 65.17% | 73.83% | **30.00%** | 68.50 pp |
| Vanilla COPILOT (EMNLP'26) | 1200 | 98.92% | 99.60% | 17.00% | 70.75% | **48.92%** | 50.00 pp |
| SciCOPILOT w/o Scope Gating | 1200 | 99.83% | 99.91% | 16.50% | 81.67% | **61.17%** | 38.66 pp |
| SciCOPILOT w/o Draft (Plan+AR) | 1200 | 97.83% | 99.20% | 14.67% | 71.17% | **51.83%** | 46.00 pp |
| SciCOPILOT w/ AR Anchored Draft | 1200 | 99.92% | 99.97% | 15.58% | 80.83% | **62.33%** | 37.59 pp |
| SciCOPILOT (Gen-Only, No Repair) | 1200 | 99.83% | 99.91% | 14.17% | 83.92% | **66.08%** | 33.75 pp |
| SciCOPILOT (Full + Blind Audit Repair) | 1200 | 99.83% | 99.91% | 13.92% | 89.58% | **74.08%** | 25.75 pp |

## 1. 核心主力域：`SciExp-Code`（可复现科学计算与 ML 实验代码，280 题 / N=840 实例，占比 70%）

| 方法 | 词法满足率 LSR ↑ | 单项词法率 I-LSR ↑ | 无关配置误激活率 DAR ↓ | 沙箱可执行率 VER ↑ | **科学有效率 SVR ↑** | 词法-科学鸿沟 Δ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot Prompting | 95.24% | 95.54% | 89.29% | 41.90% | **2.50%** | 92.74 pp |
| Grouped Prompting | 99.29% | 99.31% | 75.71% | 59.64% | **15.71%** | 83.58 pp |
| Step-wise Prompting | 99.76% | 99.82% | 78.81% | 54.64% | **14.40%** | 85.36 pp |
| Grouped + Blind Audit Repair | 100.00% | 100.00% | 57.26% | 85.95% | **39.88%** | 60.12 pp |
| Vanilla COPILOT (EMNLP'26) | 99.88% | 99.95% | 21.07% | 74.76% | **50.00%** | 49.88 pp |
| SciCOPILOT w/o Scope Gating | 99.88% | 99.95% | 21.19% | 90.12% | **67.26%** | 32.62 pp |
| SciCOPILOT w/o Draft (Plan+AR) | 99.88% | 99.95% | 17.50% | 78.93% | **58.69%** | 41.19 pp |
| SciCOPILOT w/ AR Anchored Draft | 99.88% | 99.95% | 18.81% | 90.24% | **69.40%** | 30.48 pp |
| SciCOPILOT (Gen-Only, No Repair) | 99.88% | 99.95% | 17.86% | 92.26% | **73.10%** | 26.78 pp |
| SciCOPILOT (Full + Blind Audit Repair) | 99.88% | 99.95% | 18.10% | 97.26% | **81.19%** | 18.69 pp |

## 2. 科研智能体工作流域：`SciAgent-Tools`（模拟运行时多步 MLOps 与工具调用协议编排，120 题 / N=360 实例，占比 30%）

| 方法 | 词法满足率 LSR ↑ | 单项词法率 I-LSR ↑ | 无关工具越权率 DAR ↓ | 沙箱可执行率 VER ↑ | **调用协议有效率 SVR ↑** | 词法-科学鸿沟 Δ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot Prompting | 85.00% | 91.57% | 93.06% | 37.22% | **0.28%** | 84.72 pp |
| Grouped Prompting | 93.89% | 97.59% | 90.56% | 40.56% | **2.50%** | 91.39 pp |
| Step-wise Prompting | 92.50% | 97.50% | 88.89% | 42.78% | **3.89%** | 88.61 pp |
| Grouped + Blind Audit Repair | 95.00% | 98.33% | 83.61% | 45.56% | **6.94%** | 88.06 pp |
| Vanilla COPILOT (EMNLP'26) | 96.67% | 98.89% | 7.50% | 61.39% | **46.39%** | 50.28 pp |
| SciCOPILOT w/o Scope Gating | 99.72% | 99.81% | 5.56% | 61.94% | **46.94%** | 52.78 pp |
| SciCOPILOT w/o Draft (Plan+AR) | 93.06% | 97.69% | 8.06% | 53.06% | **35.83%** | 57.23 pp |
| SciCOPILOT w/ AR Anchored Draft | 100.00% | 100.00% | 8.06% | 58.89% | **45.83%** | 54.17 pp |
| SciCOPILOT (Gen-Only, No Repair) | 99.72% | 99.81% | 5.56% | 64.44% | **49.72%** | 50.00 pp |
| SciCOPILOT (Full + Blind Audit Repair) | 99.72% | 99.81% | 4.17% | 71.67% | **57.50%** | 42.22 pp |

## 3. 科研实验复杂度分层剖析：`SciExp-Code` 跨阶段科学有效率 SVR (%) 随协议耦合阶段数（Stage 1→4）变化

| 方法 | 1-Stage (N=120) SVR ↑ | 2-Stage (N=270) SVR ↑ | 3-Stage (N=285) SVR ↑ | **4-Stage (N=165) SVR ↑** | 4-Stage DAR ↓ |
|---|---:|---:|---:|---:|---:|
| Zero-shot Prompting | 4.17% | 2.96% | 2.11% | **1.21%** | 98.79% |
| Grouped Prompting | 25.00% | 13.70% | 16.49% | **10.91%** | 73.94% |
| Step-wise Prompting | 11.67% | 13.70% | 23.51% | **1.82%** | 94.55% |
| Grouped + Blind Audit Repair | 29.17% | 32.59% | 48.77% | **44.24%** | 47.27% |
| Vanilla COPILOT (EMNLP'26) | 79.17% | 42.96% | 49.47% | **41.21%** | 7.88% |
| SciCOPILOT w/o Scope Gating | 80.83% | 50.37% | 75.44% | **70.91%** | 7.88% |
| SciCOPILOT w/o Draft (Plan+AR) | 81.67% | 58.52% | 54.74% | **49.09%** | 7.27% |
| SciCOPILOT w/ AR Anchored Draft | 80.83% | 49.63% | 77.19% | **80.00%** | 9.09% |
| SciCOPILOT (Gen-Only, No Repair) | 81.67% | 59.63% | 80.35% | **76.36%** | 7.27% |
| SciCOPILOT (Full + Blind Audit Repair) | 81.67% | 72.22% | 84.21% | **90.30%** | 8.48% |

## 4. 智能体工具链深度分层剖析：`SciAgent-Tools` 跨阶段编排有效率 SVR (%) 随工具链深度（Stage 2→4）变化

| 方法 | 2-Stage (N=105) SVR ↑ | 3-Stage (N=150) SVR ↑ | **4-Stage (N=105) SVR ↑** | 4-Stage DAR ↓ |
|---|---:|---:|---:|---:|
| Zero-shot Prompting | 0.95% | 0.00% | **0.00%** | 96.19% |
| Grouped Prompting | 2.86% | 3.33% | **0.95%** | 89.52% |
| Step-wise Prompting | 1.90% | 6.00% | **2.86%** | 81.90% |
| Grouped + Blind Audit Repair | 2.86% | 8.67% | **8.57%** | 75.24% |
| Vanilla COPILOT (EMNLP'26) | 55.24% | 46.00% | **38.10%** | 10.48% |
| SciCOPILOT w/o Scope Gating | 53.33% | 50.00% | **36.19%** | 11.43% |
| SciCOPILOT w/o Draft (Plan+AR) | 44.76% | 36.00% | **26.67%** | 12.38% |
| SciCOPILOT w/ AR Anchored Draft | 60.00% | 42.00% | **37.14%** | 11.43% |
| SciCOPILOT (Gen-Only, No Repair) | 60.95% | 48.67% | **40.00%** | 10.48% |
| SciCOPILOT (Full + Blind Audit Repair) | 65.71% | 58.00% | **48.57%** | 7.62% |
