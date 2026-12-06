# SciCOPILOT：面向科学研究全流程的可控生成与可靠性增强框架

> **西安交通大学首届大学生 AI4Science 创新应用大赛（2026）参赛项目实施方案 V3.0（全量 1,200 实例 / 12,000 次沙箱实测版）**  
> **正式报名题目：** SciCOPILOT：面向科学研究全流程的可控生成与可靠性增强框架  
> **核心理论底座：** COPILOT — *Controlling Fine-grained Provider Preference in LLM Recommendations*（EMNLP 2026）  
> **原有开源仓库：** https://github.com/shiningrain/ProviderPreferenceControl  
> **更新日期：** 2026 年 11 月 28 日  

---

## 一、总体定位与核心科学问题（`Lexical–Scientific Compliance Gap`）

> **核心理念：** *“科研探索可以是开放的，但科研执行必须是严谨的。”*

本项目面向**计算机科学与人工智能（CS/AI）科研智能体与自动化实验工作流**方向，在团队发表于 EMNLP 2026 的 **COPILOT（Plan–Draft–Complete）** 框架基础上，针对**单次计算科研实验执行全生命周期**（实验需求/审稿质疑触发 → 防泄漏数据切分与预处理 → 模型训练与统计假设检验 → 智能体工具链调度 → 独立沙箱核验归档），提出细粒度协议可控生成与执行级可靠性增强框架 **SciCOPILOT**。

### 1.1 核心研究发现：词法合规与科学有效性鸿沟（Lexical–Scientific Compliance Gap）

现有大模型代码与工作流评测往往依赖静态文本或 API 关键词匹配。然而我们在 **400 道真实 CS/AI 科研任务（1,200 个可执行实例）** 上的大规模实测揭示了一个触目惊心的现象：
- 常规自回归生成基线（`Zero-shot` / `Grouped` / `Step-wise`）的**表面词法满足率（Lexical Satisfaction Rate, LSR）高达 92.17%–97.67%**，但经过隔离沙箱运行、方法学静态规范审计与参考数值校验后，其**真实科学有效率（Scientific Validity Rate, SVR）仅有 1.83%–11.75%**，二者之间存在高达 **85.92–90.34 个百分点**的巨大鸿沟！
- 造成这一鸿沟的三大科研可靠性挑战在于：
  1. **长链条协议漂移与隐性数据泄漏（Protocol Drift & Data Leakage）：** 在交叉验证外部调用 `fit_transform(X)` 造成验证集信息泄漏，或将离散类别标签 `predict(X)` 误传给连续概率指标 `roc_auc_score`，程序虽能零报错跑通却得出失真的科研结论。
  2. **无关实验配置误激活（Distractor Contamination）：** 实验室共享配置字典包含多个项目的算子、统计检验与 MLOps 工具；常规提示基线在 **80.17%–90.42%** 的实例中误激活未请求的干扰配置，严重破坏“控制变量”原则。
  3. **智能体工具链签名与依赖失配（Workflow Schema Drift）：** 多步 MLOps 工具编排（数据版本锁定 → 分布式微调 → 量化导出 → 高吞吐评测 → 实验追踪）对跨阶段接口一致性极为敏感，左到右自回归生成极易在中后段发生调用漏项或越权调用。

### 1.2 三个核心研究问题（Research Questions）与对应技术创新

| 研究问题 | 对应核心模块（较 EMNLP'26 原论文新增贡献） | 核心验证指标 |
|---|---|---|
| **RQ1：** 如何在含干扰项的实验室配置库中精准识别当前实验真正适用的协议约束？ | **创新 1：证据感知的作用域门控规划器（Scope & Evidence Gated Planner）** | 无关配置误激活率 `DAR` ↓、门控消融增益 |
| **RQ2：** 如何使多阶段防泄漏协议与工具签名在长链条生成中得到全局一致落实（为什么需要扩散模型草稿而非自回归草稿）？ | **创新 2：基于 `LLaDA-1.5` 双向扩散去噪的科研协议硬锚点骨架（Protocol-Anchored dLLM Draft）** | 纯生成科学有效率 `SVR` ↑、`LLaDA` vs. `Qwen3 AR Draft` 同锚点对比 |
| **RQ3：** 如何在不接触任何隐藏真值答案的前提下拦截并修复“表面跑通但方法学违规”的实验脚本？ | **创新 3：盲审静态方法学审计 + 隔离沙箱执行单轮修复闭环（Blind Audit & Execution Repair）** | 可执行率 `VER` ↑、`SVR` ↑、验证器错误注入拦截率（100%） |

---

## 二、聚焦高价值可执行科研场景的双域基准（`SciWorkflow-Bench`）

摒弃缺乏硬约束必要性的纯自然语言生成评测，100% 聚焦必须严格落实协议约束的两大**可执行代码域**（按 **70% : 30%** 黄金比例构建 **400 道独立科研任务 × 3 组干扰配置 = 1,200 个可执行实例**，规模为原 EMNLP 论文 RQ2 代码消融子集的 **4 倍**）：

| 子基准 | 定位与占比 | 复杂度分层（Stage 1→4） | 任务数 | 可执行实例数 | 核验机制 |
|---|---|---|---:|---:|---|
| **`SciExp-Code`** | **核心学术主力域（70%）**：可复现科学计算、防泄漏机器学习流水线、多重假设检验与审稿补充实验脚本 | 1-Stage (40题/120例)<br>2-Stage (90题/270例)<br>3-Stage (95题/285例)<br>4-Stage (55题/165例) | **280 题** | **840 实例** | 词法合规 + **方法学反模式静态审计** + **16 组确定性科学 CSV 隔离沙箱真跑** + **无泄漏参考数值比对** |
| **`SciAgent-Tools`** | **工程编排高光域（30%）**：基于可执行模拟运行时（Mock SDK Runtime）的科研智能体多步 MLOps 工具编排 | 2-Stage (35题/105例)<br>3-Stage (50题/150例)<br>4-Stage (35题/105例) | **120 题** | **360 实例** | 词法合规 + **模拟运行时动态探针（`SCI_AGENT_TRACE`）调用轨迹审计** + **零越权工具触发验证** |
| **合计** | **纯可执行科研代码与智能体工作流** | **1–4 阶段多协议强耦合** | **400 题** | **1,200 实例** | **10 种方法 × 1,200 实例 = 12,000 次沙箱执行与核验** |

> *注：顶会审稿意见（Reviewer-to-Experiment）已自然融入 `SciExp-Code` 的任务输入触发源，用于驱动可执行补充实验代码生成与数值验证；独立文本契约小规模验证集（`sci_rebuttal.jsonl`）仅保留作原仓库双管线兼容性附录，不计入主表。*

---

## 三、系统架构与原论文继承边界披露

```text
科研实验需求 / 审稿人补充实验质疑 / 智能体指令  +  实验室多阶段协议配置字典 (含未请求干扰项)
      │
      ▼
[Stage 1] 证据感知的科研作用域门控规划器 (Scope & Evidence Gated Planner)    <-- 【创新 1：抑制干扰污染 DAR】
      │   ├─ 拆解多阶段科研子任务，对齐任务原句语义触发证据
      │   └─ 门控屏蔽未触发的冗余实验算子与工具，严守控制变量原则
      ▼
[Stage 2] 双向扩散模型科研协议硬锚点草稿 (LLaDA-1.5 Protocol-Anchored Draft) <-- 【创新 2：优于自回归草稿的全局骨架】
      │   ├─ 将防泄漏 Pipeline 槽位、统计检验签名、MLOps SDK 契约编码为固定 Token 锚点
      │   └─ 利用 LLaDA-1.5 双向全局注意力去噪生成跨阶段协调的 <blank> 代码骨架
      ▼
[Stage 3] 目标大模型上下文感知补全 (Qwen3-32B Context-Aware Completion)
      │   └─ 基于受控草稿补全完整数据处理、交叉验证循环与 metrics.json 导出代码
      ▼
[Stage 4] 盲审方法学审计与隔离沙箱受控修复 (Blind Audit & Sandbox Verifier) <-- 【创新 3：零真值泄漏可靠性闭环】
      │   ├─ 静态方法学审计（拦截折外 fit_transform 泄漏、离散 AUC 误用、KFold 偷换等）
      │   ├─ 隔离沙箱真实运行 Python 脚本 / 模拟运行时记录 SDK 动态调用轨迹
      │   └─ 若盲审未通过（不接触任何参考真值），注入异常诊断执行最多 1 轮受控修复
      ▼
可复现科研脚本 + 实测 metrics.json + 工具调用审计轨迹 + 科学有效性核验报告
```

- **开源与自主贡献清晰披露：**
  - **基座模型：** 采用国产开源扩散语言模型 `GSAI-ML/LLaDA-1.5`（Apache-2.0）与国产开源大语言模型 `Qwen/Qwen3-32B`（Apache-2.0）进行纯推理期插件式协同（Training-free），在本地 A100 GPU 环境离线部署评测。
  - **原 EMNLP 2026 论文基础：** 通用服务商偏好控制框架与基础 `Plan–Draft–Complete` 三阶段流程。
  - **本次大赛自主新增工作：** ① 证据感知的科研作用域门控规划器（`science_protocols.py`）；② 科研防泄漏协议锚点体系与同锚点自回归草稿公平对照管线；③ 结合静态反模式审计、动态沙箱运行与参考真值比对的三重验证与盲审修复器（`scientific_verifier.py`）；④ 全新构建 400 题 / 1,200 实例可执行基准 `SciWorkflow-Bench` 及验证器错误注入元评测套件。

---

## 四、全量对比与消融实验结果（10 方法 × 1,200 实例 = 12,000 次沙箱实测）

### 4.1 十种对比基线与严格公平消融设置

为彻底排除“多一轮草稿计算”或“多一轮执行修复”带来的混淆因素，我们设计了包含 **2 个决定性公平对照基线** 在内的 10 方法评测矩阵：
1. **常规自回归提示基线（3 种）：** `Zero-shot Prompting`、`Grouped Prompting`、`Step-wise Prompting`（两阶段自回归先规划再生成）。
2. **同预算执行修复强基线（决定性对照 B）：** **`Grouped + Blind Audit Repair`** —— 赋予传统 `Grouped Prompting` 完全相同的隔离沙箱盲审与 1 轮反馈修复机会，检验“仅靠事后报错重试能否替代前端受控生成”。
3. **原论文直接迁移基线：** `Vanilla COPILOT (EMNLP'26)`（无作用域证据门控、采用原版通用注释草稿、无沙箱修复）。
4. **核心模块消融与同锚点自回归草稿对照（决定性对照 A）：**
   - `SciCOPILOT w/o Scope Gating`：移除规划层证据门控；
   - `SciCOPILOT w/o Draft (Plan+AR)`：保留门控规划，跳过草稿阶段直接由 `Qwen3-32B` 生成；
   - **`SciCOPILOT w/ AR Anchored Draft`**：保留完全相同的门控规划、完全相同的科研协议代码锚点（`SCI_CODE_ANCHORS`）与相同的补全模型，但**用自回归 `Qwen3-32B`（32B 参数）替代扩散模型 `LLaDA-1.5`（8B 参数）生成中间草稿**，严格检验双向扩散去噪骨架的独立算法价值！
5. **本方法双版本：**
   - **`SciCOPILOT (Gen-Only, No Repair)`**：纯前端可控生成，零后处理修复；
   - **`SciCOPILOT (Full + Blind Audit Repair)`**：完整前端可控生成 + 零真值泄漏盲审 1 轮受控修复。

---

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

---

## 五、验证器健壮性元评测：6 类典型科研错误注入测试（Fault Injection Audit）

为证明验证器并非“仅看 `metrics.json` 数值碰巧接近”，我们在标准无泄漏控制样本上人为注入 **6 类隐蔽的科研方法学错误**（全部保持 `metrics.json` 正常写出、表面代码跑通，甚至在部分数据集上使折外泄漏数值与真实值极为接近），检验三重验证器的拦截准确率：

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

> **元评测结论：** 即使在 Fault 1（折外全局归一化泄漏）与 Fault 6（表面导入 `TimeSeriesSplit` 实则调用随机 `KFold`）出现数值巧合匹配（`Numeric Match`）的极端情况下，验证器依然凭借静态方法学反模式审计实现 **8/8（100%）精准识别与拦截**，确保汇报的每一分 `SVR` 都代表严格的方法学合规。

---

## 六、四大核心实验结论（答辩核心论据链）

1. **实证揭示“词法合规与科学有效性鸿沟”（Lexical–Scientific Compliance Gap）：**
   - 在 1,200 个可执行实例上，`Zero-shot`、`Grouped` 与 `Step-wise` 的表面词法满足率（`LSR`）高达 **92.17%–97.67%**，但真实科学有效率（`SVR`）仅为 **1.83%–11.75%**（鸿沟高达 **85.92–90.34 pp**）。尤其在 4-Stage 复杂实验（N=165）中，`Zero-shot` 与 `Step-wise` 的科学有效率几乎归零（**1.21% / 1.82%**）。

2. **正面回答质疑一：“普通 Prompt 加一轮执行修复能不能追上 SciCOPILOT？”（`Grouped + Repair` 对照）：**
   - 给 `Grouped Prompting` 增加完全相同的沙箱盲审与 1 轮修复后（`Grouped + Blind Audit Repair`），其全局可执行率虽提升至 `73.83%`，但**全局 `SVR` 仅停留在 `30.00%`**（其中 `SciAgent-Tools` 仅 **6.94%**），甚至远低于**不做任何修复**的 `SciCOPILOT (Gen-Only)`（**66.08% SVR，领先 +36.08 pp**），更比同预算修复的 `SciCOPILOT (Full)`（**74.08% SVR**）低 **44.08 个百分点**！
   - 根本原因在于：前端无门控生成将大量无关干扰算子混入代码（修复后 `DAR` 仍高达 **65.17%**），事后单轮调试无法重构已被污染的实验控制逻辑。

3. **正面回答质疑二：“为什么中间草稿要用扩散模型 `LLaDA-1.5`，换成更大的自回归 `Qwen3-32B` 写草稿行不行？”（`AR Anchored Draft` 对照）：**
   - 在固定相同门控规划与相同科研协议锚点的严格同构条件下：
     - 相比无草稿 `Plan+AR`（全局 `SVR` **51.83%**），引入科研协议锚点草稿均显著提升了长链条协议落实率；
     - 更关键的是，**仅 8B 参数的扩散语言模型 `LLaDA-1.5`（`SciCOPILOT Gen-Only`，全局 `SVR` 66.08%）全面超越了 32B 参数的自回归草稿模型 `Qwen3-32B`（`AR Anchored Draft`，全局 `SVR` 62.33%，领先 +3.75 pp）**！在主力域 `SciExp-Code`（N=840）上领先 **+3.70 pp（73.10% vs. 69.40%）**，在 2-Stage 精细控制任务上领先达 **+10.00 pp（59.63% vs. 49.63%）**，在 `SciAgent-Tools`（N=360）上领先 **+3.89 pp（49.72% vs. 45.83%）** 且干扰越权率更低（**5.56% vs. 8.06%**）。
     - 原因在于：自回归草稿模型在补全骨架时倾向于贪婪续写冗余代码（导致 `DAR` 从 14.17% 反弹至 15.58%），而 `LLaDA-1.5` 将协议签名锁定在精确 Token 槽位后通过双向去噪填充 `<blank>`，既保留了结构刚性又避免了自回归续写发散。

4. **全链路协同实现跨复杂度稳健跃升：**
   - 综合三大创新，`SciCOPILOT (Full)` 在 1,200 个可执行实例上取得 **89.58% 可执行率（VER）与 74.08% 科学有效率（SVR）**，将词法-科学鸿沟从基线的 **86+ pp** 压缩至 **25.75 pp**（主力域 `SciExp-Code` 进一步压缩至 **18.69 pp**，4-Stage 复杂实验 `SVR` 高达 **90.30%**）。

---

## 七、工程交付物与冲刺提交清单（11 月 29 日 — 12 月 6 日）

- **全量评测结果表：** `results/REPORT_TABLES.md`（Qwen3-32B 10 方法深度消融）与 `results/MULTIMODEL_TABLES.md`（三基座主表）；逐样本 `.jsonl` / `.verif.json` 原始产物体积较大，可用 `scripts/run_sci_benchmark.py` 重新生成。
- **验证器元评测产物：** `results/verifier_audit/FAULT_INJECTION_TABLE.md`（运行 `tools/run_verifier_fault_injection.py` 可复现）。
- **零依赖双栏交互演示系统：** `demo/sci_demo_server.py`（附带精选样例数据，支持一键录屏展示“折外归一化泄漏拦截”与“多步 MLOps 工具编排轨迹审计”）。
- **剩余材料收尾：** 基于本 V3.0 实测数据套用大赛附件模板导出技术文档、汇报 PPT、宣传海报及 5 分钟演示视频。
