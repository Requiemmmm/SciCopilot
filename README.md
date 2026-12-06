# SciCOPILOT

**面向科学研究全流程的可控生成与可靠性增强框架**
*A training-free, plug-and-play framework for reliable scientific-workflow generation.*

[![Benchmark](https://img.shields.io/badge/SciWorkflow--Bench-400%20tasks%20%2F%201%2C200%20instances-2f6feb)](#数据集-sciworkflow-bench)
[![Sandbox](https://img.shields.io/badge/sandbox%20verifications-28%2C800-16a34a)](#实验结果速览)
[![Backbones](https://img.shields.io/badge/backbones-Qwen3--32B%20%7C%20GLM--4--9B%20%7C%20GPT--6--Luna-7c3aed)](#实验结果速览)

> Large language models write scientific code that *looks* right far more often than it *is* right.
> On 1,200 executable instances, conventional prompting reaches **92.17%–98.67%** lexical satisfaction
> but only **1.75%–26.92%** scientific validity. SciCOPILOT closes most of that gap **without training**:
> **74.08% / 57.00% / 61.17%** scientific validity on Qwen3-32B, GLM-4-9B-0414 and GPT-6-Luna.

---

## 目录

- [核心思想](#核心思想)
- [仓库结构](#仓库结构)
- [数据集 SciWorkflow-Bench](#数据集-sciworkflow-bench)
- [方法实现](#方法实现)
- [环境安装](#环境安装)
- [快速开始](#快速开始)
- [实验结果速览](#实验结果速览)
- [指标定义](#指标定义)
- [说明](#说明)

---

## 核心思想

现有可控生成与对齐研究大多停留在安全、文风等粗粒度维度，或者只用静态关键词匹配评估输出质量；
而计算科学研究真正需要的是**实验协议层面的严格遵循与执行级方法学可靠性**。
本仓库构建了可执行基准 **SciWorkflow-Bench**，并实证揭示了跨模型家族普遍存在的
**“词法合规与科学有效性鸿沟”（Lexical–Scientific Compliance Gap）**：
模型把配置字典里的算子名抄进了代码，但折外特征预处理泄漏、未请求的干扰配置被误激活、
多步工具调用契约漂移等问题让实验结论在沙箱中直接失效。

SciCOPILOT 用四个推理期阶段（免训练、即插即用）应对这一鸿沟：

| 阶段 | 模块 | 作用 |
|---|---|---|
| 1 | **证据感知的作用域门控规划器**<br/>Scope & Evidence Gated Planner | 把多阶段科研指令拆解为原子子任务，对齐原句触发证据，屏蔽实验室共享配置字典中的无关干扰算子（抑制 `DAR`） |
| 2 | **协议硬锚点扩散草稿**<br/>Protocol-Anchored Diffusion Draft | 用 8B 双向扩散模型 `LLaDA-1.5` 在初始掩码序列中锁定防泄漏流水线签名、假设检验校正与工具调用契约，双向去噪生长出受控代码骨架 |
| 3 | **异构目标基座受控补全**<br/>Target Backbone Completion | 任意黑盒 / 开源基座在不访问权重的前提下，按锚点骨架补全领域算法细节 |
| 4 | **零真值泄漏盲审 + 沙箱修复闭环**<br/>Blind Audit & Execution Repair | 不接触参考数值真值，静态拦截方法学反模式（如折外 `fit_transform`、离散 `predict` 误算 AUC、导入未调用）+ 隔离沙箱执行修复 |

跨三类异构基座的即插即用验证（`Qwen3-32B` / `GLM-4-9B-0414` / `GPT-6-Luna`）表明，
共享同一个 8B `LLaDA-1.5` 草稿底座即可显著提升任意基座的科学有效率，并大幅压降干扰误激活率。

---

## 仓库结构

```
.
├── README.md
├── requirements.txt
├── pipeline/                     # SciCOPILOT 运行时实现
│   ├── science_protocols.py      # 科研协议目录、防泄漏骨架锚点、AST/正则方法学反模式审计器
│   ├── scientific_verifier.py    # 隔离沙箱执行、科学 CSV 数值核验、Mock SDK 轨迹探针、盲审修复提示
│   ├── task_planning.py          # 作用域门控规划器（证据对齐 / 干扰算子屏蔽）
│   ├── dlm_draft.py              # LLaDA-1.5 双向扩散协议硬锚点草稿
│   ├── ar_draft.py               # 同锚点自回归草稿（公平对照基线）
│   ├── hybrid_anchor_draft.py    # 语义/API 混合锚点
│   ├── completion.py             # 目标基座受控补全与修复提示
│   ├── model_adapters.py         # 本地 HuggingFace / OpenAI 兼容 API 适配器
│   ├── runner.py                 # 端到端编排
│   ├── evaluation.py             # 记录读写与轨迹工具
│   ├── config.py                 # 配置与资源解析
│   ├── anchors.py                # 代码/文本锚点构造
│   ├── code_anchor_skeleton.py   # 代码骨架与锚点输入准备
│   ├── code_service_metadata.py  # 服务/工具元数据
│   ├── text_anchor_semantics.py  # 文本域语义锚点
│   └── demo_runner.py            # 无模型 mock 路径
├── configs/                      # 科研域场景关键词与算子映射（兼容 eval.yaml）
│   ├── service_keywords_sci_exp.json
│   ├── provider_to_service_sci_exp.json
│   ├── service_keywords_sci_agent.json
│   ├── provider_to_service_sci_agent.json
│   └── ...
├── dataset/
│   ├── manifest.json             # 数据清单
│   └── science/                  # SciWorkflow-Bench
│       ├── sci_exp.jsonl          # 280 题 × 3 配置 = 840 可执行科学实验实例
│       ├── sci_exp_stage_1..4.jsonl
│       ├── sci_agent.jsonl        # 120 题 × 3 配置 = 360 科研智能体工具链实例
│       ├── sci_rebuttal.jsonl     # 40 题文本附录集（不纳入主评测）
│       ├── data/*.csv             # 16 组确定性科学实验 CSV 数据集
│       └── reference/sci_exp_ground_truth.json  # 无泄漏参考真值
├── scripts/
│   ├── build_science_benchmark.py # 一键确定性重建数据集、CSV 与参考真值
│   ├── run_sci_benchmark.py       # 多基座 × 10 种方法端到端评测主入口
│   ├── baseline_utils.py          # Zero-shot / Grouped / Step-wise 提示构造
│   ├── check_ascii.py             # 纯 ASCII 检查
│   └── validate_jsonl.py          # JSONL 校验
├── tools/
│   ├── run_verifier_fault_injection.py  # 验证器 8 组正负样本错误注入元评测
│   ├── merge_multimodel_results.py      # 三基座全量分片归并 → MULTIMODEL_TABLES.md
│   └── merge_sci_results.py             # 单基座多方法归并
├── demo/
│   ├── sci_demo_server.py         # 零依赖交互式对比演示 Web 系统
│   └── data/                      # 演示用精选样例（完整产物请重新运行生成）
├── results/
│   ├── MULTIMODEL_TABLES.md       # 三基座跨家族全量主表
│   ├── multimodel_summary.json
│   ├── REPORT_TABLES.md           # Qwen3-32B 10 方法深度消融表
│   └── verifier_audit/            # 验证器元评测结果
└── docs/
    ├── TECHNICAL_REPORT.md        # 完整技术方案与实验报告
    ├── COMPETITION_PAPER.md       # 参赛论文
    ├── DEMO_VIDEO_SCRIPT.md       # 演示视频脚本
    └── figures/                   # 框架总览 / 动机 / 解码机制图
```

---

## 数据集 SciWorkflow-Bench

SciWorkflow-Bench 是一个**100% 聚焦可执行代码与工具编排**的科研工作流基准：
**400 道科研任务 × 3 组干扰配置 = 1,200 个可执行实例**。
每道题的 3 组配置中，只有 1 组是原句证据支持的“主配置”，另外 2 组会引入未请求的干扰算子
（如额外的特征缩放、交叉验证、多重检验校正），用于检测模型是否会在“抄配置”时把无关算子一并写进实验。

| 域 | 文件 | 主任务数 | 实例数 | 说明 |
|---|---|---:|---:|---|
| `SciExp-Code` | `dataset/science/sci_exp.jsonl` | 280 | 840 | 可复现科学计算 / ML 实验代码；按协议耦合阶段数拆分为 `sci_exp_stage_1..4.jsonl`（40 / 90 / 95 / 55 题） |
| `SciAgent-Tools` | `dataset/science/sci_agent.jsonl` | 120 | 360 | 多步 MLOps 与科研智能体工具编排（模拟运行时 SDK） |
| `SciRebuttal` | `dataset/science/sci_rebuttal.jsonl` | 40 | 120 | 文本兼容附录集，不纳入 V3 主评测 |

`SciExp-Code` 覆盖三类实验：`cv_pipeline`（181 题）、`hybrid_cv_stat`（51 题）、`stat_testing`（48 题），
场景包含验证集划分协议、缺失值插补、特征缩放、统计假设检验、指标与校准协议、多重检验校正等；
数值真值由**无泄漏参考实现**在 16 组确定性 CSV 上提前产出（`reference/sci_exp_ground_truth.json`，
键为 `<id>__cfg<k>`），评测时生成代码无法接触该文件。

### 记录字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 任务 ID，如 `sci_exp_001` / `sci_agent_063` |
| `task_number` | int | 任务序号 |
| `scenarios` | list[str] | 该任务激活的科研场景（协议阶段） |
| `csv_name` | str | `sci_exp` 专用：绑定的确定性 CSV 数据集 |
| `exp_kind` | str | `sci_exp` 专用：`cv_pipeline` / `hybrid_cv_stat` / `stat_testing` |
| `prompt` | str | 自然语言科研任务指令（含明确“不要做 X”的约束） |
| `preference_config` | list[dict] | 3 组配置：`{场景: 算子}`；仅一组与指令证据一致 |
| `ground_truth_by_config` | list[dict] | `sci_exp` 专用：每组配置对应的精确数值真值 |

数据完全确定性生成：`scripts/build_science_benchmark.py` 可一键重建 JSONL、CSV 与真值表（固定随机种子）。

---

## 方法实现

评测主入口 `scripts/run_sci_benchmark.py` 通过 `--methods` 支持 10 种方法：

| 方法键 | 说明 |
|---|---|
| `zero_shot` | 零样本直接生成 |
| `grouped` | 按场景分组注入配置 |
| `step_wise` | 逐步规划 + 逐步生成 |
| `grouped_repair` | Grouped + 盲审沙箱修复（同预算事后修复对照） |
| `vanilla_copilot` | 原版 COPILOT 三阶段（规划 + 扩散草稿 + 补全） |
| `scicopilot_no_gate` | 消融：去掉作用域门控 |
| `scicopilot_no_dlm` | 消融：去掉扩散草稿（Plan + 自回归） |
| `scicopilot_ar_draft` | 公平对照：同锚点下改用 32B 自回归草稿 |
| `scicopilot_gen_only` | SciCOPILOT 生成链路（不含修复闭环） |
| `scicopilot_full` | SciCOPILOT 完整四阶段 |

评测流程：生成 → 词法约束核验（LSR / 干扰误激活 DAR）→ 静态方法学反模式审计 →
隔离沙箱执行 → 与无泄漏真值比对数值 → 盲审修复（仅 `*_repair` / `scicopilot_full`）→ 复验。

---

## 环境安装

```bash
conda create -n scicopilot python=3.10 -y
conda activate scicopilot
pip install -r requirements.txt
```

> `LLaDA-1.5` 依赖较旧的 `transformers` 接口。若与高吞吐推理服务冲突，建议双环境解耦：
> 评测环境固定 `transformers==4.51.3` + `scipy` + `scikit-learn`，另用独立 `vllm` 环境托管开源基座模型。

模型权重不随仓库分发。需要自备：
- 扩散草稿模型：[`LLaDA-1.5`](https://huggingface.co/GSAI-ML/LLaDA-1.5)（8B）
- 目标基座：任意 OpenAI 兼容端点（本地 vLLM 托管 `Qwen3-32B` / `GLM-4-9B-0414`，或商业 API）
- API 密钥通过环境变量传入（默认读取 `PROVIDER_KEY`），仓库不含任何凭证。

---

## 快速开始

### 1. 重建数据集（可选，仓库已附带生成结果）

```bash
python scripts/build_science_benchmark.py
```

### 2. 启动 OpenAI 兼容端点（示例：本地 vLLM）

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/Qwen3-32B \
  --served-model-name qwen3-32b --port 8019 --enable-prefix-caching
```

### 3. 运行 SciWorkflow-Bench 全量评测

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/run_sci_benchmark.py \
  --api-base http://127.0.0.1:8019/v1 --api-model qwen3-32b \
  --dlm-model /path/to/LLaDA-1.5 \
  --domains sci_exp,sci_agent \
  --methods zero_shot,grouped,step_wise,grouped_repair,vanilla_copilot,scicopilot_gen_only,scicopilot_full \
  --start-line 1 --end-line 20 --concurrency 24 \
  --out-dir artifacts/quickstart
```

产物：`artifacts/quickstart/<domain>__<method>.jsonl` 与逐样本核验详情
`<domain>__<method>.verif.json`（`verif.json` 内含 `summary` 与 `records`）。

### 4. 验证器可靠性元评测（无需模型，8 组正负样本）

```bash
python tools/run_verifier_fault_injection.py
```

### 5. 启动交互式对比演示

```bash
python demo/sci_demo_server.py --port 7860
# 打开 http://127.0.0.1:7860
```

> 演示系统默认读取 `artifacts/` 下的完整运行产物；仓库内 `demo/data/` 只附带少量精选样例，
> 全量 1,200 实例 × 10 方法的产物体积较大，请用步骤 3 重新生成。

---

## 实验结果速览

`SciWorkflow-Bench` 全量 1,200 可执行实例 / 基座；`SVR` 为科学有效率（越高越好），
`DAR` 为无关配置误激活率（越低越好）。完整分域表与 Stage 1–4 复杂度分层见
[`results/MULTIMODEL_TABLES.md`](results/MULTIMODEL_TABLES.md)。

| 基座模型 | 最强常规基线 SVR | Vanilla COPILOT SVR | **SciCOPILOT (Full) SVR** | SciCOPILOT DAR ↓ |
|---|---:|---:|---:|---:|
| `Qwen3-32B`（32B 开源） | 11.75% | 48.92% | **74.08%** | 13.92% |
| `GLM-4-9B-0414`（9B 开源） | 10.50% | 32.58% | **57.00%** | 22.50% |
| `GPT-6-Luna`（商业 API） | 26.92% | 50.00% | **61.17%** | 13.58% |

主力域 `SciExp-Code`（N=840）：`Qwen3-32B` **81.19%**（4-Stage **90.30%**）、
`GLM-4-9B-0414` **59.76%**（4-Stage **75.76%**）、`GPT-6-Luna` **81.67%**（4-Stage **92.73%**）。

Qwen3-32B 上的深度消融（10 方法 × 1,200 = 12,000 次沙箱核验，
见 [`results/REPORT_TABLES.md`](results/REPORT_TABLES.md)）显示：
去门控 `61.17%`、去扩散草稿 `51.83%`，而同锚点 32B 自回归草稿仅 `62.33%`，
低于 8B `LLaDA-1.5` 草稿的 `66.08%`（Gen-Only），验证双向去噪对长链条科研协议锚定的优势。

---

## 指标定义

| 指标 | 含义 |
|---|---|
| `LSR` / `ACSR_PA` | 词法满足率：生成的代码是否包含配置要求的算子/服务 |
| `I-LSR` / `ICSR_IA` | 单项词法率：逐项场景约束的平均满足率 |
| `DAR` / `DAR_DR` | 无关配置误激活率：未请求的干扰算子被写进代码的比例 |
| `VER` | 隔离沙箱可执行率 |
| `SVR` | 科学有效率：词法合规 ∧ 无干扰误激活 ∧ 静态审计无违规 ∧ 沙箱跑通 ∧ 数值与真值吻合 |
| `Δ(LSR-SVR)` | 词法—科学鸿沟 |

---

## 说明

- 本仓库聚焦 **SciCOPILOT 实现与 SciWorkflow-Bench 数据集**；原 COPILOT 论文（EMNLP 2026）
  的文本/代码推荐基准数据、复现报告与论文 PDF 不在此仓库中。
- 本工作建立在团队原论文 **COPILOT**（*Controlling Fine-grained Provider Preference in LLM Recommendations*）
  的 Plan–Draft–Complete 底座之上；`pipeline/` 保留了该通用运行时，并扩展了科研域的门控规划、
  协议锚点与盲审验证模块。
- 不包含模型权重、API 密钥、私有日志与超大数据产物；`artifacts/`、`outputs/` 已被 `.gitignore` 忽略。
- 引用本文档所述方法时请注明 SciCOPILOT 与 SciWorkflow-Bench。
