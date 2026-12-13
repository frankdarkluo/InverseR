# InverseR: Diagnosing and Improving Physical Reasoning in Vision-Language Models

**InverseR** 研究视觉语言模型（VLM）在连续三维物理交互中的一个核心瓶颈：**物理后果预测（Physical Prediction）与连续动作控制（Continuous Control）之间的显著差距（The Prediction–Control Gap），以及为何常规基于结果的强化学习（Outcome RL）难以弥合这一差距。**

在没有测试期真实三维坐标输入的条件下，InverseR 跨**四维连续加塞台球（Billiards，`Pooltool`）**与**锦标赛混双冰壶（Championship Curling，`DigitalCurling FCV1`）**两个互补的物理环境，构建了统一的正向预测（`T1–T3`）、单杆逆向连续控制（`T4`，`No-Tool` 与 `With-Tool`）及未知表面参数闭环交互适应（`T5 / T5H`）评测与后训练体系。

> 最新完整评测结果（`120–900` 步全轨迹、四象限归因统计与 `FFPO` 对照进展）见 **[`docs/PROGRESS.md`](docs/PROGRESS.md)**；冰壶域编译与训练评测流水线见 **[`curling/README.md`](curling/README.md)**。

---

## 1. 核心架构与三项工作

1. **双域连续物理基准（`InverseR`）**：
   - **台球（Billiards）**：基于三维旋转、刚体碰撞与库仑摩擦仿真，构建严格无布局泄漏的 `SFT (122,956)` / `RL (30,652)` / `valid (19,132)` / `test (20,366)` 分区（含反事实加塞/力度双胞胎对 Anchor–Twin，以及 `308` 题 OOD 开发集与 `1,234` 题 OOD 盲测集）。
   - **冰壶（Championship Curling）**：基于 CSAS 2026 真实锦标赛记录与参数化 `FCV1` 引擎，构建比赛级隔离并含左右镜像增广的 `train (34,000)` / `valid (2,191)` / `test (2,253)` 分区（涵盖标准冰面与隐藏摩擦/弧线 `T5H`）。
2. **三层系统性失败归因（Failure Attribution）与四象限诊断**：
   - 将逆向控制误差逐层拆解为**场景感知（Perception）**、**前向物理预测（Physical Prediction）**与**连续动作执行（Action Execution）**；
   - 在 `valid-1000` 的 `684` 道碰撞题上进行 $(S \times E)$ 四象限归因发现：**`41%–54%`（`With-Tool`）与 `57%–62%`（`No-Tool`）的样本能够精确预测自身动作的碰撞序列（$E=1$），却仍因连续动作参数偏差而偏离 $1r$ 目标（$S=0$）**；同时纯结果 `Outcome GRPO` 在训练后期出现接触预测退化（`@720` 时 $\Pr(E=1)$ 降至 `69.6%`，成功样本中的蒙对率暴涨至 **`15.0%`**）。
3. **面向预测-控制协同的后训练方法（`Scalar FAPO` & `FFPO`）**：
   - **同构单阶段 SFT + `15%` 错误恢复**：统一训练 `With-Tool`（`locate`、`calc`、`rollout`、`replay`）与 `No-Tool` 白盒物理推导轨迹，并对工具返回与失败调用施加精确损失掩码（`--mask-tool-results --mask-failed-calls`）。
   - **Scalar FAPO（序列级预测门控）**：通过 $R_{\mathrm{FAPO}} = R_{\mathrm{goal}} \cdot G_{\mathrm{forecast}}$ 将控制蒙对率压低至 **`3.0%`**、接触预测准确率提升至 **`87.4%`**，同时消除无门控训练在 `T5` 上的后期坍缩。
   - **FFPO（Forecast-Factorized Policy Optimization，分块信用分配）**：对 `<events>` 预测段与 `<cue>` 动作段分配差异化优势信号：
     $$A_i^{\mathrm{act}} = \operatorname{GN}\!\left(R_{\mathrm{FAPO}, i}\right), \qquad A_i^{\mathrm{pred}} = A_i^{\mathrm{act}} + \lambda \operatorname{GN}\!\left(E_i\right)$$
     在保持动作段面向闭环控制目标优化的同时，避免执行微差反向惩罚正确的物理预测。

---

## 2. 最新核心结果速览（Billiards `valid-1000` + `OOD-308`）

| 方法 | 步数 | `T1` | `T2_set` | `T3@1r` | `S_total` | `T4` (`No-Tool`) | `T4` (`With-Tool`) | `T5` (`OOD-308`) | **四项均分** | 碰撞题蒙对率 $\downarrow$ | 碰撞预测率 $\Pr(E=1)\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` (Zero-shot) | — | `46.5` | `15.7` | `0.6` | `18.9` | `1.1` | `4.1` | `0.0` | `6.03` | — | — |
| **Unified SFT** (`ckpt-850`) | `0` | `81.9` | `74.4` | **`41.5`** | **`60.0`** | `23.3` | `54.1` | `21.8` | `39.80` | `3.8%` | `78.1%` |
| **Outcome GRPO** (Matched) | `480` | `81.7` | `76.5` | `38.4` | `59.0` | `33.3` | `55.6` | `33.4` | `45.33` | `6.5%` | `78.9%` |
| **Outcome GRPO** (Matched) | `720` | `81.5` | `76.8` | `37.9` | `58.8` | **`35.8`** | `54.9` | `36.0` | `46.38` | `15.0%` | `69.6%` |
| **Partial-Gate RL** (`T5` ungated) | `900` | `80.7` | `76.6` | `36.2` | `57.7` | `34.0` | `49.7` | `28.9` | `42.58` | `5.8%` | `83.2%` |
| **Scalar FAPO** (Full Gate) | `480` | `82.1` | `76.9` | `38.6` | `59.3` | `34.5` | **`57.4`** | `32.8` | `46.00` | `4.5%` | `82.3%` |
| **Scalar FAPO** (Full Gate) | `600` | `82.3` | `76.9` | `38.6` | **`59.4`** | `33.7` | `55.8` | **`38.0`** | **`46.73`** | `4.0%` | `83.8%` |
| **Scalar FAPO** (Full Gate) | `720` | **`82.8`** | `76.9` | `36.9` | `58.8` | `33.1` | `54.2` | `32.8` | `44.73` | `3.4%` | **`87.4%`** |
| **Scalar FAPO** (Full Gate) | `900` | `81.9` | `77.6` | `37.3` | `58.9` | `35.6` | `54.5` | `37.0` | `46.50` | **`3.0%`** | `84.5%` |

*(完整 `120–900` 步逐点曲线、四象限拆解、冰壶基线以及正在运行的 `FFPO (λ=0.5)` vs. `Shared-Advantage (λ=0.5)` 单变量消融实验见 [`docs/PROGRESS.md`](docs/PROGRESS.md)。)*

---

## 3. 快速运行指南

### 3.1 代码检查与单元测试

```bash
envs/main/bin/ruff check src tests && envs/main/bin/python -m pytest -q
```

### 3.2 台球域数据构建与单阶段统一 SFT（含 `15%` 错误恢复）

```bash
# 1) 生成正向工具轨迹、T4/T5 轨迹并注入 15% 工具错误自恢复片段
PYTHONPATH=src envs/main/bin/python scripts/build_sft_forward_tools.py \
  --split data/research/inverser/sft --output data/research/inverser-sft-fwd60 \
  --tool-fraction 0.6 --workers 16
PYTHONPATH=src envs/main/bin/python scripts/build_inverser_recover.py \
  --source data/research/inverser-sft-fwd60 --output data/research/inverser-sft-fwd60-recover \
  --split data/research/inverser/sft --share 0.15 --workers 16
PYTHONPATH=src envs/main/bin/python scripts/build_unified_sft.py \
  --base data/research/inverser-sft-fwd60-recover \
  --t5 data/research/inverser-sft-t5mix-v2-recover \
  --output data/research/inverser-sft-unified-v2-recover

# 2) 单阶段多模态 LoRA SFT（自动屏蔽 <result> 与失败 <call> 的训练损失）
PYTHONPATH=src envs/main/bin/torchrun --standalone --nproc-per-node=4 --module inverser train-capo-sft \
  --split data/research/inverser-sft-unified-v2-recover \
  --model-path Qwen/Qwen3.5-9B \
  --output data/research/sft-unified-seed42 \
  --steps 1000 --save-every 100 --seed 42 \
  --mask-tool-results --mask-failed-calls
```

### 3.3 统一强化学习后训练（`Outcome GRPO` / `Scalar FAPO` / `Shared-Advantage` / `FFPO`）

```bash
# 双卡异步分离启动（1 卡 vLLM 采样服务 + 1 卡 GRPO/FFPO 训练器）
# MODE 可选：outcome | scalar | shared | ffpo
MODE=ffpo FFPO_LAMBDA=0.5 STEPS=480 SEED=42 \
  BASE_MODEL=Qwen/Qwen3.5-9B \
  ADAPTER=data/research/sft-unified-seed42/checkpoint-850 \
  OUT=data/research/unified-ffpo-lam0.5-seed42 \
  SERVER_GPU=0 TRAIN_GPU=1 PORT=18091 \
  bash scripts/run_unified_rl.sh
```

### 3.4 统一评测与四象限失败归因

```bash
# 1) T4（With-Tool / No-Tool）与正向（locate+calc）评测
PYTHONPATH=src envs/main/bin/python scripts/tool_t4_eval.py \
  --split data/research/inverser/valid --model <merged_checkpoint_dir> \
  --output data/research/toolval-run-checkpoint-480-all-n1000 --mode all --count 1000
PYTHONPATH=src envs/main/bin/python scripts/tool_fwd_eval.py \
  --split data/research/inverser/valid --model <merged_checkpoint_dir> \
  --output data/research/fwd-run-480-valid1000 --mode locate_calc --count 1000

# 2) 汇总 T1-T5 全表 & 运行 (S × E) 四象限归因与蒙对率统计
PYTHONPATH=src envs/main/bin/python scripts/summarize_unified_eval.py . unified-ffpo-lam0.5-seed42
PYTHONPATH=src envs/main/bin/python scripts/quadrant_attribution.py \
  artifacts/quadrant_summary.jsonl \
  data/research/toolval-unified-ffpo-lam0.5-seed42-checkpoint-480-all-n1000
```

> 冰壶域（`FCV1` C++ 引擎编译、基准生成、同构 SFT、工具评测与三层失败诊断 `failure_diagnosis.py`）完整步骤见 [`curling/README.md`](curling/README.md)。

---

## 4. 仓库目录结构

```text
InverseR/
├── README.md                         # 项目总览、核心结论与快速复现命令
├── docs/
│   ├── PROGRESS.md                   # 2026-12 最新实验全表、四象限归因与 FFPO 进展
│   ├── README.md                     # 研究协议与设计文档索引
│   ├── benchmark/                    # 基准评测与盲测协议说明
│   └── research/                     # 历史方案、模型横评与预注册文档
├── src/inverser/
│   ├── cli.py / runtime.py           # 统一 CLI 入口（含 train-capo-sft / train-unified-grpo / train-ffpo-grpo）
│   ├── core/                         # 刚体台球物理封装、双视角渲染、Schema 与基础指标
│   ├── benchmark/                    # InverseR 视觉任务构建与标签解析校验
│   ├── capo/                         # SFT、交互环境、思考期工具（skills.py / fwd_tools.py）与 FAPO/FFPO 训练器
│   └── eval/                         # 评测器、Agentic 基线、配对 Bootstrap 分析与 W&B 同步
├── scripts/                          # 台球数据构建、错误恢复、评测汇总、四象限归因与 RL 启动脚本
│   ├── build_inverser.py             # 台球 SFT/RL/valid/test 与反事实双胞胎场景生成
│   ├── build_sft_tools.py            # T4 思考期工具 SFT 轨迹生成
│   ├── build_sft_forward_tools.py    # 正向（T1-T3）60/40 同构工具 SFT 轨迹生成
│   ├── build_t5_sft.py / build_t5_rl.py # T5 多轮摩擦辨识 SFT 与 RL 题目构建
│   ├── build_inverser_recover.py     # 15% 工具调用错误自恢复片段注入与校验
│   ├── build_unified_sft.py          # 单阶段全任务统一 SFT 数据混合
│   ├── run_unified_rl.sh             # Outcome / Scalar FAPO / Shared-Adv / FFPO 通用启动脚本
│   ├── tool_t4_eval.py / tool_fwd_eval.py # T4 与正向思考期工具评测器
│   ├── summarize_unified_eval.py     # T1-T5 跨检查点指标汇总表导出
│   └── quadrant_attribution.py       # (S × E) 四象限失败归因与蒙对率重放评测
├── curling/                          # 锦标赛混双冰壶域（独立 C++ FCV1 引擎 + 完整构建/训练/诊断流水线）
│   ├── README.md                     # 冰壶域编译、数据构建、SFT 与评测说明
│   └── scripts/                      # fcv1p.cpp, curlsim.py, build_bench.py, build_curling_sft.py,
│                                     # build_curling_recover.py, curling_tools_eval.py, failure_diagnosis.py 等
└── tests/                            # 单元测试与物理/奖励/FFPO 回归测试集
```

---

## License

原创代码与文档采用 [MIT License](LICENSE)；第三方基准数据集与预训练权重遵循各自上游许可协议。
