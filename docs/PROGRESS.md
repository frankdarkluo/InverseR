# InverseR Research Progress & Empirical Summary (2026-12)

This document summarizes the current benchmark freeze, three-level failure attribution (**The Prediction–Control Gap**), post-training algorithms (**Scalar FAPO** and **FFPO**), and verified experimental trajectories across **Billiards** and **Championship Curling**.

---

## 1. Benchmark Overview (`Billiards` + `Championship Curling`)

InverseR evaluates **2D-to-3D physical prediction, continuous inverse control, and interactive surface adaptation** across two complementary continuous-control domains without ground-truth 3D coordinates at test time:

| Domain | Engine / Source | Splits (`train / valid / test`) | Action Space | Core Dynamics |
| :--- | :--- | :--- | :--- | :--- |
| **Billiards** (`src/inverser/`, `scripts/`) | `Pooltool 0.6.0` (3D spin + collision + Coulomb friction) | `122,956` SFT + `30,652` RL / `19,132` valid / `20,366` test (+ `308` OOD dev, `1,234` OOD blind) | 4D continuous `CueAction`: $(\phi, v_0, a, b)$ | Spin-induced throw/curve, multi-ball collisions, cushion rebounds, counterfactual Anchor/Twin pairs |
| **Championship Curling** (`curling/`) | Parameterized DigitalCurling `FCV1` + CSAS 2026 championship shots | `34,000` train / `2,191` valid / `2,253` test (game-disjoint + $x$-mirrored) | Continuous + discrete delivery: $(v_0, x_{\text{aim}}, \text{turn} \in \{\text{cw}, \text{ccw}\})$ | Asymmetric ice friction & curl drift, multi-stone collisions, hidden ice calibration (`T5H`) |

### Unified Task Taxonomy (`2 × 3` Matrix)
- **Forward Physical Prediction (`T1–T3`)**: Given the `INITIAL` camera view and action specification, predict object-object contacts (`T1`), ordered boundary/cushion rebounds (`T2`), and final resting coordinates within $1r$ / $3r$ (`T3`; composite $S_{\text{total}} = 0.3 T_1 + 0.3 T_2 + 0.4 T_3$).
- **Single-Shot Inverse Control (`T4`, `No-Tool` & `With-Tool`)**: Given `INITIAL` and `GOAL` images, output a continuous action achieving resting-state match within $1r$. Evaluated both without tools (`No-Tool`) and with think-time tools (`locate`, `calc`, `rollout`).
- **Interactive Surface Adaptation (`T5` / `T5H`)**: Under unobservable friction, curl, or cushion restitution shifts, execute up to $B=3$ closed-loop trials (`replay`) to identify surface parameters and solve the target configuration.

---

## 2. Core Empirical Finding: The Prediction–Control Gap

Using simulator-verified contact forecasts ($E \in [0, 1]$) paired with $1r$ control outcomes ($S \in \{0, 1\}$) across all `684` contact-requiring scenes in `valid-1000`, every inverse control episode decomposes into four mutually exclusive quadrants:

| Method | Mode | Overall `T4` ($S=1$) | **Supported Success** ($S=1, E=1$) | **Unverified / Fluke** ($S=1, E<1$) | **Cond. Fluke Rate** $\Pr(E<1 \mid S=1)$ | **Predict-OK, Control-Fail** ($S=0, E=1$) | Both Fail ($S=0, E<1$) | Total $\Pr(E=1)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unified SFT** (`ckpt-850`) | `With-Tool` | `38.7%` | **`37.3%`** (`255`) | `1.5%` (`10`) | `3.8%` | `40.8%` (`279`) | `20.5%` (`140`) | `78.1%` |
| **Outcome GRPO** (`@360`) | `With-Tool` | `34.1%` | `31.0%` (`212`) | `3.1%` (`21`) | `9.0%` | `47.5%` (`325`) | `18.4%` (`126`) | `78.5%` |
| **Outcome GRPO** (`@600`) | `With-Tool` | `37.1%` | `35.2%` (`241`) | `1.9%` (`13`) | `5.1%` | `43.4%` (`297`) | `21.3%` (`146`) | `78.7%` |
| **Outcome GRPO** (`@720`) | `With-Tool` | `35.1%` | `29.8%` (`204`) | **`5.3%` (`36`)** | **`15.0%`** | `39.8%` (`272`) | `30.4%` (`208`) | **`69.6%`** |
| **Scalar FAPO** (`@480`) | `With-Tool` | **`38.9%`** | **`37.1%`** (`254`) | `1.8%` (`12`) | `4.5%` | `45.2%` (`309`) | `15.9%` (`109`) | `82.3%` |
| **Scalar FAPO** (`@600`) | `With-Tool` | `36.4%` | `34.9%` (`239`) | `1.5%` (`10`) | `4.0%` | `48.8%` (`334`) | `14.8%` (`101`) | `83.8%` |
| **Scalar FAPO** (`@720`) | `With-Tool` | `34.2%` | `33.0%` (`226`) | `1.2%` (`8`) | **`3.4%`** | `54.4%` (`372`) | **`11.4%` (`78`)** | **`87.4%`** |
| **Scalar FAPO** (`@900`) | `With-Tool` | `34.6%` | `33.6%` (`230`) | **`1.0%` (`7`)** | **`3.0%`** | `50.9%` (`348`) | `14.5%` (`99`) | `84.5%` |
| **Unified SFT** (`ckpt-850`) | `No-Tool` | **`7.7%`** | **`6.1%`** (`42`) | `1.6%` (`11`) | `20.8%` | `56.6%` (`387`) | `35.7%` (`244`) | `62.7%` |
| **Outcome GRPO** (`@360`) | `No-Tool` | `6.0%` | `4.1%` (`28`) | `1.9%` (`13`) | `31.7%` | `58.2%` (`398`) | `35.8%` (`245`) | `62.3%` |
| **Scalar FAPO** (`@480`) | `No-Tool` | `6.3%` | `4.4%` (`30`) | `1.9%` (`13`) | `30.2%` | **`62.3%`** (`426`) | **`31.4%` (`215`)** | **`66.7%`** |

### Three Key Diagnostic Insights
1. **Knowing Physics $\neq$ Executing Continuous Control**: Across all models, `40.8%–54.4%` (`With-Tool`) and `56.6%–62.3%` (`No-Tool`) of contact shots fall into **($S=0, E=1$)**—the model predicts the exact contact sequence of its own action, yet misses the $1r$ target tolerance. Decomposing ($S=0, E=1$) confirms that **`95.8%`** (`With-Tool`) and **`87.1%–91.7%`** (`No-Tool`) are genuine ball/rail collisions rather than trivial empty-table shots.
2. **Outcome-Only GRPO Degrades Forecast Fidelity Over Training**: By step `720`, `Outcome GRPO` suffers a **5× surge in conditional flukes (`15.0%` vs. `3.0%–3.4%` for `Scalar FAPO`)**, while its contact prediction accuracy $\Pr(E=1)$ drops `-8.5` points below SFT (`69.6%` vs. `78.1%`).
3. **Scalar FAPO Elevates Forecast Accuracy (`87.4%`) Without Translating Prediction Into Control**: Sequence-level multiplicative gating penalizes an accurate forecast whenever continuous action execution misses $1r$, motivating token-level credit decomposition (**FFPO**).

---

## 3. Billiards Main Benchmark Trajectory (`120 → 900` Steps)

All RL runs initialize from the same single-stage `Unified SFT` checkpoint (`sft-unified-seed42/checkpoint-850`), share identical prompts, data order (`seed=42`), group size ($G=8$), and KL regularization ($\beta_{\text{KL}}=0.04$), and are evaluated on `valid-1000` (`T1–T4`) and `ood-dev-308` (`T5`, $B=3$):

| Method | Step | `T1` | `T2_set` | `T3@1r` | `S_total` | `T4` (`No-Tool`) | `T4` (`With-Tool`) | `T5` (`OOD-308`) | **4-Task Mean** | Contact Fluke $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` (Zero-shot) | — | `46.5` | `15.7` | `0.6` | `18.9` | `1.1` | `4.1` | `0.0` | `6.03` | — |
| **Unified SFT** (`ckpt-850`) | `0` | `81.9` | `74.4` | **`41.5`** | **`60.0`** | `23.3` | `54.1` | `21.8` | `39.80` | `3.8%` |
| **Outcome GRPO** (Matched) | `120` | `79.6` | `75.5` | `37.6` | `57.7` | `34.5` | `51.6` | `29.2` | `43.25` | `11.0%` |
| **Outcome GRPO** (Matched) | `240` | `80.8` | `75.4` | `37.2` | `57.9` | `34.5` | `55.9` | `35.1` | `45.85` | `7.2%` |
| **Outcome GRPO** (Matched) | `360` | `80.8` | `75.6` | `38.6` | `58.4` | `33.7` | `54.2` | `34.4` | `45.18` | `9.0%` |
| **Outcome GRPO** (Matched) | `480` | `81.7` | `76.5` | `38.4` | `59.0` | `33.3` | `55.6` | `33.4` | `45.33` | `6.5%` |
| **Outcome GRPO** (Matched) | `600` | `80.8` | `76.0` | `38.1` | `58.4` | `34.6` | `56.3` | `31.2` | `45.13` | `5.1%` |
| **Outcome GRPO** (Matched) | `720` | `81.5` | `76.8` | `37.9` | `58.8` | **`35.8`** | `54.9` | `36.0` | `46.38` | `15.0%` |
| **Partial-Gate RL** (`T5` ungated) | `720` | `80.8` | `75.7` | `37.5` | `58.1` | `33.0` | `55.1` | `37.0` | `45.80` | `6.1%` |
| **Partial-Gate RL** (`T5` ungated) | `900` | `80.7` | `76.6` | `36.2` | `57.7` | `34.0` | `49.7` | `28.9` | `42.58` | `5.8%` |
| **Scalar FAPO** (Full Gate) | `240` | `80.7` | `75.4` | `37.7` | `58.1` | `33.4` | `57.3` | `26.6` | `43.85` | `4.9%` |
| **Scalar FAPO** (Full Gate) | `480` | `82.1` | `76.9` | `38.6` | `59.3` | `34.5` | **`57.4`** | `32.8` | `46.00` | `4.5%` |
| **Scalar FAPO** (Full Gate) | `600` | `82.3` | `76.9` | `38.6` | **`59.4`** | `33.7` | `55.8` | **`38.0`** | **`46.73`** | `4.0%` |
| **Scalar FAPO** (Full Gate) | `720` | **`82.8`** | `76.9` | `36.9` | `58.8` | `33.1` | `54.2` | `32.8` | `44.73` | `3.4%` |
| **Scalar FAPO** (Full Gate) | `840` | `82.6` | **`78.3`** | `37.5` | **`59.4`** | `34.6` | `53.8` | **`38.0`** | `46.45` | `5.2%` |
| **Scalar FAPO** (Full Gate) | `900` | `81.9` | `77.6` | `37.3` | `58.9` | `35.6` | `54.5` | `37.0` | `46.50` | **`3.0%`** |

*(4-Task Mean $= \frac{1}{4}(S_{\text{total}} + T_{4,\text{none}} + T_{4,\text{all}} + T_5)$. Notice that leaving `T5` ungated in `Partial-Gate RL` causes late-stage collapse on both `T5` (`37.0% → 28.9%`) and `T4 With-Tool` (`55.1% → 49.7%`) by step `900`, whereas full-gate `Scalar FAPO` sustains `46.50%–46.73%` and drives contact flukes down to `3.0%`.)*

---

## 4. Methodological Progression: Forecast-Factorized Policy Optimization (`FFPO`)

To prevent control execution misses from penalizing accurate physical forecasts while keeping action generation anchored to simulator-consistent outcomes, **FFPO** (`src/inverser/capo/ffpo_grpo.py`) assigns decoupled group-normalized advantages across `<events>...</events>` forecast tokens and `<cue>...</cue>` action tokens:

$$A_i^{\mathrm{act}} = \operatorname{GN}\!\left(R_{\mathrm{FAPO}, i}\right), \qquad A_i^{\mathrm{pred}} = A_i^{\mathrm{act}} + \lambda \operatorname{GN}\!\left(E_i\right)$$

with a zero-contact guard ($E_i \leftarrow 0$ on trivial empty-felt misses when the target layout requires moving an object ball).

### Controlled Single-Variable Ablation Matrix (Active)
All four arms share the exact `train-unified-grpo` prompt/data stream so differences isolate credit assignment:

| Arm | Forecast Token Advantage | Action Token Advantage | CLI Invocation | Status |
| :--- | :---: | :---: | :--- | :--- |
| **Outcome GRPO** | $\operatorname{GN}(R_{\mathrm{out}})$ | $\operatorname{GN}(R_{\mathrm{out}})$ | `train-unified-grpo --t5-reward outcome --base-reward outcome` | Step `759 / 900` (`120..720` evaluated) |
| **Scalar FAPO** ($\lambda = 0$) | $A_g$ | $A_g$ | `train-unified-grpo --t5-reward capo --base-reward capo` | **Complete (`900 / 900` evaluated)** |
| **Shared-Advantage** ($\lambda = 0.5$) | $A_g + 0.5 A_E$ | $A_g + 0.5 A_E$ | `train-ffpo-grpo --ffpo-lambda 0.5 --shared-advantage` | Active (`480` steps; `ckpt-120` evaluating) |
| **FFPO** ($\lambda = 0.5$) | $A_g + 0.5 A_E$ | $A_g$ | `train-ffpo-grpo --ffpo-lambda 0.5` | Active (`480` steps; `ckpt-120` evaluating) |

---

## 5. Championship Curling Benchmark & SFT v2 Upgrade

### Baseline Evaluation (`test-500`)
| Model | `T1` | `T2_set` | `T3@1r` | `S_total` | `T4` (`No-Tool`) | `T4` (`With-Tool`) | `T5` (Std Ice) | `T5H` (Hidden Ice) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` (Zero-shot) | `15.8` | `61.8` | `37.4` | `38.2` | `0.2` | — | `0.0` | `0.2` |
| `Billiards SFT` (Zero-shot Transfer) | `6.6` | `64.8` | `22.3` | `30.4` | `0.0` | `0.0` | `0.2` | `0.0` |

### Isomorphic Single-Stage Curling SFT (`curling-sft-v2-recover`, Active 1.00-Epoch Run)
- **`63,312` rows** built by `curling/scripts/build_curling_sft.py` + `build_curling_recover.py`:
  - **Forward (`T1–T3`)**: `60%` `locate + calc` tool-assisted traces + `40%` white-box FCV1 analytical trajectories (eliminating the train-test distribution mismatch on `No-Tool` Forward).
  - **Inverse (`T4`)**: `70%` think-time tool traces (`locate`, `calc`, `rollout`) + `30%` white-box FCV1 geometry/curl traces.
  - **Interactive Adaptation (`T5` + `T5H`)**: Boosted from `2.4%` to **`14.1%`** (`8,900` multi-turn calibration episodes across shifted friction and curl sheets).
  - **Error Recovery**: `15%` synthetic tool-error recovery segments (`--mask-tool-results --mask-failed-calls`), `0` replay mismatches across `288,354` verified calls/answers.
