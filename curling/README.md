# InverseR Curling Domain

Championship mixed-doubles curling benchmark (`T1`–`T5` + hidden-ice `T5H`), SFT corpus builders, and think-time tool evaluators built on parameterized DigitalCurling FCV1 physics and CSAS 2026 championship shot records.

## Core Modules (`curling/scripts/`)

| File | Purpose |
|---|---|
| `fcv1p.cpp`, `dc_sim.cpp` | Parameterized FCV1 C++ engine (`friction`, `curl`, `restitution`, `stone_friction`) and DigitalCurling reference driver |
| `curlsim.py`, `render.py` | Sheet geometry, coordinate frames, `ctypes` engine wrapper, and stone/house image renderer |
| `build_bench.py`, `add_forward.py` | Builds game-disjoint `train/valid/test` splits (`T4`, `T5`, `T5H`) with x-mirrors and adds `T1`–`T3` forward tasks |
| `bench_score.py`, `fit_hit_forms.py` | Forward/inverse physics verifier, scorer, and FCV1 closed-form constant fitter |
| `build_curling_sft.py` | Isomorphic `inverser-sft-v2` SFT builder (`60/40` Forward `locate+calc`/white-box, `70/30` `T4` all-tools/white-box, and `T5/T5H` calibration episodes) |
| `build_curling_recover.py` | Injects `15%` error-recovery segments (`failed <call> -> tool error -> 1-line fix -> corrected <call>`) verified against `curling_tools_eval` |
| `curling_tools_eval.py`, `curling_eval.py`, `eval_report.py` | In-process vLLM think-time tool evaluator (`FWD`, `T4`, `T5`, `T5H`), OpenAI-endpoint evaluator, and summary reporter |
| `failure_diagnosis.py` | Three-level failure attribution across scene perception (`reading_forward` / `Read:`), physical priors (`too_slow`, turn, curl compensation, component oracles), and feedback utilization |
| `curling_quadrant_attribution.py` | `(S × E)` four-quadrant Prediction–Control Gap & fluke-rate replay scorer on FCV1 physics |
| `build_curling_t5_rl.py` | Builds multi-turn `T5` / `T5H` RL calibration prompts from the game-disjoint `pool == "rl"` split |
| `curling_grpo.py`, `run_curling_rl.sh` | Unified Curling RL trainer (`binary_outcome`, `dense_outcome`, `scalar_fapo`, `ffpo_v2`) supporting both 2-GPU split and 1×A100 co-located modes |

## Quick Build & Pipeline

1. **Compile `bin/libfcv1p.so`** (against DigitalCurling / Box2D headers):
   ```bash
   cd curling
   mkdir -p bin
   DC=third_party/digitalcurling_DigitalCurling
   B=$DC/build/linux-x64
   g++ -O2 -std=c++17 -shared -fPIC scripts/fcv1p.cpp -o bin/libfcv1p.so \
     -I"$B/_deps/box2d-src/include" "$B/_deps/box2d-build/bin/libbox2d.a"
   ```

2. **Construct Benchmark (`T1`–`T5` + `T5H`)**:
   ```bash
   python -I scripts/build_bench.py data/csas2026 data/bench --sizes all --mirror \
     --ref 1,1,1,0.2 --t5-fric 0.83,1.15 --t5-curl 0.90,1.10
   python -I scripts/add_forward.py data/bench
   python -I scripts/bench_score.py verify data/bench
   ```

3. **Build SFT + Error-Recovery Corpus & Train**:
   ```bash
   python -I scripts/build_curling_sft.py data/bench ../data/research/curling-sft-v2 --procs 24
   python -I scripts/build_curling_recover.py ../data/research/curling-sft-v2 \
     ../data/research/curling-sft-v2-recover --bench data/bench --share 0.15 --procs 24

   cd ..
   PYTHONPATH=src python -m inverser train-capo-sft \
     --split data/research/curling-sft-v2-recover \
     --output data/research/curling-sft-v2-recover-1ep-seed42 \
     --model-path Qwen/Qwen3.5-9B --steps 1979 --save-every 400 --seed 42 \
     --per-device-batch 1 --mask-tool-results --mask-failed-calls
   ```

4. **Evaluate & Run 3-Level Failure Attribution**:
   ```bash
   PYTHONPATH=../src python scripts/curling_tools_eval.py --model <merged_model> \
     --bench data/bench --split test --tasks T4 --mode all --count 500 --out outputs/t4_tools.jsonl
   python -I scripts/eval_report.py data/bench test outputs/*.jsonl
   python -I scripts/failure_diagnosis.py data/bench test sft=outputs/t4_tools.jsonl
   ```
