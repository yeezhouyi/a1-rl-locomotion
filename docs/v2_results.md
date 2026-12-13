# Unitree A1 Locomotion V2 — Measured Industrial Benchmark Report

All figures below are directly measured on RTX 4060 Laptop (WSL2, JAX 0.8.2 + MuJoCo-MJX 3.15.0 + Warp 1.18.0) and Google Colab NVIDIA L4 (24 GB).

## 1. Phase 1: Single-Stage Asymmetric AC + DreamWaQ-lite vs Baselines

Controlled 4-algorithm × 3-seed comparison (`12/12` walking convergence, zero standing collapse after adding command curriculum, `tracking_sigma` annealing `0.35 -> 0.15`, and rollout `vae_eps` reuse in PPO updates; `sim_dt=0.002`, 500 Hz explicit PD `Kp=30.0, Kd=0.8`, `solver_iterations=12`, 30M steps/seed, 64 eval episodes/scenario):

| Scenario | Oracle (Upper Bound) | Two-Stage RMA | Single-Stage Asym+Est (V2) | DR-PPO (No History) |
|---|---|---|---|---|
| Nominal RMSE (m/s) | **0.132 ± 0.009** | 0.146 ± 0.018 | 0.164 ± 0.008 | 0.195 ± 0.034 |
| Slippery ($\mu=0.25$) RMSE | **0.164 ± 0.007** | 0.185 ± 0.025 | 0.179 ± 0.013 | 0.202 ± 0.009 |
| High Friction ($\mu=1.25$) RMSE | **0.138 ± 0.014** | 0.161 ± 0.018 | 0.201 ± 0.039 | 0.226 ± 0.035 |
| Heavy Payload (+1.5 kg) RMSE | **0.135 ± 0.012** | 0.146 ± 0.017 | 0.158 ± 0.001 | 0.199 ± 0.017 |
| Lateral Push (1.0 m/s) RMSE | **0.169 ± 0.010** | 0.198 ± 0.007 | 0.196 ± 0.008 | 0.231 ± 0.013 |
| Cold-Start Convergence (s) | **0.21** | 0.23 | 0.39 (*H=6*) / **0.20** (*H=10*) | 0.40 |
| Cost of Transport (CoT) | 0.92 | 0.93 | 1.10 | 1.03 |
| Explicit Velocity Est. MAE (m/s) | — | — | **0.035 – 0.054** | — |
| Survival Rate | 1.00 | 0.98 – 1.00 | **1.00** | 1.00 |

- **History window ablation (`H=6 -> H=10`, seed 0)**: Cold-start convergence improved `0.38 s -> 0.20 s` (matching Oracle), `vel_est_mae` improved `0.050 -> 0.042 m/s`, `CoT` improved `1.29 -> 1.21`, with nominal RMSE `+0.02 m/s` (`0.168 -> 0.188 m/s`), passing 5/5 functional gates.

## 2. Phase 2: 10-Level Box-Geom Terrain Curriculum (500 Hz Explicit PD)

- **Physics & throughput**: Replaced `hfield` with 260 static `margin="0"` box geoms (30 lanes: 3 families × 10 levels). Achieved **75,744 steady control steps/s** (1,536 envs on NVIDIA L4) and **56,985 control steps/s** (1,024 envs on RTX 4060 Laptop).
- **Automatic per-env curriculum**: `promote >= 0.50 * expected_dx`, `demote < 0.30 * expected_dx` (`episode_length=600`).
  - 100M-step run (`v2_p2_curr100m_s0`, 1,536 envs): `terrain_level_mean` climbed `0.00 -> 5.16` by 50M steps, then **plateaued at 5.16 for the remaining 50M steps** while `lin_vel_err` regressed `0.287 -> 0.330`. Because promotion is effectively one-way, the training distribution concentrated at Levels 5–6 and the policy **forgot the low levels**: the post-hoc 30-lane sweep shows `slopes L1–L4 = 0%` and `discrete = 0%` at every level, even though the same configuration reached `slopes 91–100%` after only 20M steps at 512 envs. The final 50M steps of this run did not produce a usable policy.
  - 30M-step continuation (`v2_p2_stairboost_30m`, warm-started from the 100M checkpoint): `terrain_level_mean 4.00 -> 5.48`, `terrain_level_max 9.0`; low-level slopes recovered (`L1–L4 = 91/100/81/75%`).
- **30-lane blind evaluation (`v2_p2_stairboost_30m`, one-sided 13 cm clearance + `feet_air_time=0.8`, 32 ep/lane, 12 s horizon)**:
  - **Slopes (5° → 20°)**: All 10 levels `mean_dx = 6.44 – 6.91 m` (exceeding 6.24 m / 80% expected distance threshold across every incline up to 20°).
  - **Discrete Obstacles (±2 → ±6 cm)**: All 10 levels `mean_dx = 5.15 – 6.05 m` with zero falls, but **every level stays below the 6.24 m (80% of expected) success threshold**, so the discrete family scores `0 – 28%` blind traversal success. The robot does not fall — it under-tracks (~0.43–0.50 m/s against a 0.65 m/s command). Note this is a regression versus the 20M flat-curriculum baseline, which reached `72 – 100%` on the same family; the stair-oriented reward change (`one-sided 13 cm clearance` + `feet_air_time=0.8`) traded discrete-obstacle capability for slope/stair margin.
  - **Stairs (3 → 12 cm)**: Climbs cleanly up to 8 cm (`L1 3cm: 6.33 m`, `L5 7cm: 4.50 m`, `L6 8cm: 3.59 m`), explicit velocity estimator MAE **`0.0635 m/s`** on rough terrain; L7–L10 (9–12 cm) hits the kinematic lift ceiling of `action_scale=0.5 rad` around `q0`.

### 2.1 P2 Single-Variable Continuation: Family-Bound Curriculum, Per-Joint Scale, Gait Shaping (Colab L4, 1,536 envs)

**Run 1 — `v2_p2_family_pjs_60m` (negative result, 60M steps)**: warm-started from the scalar-`0.5` flat policy `p1_asym_s0.npz` and switched to `--per-joint-scale (0.30, 0.70, 0.75)` with a 20% all-level hard anchor. Flat OOD still survives `100%` at `RMSE = 0.144 m/s`, but the action-scale mismatch drives `CoT` to `1.537` (`high_fric_1.25 = 1.657`, failing the `1.50` gate), and the policy stalls at every riser / discrete leading edge (`x = x0 + 1.2 m`, `dx ≈ 0.98–1.10 m`) in a "brake-and-survive" local optimum. **Conclusion: per-joint scale cannot be warm-started from a scalar-`0.5` policy.**

**Run 2 — `v2_p2_family_replay_30m` (30M steps, `455.9 s`, `steady_sps = 73,599`)**: warm-start `v2_p2_stairboost_30m`, scalar `action_scale = 0.5`, family-bound curriculum (`arange % 3`), `legged_gym` wrap-around, 20% orthogonal all-level anchors, mild `--stair-boost` (`max_foot_height = 0.12 m`, `feet_air_time = 0.45`):
- **Flat OOD (5/5 gates, 100% survival)**: `nominal RMSE = 0.147 m/s, CoT = 0.842, vel_est_mae = 0.0401 m/s`; `slippery_0.25 = 0.148 / 0.849`; `high_fric_1.25 = 0.171 / 0.884`; `heavy_payload (+1.5 kg) = 0.146 / 0.791`; `push_1.0ms = 0.198 / 0.833`. **CoT is 23.5% lower than Phase 1 (`1.10`).**
- **30-lane blind traversal**: stairs L0–L4 `43.8–75.0%` (`mean_dx = 5.78–6.26 m`), L5 `9.4%` (`3.89 m`), L6–L9 `0%`; steep slopes L7–L9 `81.3–93.8%` (`6.82–7.09 m`), gentle slopes L0–L4 `0–3.1%` (`4.15–5.00 m`, conservative cruise); discrete blocks `0–25.0%` (`5.43–5.91 m`).

**Run 3 — `v2_p2_upright_trot_40m` (40M steps, `580.5 s`, `steady_sps = 75,016`)**: warm-start Run 2, scalar `0.5`, plus `--upright-trot` (`base_height = -25.0`, `pose = -0.30`, `feet_air_time = 0.60`, `trot_gait = 0.35`):
- **Flat OOD (5/5 gates, 100% survival)**: `nominal RMSE = 0.162 m/s`, **`CoT = 0.760` (30.9% below Phase 1)**, `vel_est_mae = 0.0383 m/s`; `slippery_0.25 = 0.163 / 0.736`; `high_fric_1.25 = 0.190 / 0.811`; `heavy_payload = 0.153 / 0.741`; `push_1.0ms = 0.199 / 0.755`.
- **30-lane blind traversal**: stairs L0–L3 `50.0–71.9%` (`5.51–6.17 m`), **L4–L5 (7–8 cm) up to `28.1%`** (`5.60 / 4.66 m`), L6 reaches `1.52 m`; **discrete blocks jump to `25.0–68.8%`** (L7 `68.8%`, L9 `62.5%`, `mean_dx = 4.81–6.22 m`); steep slopes L7–L9 fall back to `15.6–28.1%` (`5.92–6.25 m`) — a trade-off against the strong `base_height = -25.0` on down-slope posture.

### 2.2 V2.1 Unified Single-Model All-Terrain 3-Seed Benchmark (`v2.1-unified-terrain` @ `147e5ac`)

To eliminate the V2.0 `slope` vs `stair` model split, discrete-block under-tracking, single-seed terrain limitation, and hind-leg knee-walking reward hacking simultaneously, V2.1 (`--v21-unified`, trained **from scratch** for 70M steps × 3 independent seeds `SEED=0/1/2`, `envs=1024`, `sim_dt=0.002`, `solver_iterations=12`, `ls_iterations=20`) combines:
1. **P0 — Unified upright stance & stance-relative height**: `UPRIGHT_DOF_POS = (0.0, 0.72, -1.44) × 4` (rigid height `0.321 m`, loaded equilibrium `~0.28–0.33 m`), `spawn_z = 0.34 m`, from-scratch `--per-joint-scale (0.30, 0.70, 0.75)`, and stance-foot-weighted ground elevation (`use_stance_height = True`, `base_height = -7.0`).
2. **P1 — `H=10` history + DreamWaQ auxiliary terrain decoder**: 450D observation history (`H=10`) with training-only decoder heads reconstructing 4-foot contacts (BCE, `0.2`) and 45D local terrain height scan (MSE, `0.5`) from `[v_hat, z]` — zero extra sensors or ONNX deployment overhead.
3. **P2 — Omnidirectional anchor drills & 4-quadrant motor envelope**: 20% anchor envs drill full `(vx, vy, wz)` + 15% zero-velocity stand-still; 4-quadrant asymmetric `torque_speed_limit` (`max_joint_vel = 21.0 rad/s`, preserving full reverse braking damping) in both MJX and C++17.
4. **Warp throughput fix (`aee4349`)**: setting `mx.opt._impl.warn_overflow = 0` prunes GPU-side `wp.printf` linesearch overflow stalls at compile time (`ls_warns: 2.21M -> 0`), restoring steady throughput to **58k–59k sps (RTX 4060)**, **33.4k sps (Colab T4)**, and **65.0k–65.2k sps (Colab L4, ~18.7 min / 70M per seed: `s0=1,123.5 s`, `s1=1,126.4 s`, `s2=1,123.2 s`)**.
5. **Natural 4-paw gait enforcement (`147e5ac`)**: added 8 non-foot knee/shin `<contact>` sensors (`{leg}_thigh3`, `{leg}_calf1`), `undesired_contact = -2.5`, `calf_fold = -5.0` (`q_calf < -2.20 rad`), and stronger `pose = -0.45`, `orientation = -5.0`, `stand_still = -2.0` — driving final `undesired_contact` down to **`0.0055–0.0067`** across all 3 seeds and eliminating the hind-leg knee-walking artifact present in pre-fix `aee4349`.

#### (A) 30-Lane Blind Terrain Traversal (`3 seeds × 32 ep/lane`, `mean ± std %`, `cmd_vx = 0.65 m/s`)

| Terrain Family | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Stairs (3→12 cm)** | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `99.0±1.8` | `100.0±0.0` | `99.0±1.8` | `92.7±12.6` | **`99.0±1.8`** | `92.7±10.0` | `80.2±24.3` |
| **Slopes (5°→20°)** | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` |
| **Discrete (±2→±6 cm)** | `71.9±48.7` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `100.0±0.0` | `99.0±1.8` |

- **Slopes solved across all 10 levels**: L1–L10 (5°–20°) achieve **`100.0 ± 0.0%`** across all 3 seeds (30/30 seed-lanes at 100%).
- **Stairs breakthrough**: 10 cm stairs (L8, Phase-2 85% gate) jump from V2.0's `0%` (and pre-fix `aee4349`'s `82.3±5.3%`) to **`99.0 ± 1.8%`** (`[100.0, 96.9, 100.0]`, **3/3 seeds pass**); 11 cm (L9) averages **`92.7 ± 10.0%`** (`[96.9, 100.0, 81.2]`), and 12 cm (L10) reaches **`80.2 ± 24.3%`** (`[87.5, 100.0, 53.1]`).
- **Discrete blocks & honest outlier note**: L2–L9 average **`100.0 ± 0.0%`** and L10 (±6 cm) averages **`99.0 ± 1.8%`** (`[96.9, 100.0, 100.0]`). On the lowest level L1 (±2 cm), `s0 = 100.0%` and `s1 = 100.0%`, while `s2` drops to `15.6%` despite scoring `100%` on L2–L10 — preserved honestly in the `71.9 ± 48.7%` aggregate.

#### (B) Flat 5-Scenario OOD (`3 seeds × 64 ep/scenario`, `mean ± std`, **15/15 Gate Pass**)

| Scenario | Gate Pass | Survival (%) | Lin Vel RMSE (m/s) | Yaw RMSE (rad/s) | CoT | Cold-Start (s) | Vel Est MAE (m/s) |
|---|---|---|---|---|---|---|---|
| **Nominal** | **3/3** | `100.0 ± 0.0` | **`0.1184 ± 0.0066`** | `0.1373 ± 0.0591` | `0.9125 ± 0.0821` | `0.307 ± 0.081` | **`0.0320 ± 0.0082`** |
| **Slippery ($\mu=0.25$)** | **3/3** | `100.0 ± 0.0` | `0.1867 ± 0.0171` | `0.1840 ± 0.0344` | `0.9683 ± 0.1049` | `0.993 ± 0.012` | `0.0781 ± 0.0075` |
| **High Fric ($\mu=1.25$)** | **3/3** | `100.0 ± 0.0` | **`0.1230 ± 0.0043`** | `0.1487 ± 0.0494` | `0.9071 ± 0.0870` | `0.307 ± 0.110` | `0.0333 ± 0.0093` |
| **Heavy Payload (+1.5 kg)** | **3/3** | `100.0 ± 0.0` | **`0.1161 ± 0.0048`** | `0.1494 ± 0.0699` | **`0.8323 ± 0.0800`** | `0.287 ± 0.076` | `0.0335 ± 0.0070` |
| **Lateral Push (1.0 m/s)** | **3/3** | `98.96 ± 1.80` | **`0.1782 ± 0.0015`** | `0.1476 ± 0.0585` | `0.9136 ± 0.0841` | `0.313 ± 0.083` | `0.0390 ± 0.0071` |

- **Cross-phase comparison**: Enforcing a natural 4-paw trot improved OOD robustness from `13/15` (`aee4349`) to **15/15 Gate Pass** across all 5 scenarios × 3 seeds while cutting CoT by ~12–13% (`0.832–0.968`). V2.1's single blind all-terrain model outperforms Phase 1's flat-only V2.0 `Asym+Est` on Nominal (`0.1184` vs `0.164`), Heavy Payload (`0.1161` vs `0.158`), High Friction (`0.1230` vs `0.201`), and Lateral Push (`0.1782` vs `0.196`) — and beats Phase 1's privileged `Oracle` (`0.132 ± 0.009`) on Nominal, High Friction, and Heavy Payload.

## 3. Phase 3: ONNX 3-Way Parity & C++17 Async Dual-Frequency Sim2Sim

- **3-way numerical parity (`tools/v2/export_onnx.py`, 1,000 random samples, opset 17)**:
  - `JAX (FP32) <-> ONNX Runtime`: max action error **`3.01e-6`**, max velocity estimate error **`8.64e-7`**
  - `PyTorch <-> ONNX Runtime`: max action error **`3.64e-6`**, max velocity estimate error **`6.56e-7`**
  - Gate (`< 1e-5`): **PASS (`true`)**
- **Solver floor audit (`tools/v2/solver_probe.py`)**: Warp (`iterations=12`) vs CPU MuJoCo (`iterations=100`) open-loop 4 s trajectory floor = `0.0081 rad` (`0.46°`).
- **V2.0 baseline C++17 zero-allocation deployment (`deploy_cpp/build/a1_sim2sim`)** — policy `v2_p2_stairboost_30m`:
  - 50 Hz ONNX Runtime C++ + 500 Hz explicit PD torque loop + **15 ms delay ring queue** + **±1.0 m/s bidirectional lateral pushes** at `t = 5 s` and `t = 10 s`, on the **flat** deployment target `a1_sim2sim.xml` (62 geoms):
  - **`fallen = false`**, 750 samples @ 50 Hz over 15 s; steady-state window `t >= 1.0 s`: `mean_vx = 0.692 m/s`, `RMSE = 0.132 m/s`, `est_mae = 0.045 m/s`, `min_base_z = 0.173 m`, inference `p50 = 41.1 μs` / `p99 = 110.6 μs`.

### 3.1 V2.0 Phase 3 Cross-Engine Terrain Sim2Sim (Run 2 vs Run 3 Split)

- **3-way numerical parity (1,000 samples, opset 17)**: `JAX <-> ORT` max action / velocity-estimate error `4.05e-6 / 7.15e-7`; `PyTorch <-> ORT` `3.70e-6 / 1.01e-6` (gate `< 1e-5`, pass).
- **C++17 Sim2Sim on CPU MuJoCo** (15 ms delay, 50 Hz ONNX policy + 500 Hz explicit PD):

| Scenario | Run 2 (`v2_p2_family_replay_30m`) | Run 3 (`v2_p2_upright_trot_40m`) |
| :--- | :--- | :--- |
| **Flat, 15 s (`cmd_vx=0.8`, ±1.0 m/s pushes)** | `final_x=8.77 m`, `min_z=0.174 m`, `RMSE=0.126`, `est_mae=0.041`, `75.4 W`, `p50=45.4 µs / p99=96.5 µs` | `final_x=8.38 m`, `mean_z=0.212 m`, `min_z=0.179 m`, `RMSE=0.157`, `est_mae=0.047`, **`67.1 W`**, `p50=45.7 µs / p99=63.0 µs` |
| **`slope:5` (13.3° up/down, 12 s, `cmd_vx=0.65`)** | **Full climb and descent**: `final_x=7.01 m`, `max_z=0.800 m`, `min_z=0.180 m`, `RMSE=0.099`, `69.5 W` | Tops out, then touches down on the descent: `final_x=5.28 m`, `max_z=0.807 m`, `min_z=0.048 m` |
| **`stair:5` (6 × 8.0 cm up/down, 12 s, `cmd_vx=0.65`)** | Honest failure boundary: stalls at the first riser (`final_x=0.94 m`, `max_z=0.280 m`) | **Full climb and descent: `final_x=5.64 m`, `max_z=0.744 m`, `min_z=0.181 m`, `mean_vx=0.490 m/s`, `73.4 W`, `p50=47.3 µs / p99=81.4 µs`** |

- **Root cause resolved in V2.1 (§2.2 & §3.2)**: V2.0's `DEFAULT_DOF_POS = (0.0, 0.9, -1.8) × 4` had a rigid height of only `0.249 m` (`0.21–0.22 m` loaded), forcing an unresolvable trade-off between strong `base_height = -25` (down-slope touch-down) and stair clearance. V2.1's tall stance `(0.0, 0.72, -1.44)` + stance-relative height eliminates this split.

### 3.2 V2.1 Unified Single-Model C++17 Sim2Sim & 42 s Composite One-Shot (`v21_gait_70m_s0` @ `147e5ac` / `1804fc9`)

One self-contained single-file ONNX model (`a1_policy.onnx`, `839,703 B`, `H=10` 450D input, NumPy vs ONNX Runtime max error `2.44e-6 < 1e-5`, 50 Hz ONNX Runtime + 500 Hz explicit PD with 4-quadrant torque-speed envelope + 15 ms delay ring queue) completes all 5 CPU MuJoCo scenes with **zero falls**, natural upright 4-paw clearance **`min_z = 0.309–0.329 m`** (up from `0.219 m` before the gait fix), and steady-state (`t >= 1.0 s`) tracking errors cut roughly in half:

| C++17 Sim2Sim Scene | Duration / Samples | `mean_vx` (m/s) | Lin Vel RMSE (m/s) | `est_mae` (m/s) | `min_z / max_z` (m) | Pos Power (W) | Latency `p50 / p99` (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`flat`** (`cmd_vx=0.80`, ±1.0 m/s pushes) | 14.98 s / 750 | `0.738` | **`0.084`** | `0.028` | `0.309 / 0.361` | `85.2` | `58.0 / 81.9` |
| **`slope:5`** (13.3° up/down, `cmd_vx=0.65`) | 11.98 s / 600 | `0.641` | **`0.058`** | `0.035` | `0.329 / 0.921` | `72.0` | `60.0 / 95.6` |
| **`stair:5`** (6 × 8.0 cm up/down, `cmd_vx=0.65`) | 11.98 s / 600 | `0.591` | **`0.096`** | `0.069` | `0.329 / 0.830` | `70.5` | `58.5 / 88.8` |
| **`discrete:5`** (±4 cm blocks, `cmd_vx=0.65`) | 11.98 s / 600 | `0.621` | **`0.062`** | `0.027` | `0.321 / 0.383` | `76.1` | `53.2 / 76.9` |
| **`composite_demo`** (42 s one-shot, `1804fc9`, WSL CPU) | **41.98 s / 2100** | `0.581` | **`0.099`** | **`0.038`** | **`0.327 / 0.993`** | **`69.7`** | **`22.9 / 73.4`** |

- **`composite_demo` 42 s one-shot course (`1804fc9`)**: continuous 26-box course (`flat + 1.0 m/s lateral push @ 3.5 s → 15° slope → ±5 cm discrete blocks → 6 × 8.5 cm stairs → in-place left yaw turn wz=+0.80 @ 34–38 s → zero-velocity stand-still @ 38–42 s`), executed end-to-end by a single blind ONNX policy with `fallen = false` and `p99 = 73.4 μs` on local WSL CPU (**6.8× margin** under the `< 500 μs` real-time gate).

## 4. Media & Artifacts

- `docs/media/a1_v21_composite_oneshot.mp4`: **V2.1 single-model 42 s C++17 composite course one-shot replay** (`v21_gait_70m_s0` @ `147e5ac` / `1804fc9`: natural 4-paw trot across flat+push → 15° slope → ±5 cm blocks → 8.5 cm stairs → in-place yaw turn → zero-velocity stop)
- `docs/media/fig1_algo_ood_coldstart.png`: Phase 1 4-algorithm OOD RMSE + cold-start curves (3-seed mean ± std)
- `docs/media/fig2_terrain_curriculum_heatmap.png`: Phase 2 30-lane blind terrain heatmap (V2.1 `147e5ac` 3-seed `mean ± std`)
- `docs/media/fig3_sim2sim_vel_push_tracking.png`: Phase 3 C++17 Sim2Sim $\hat{v}_t$ vs $v_t^{\text{gt}}$ under ±1.0 m/s pushes + inference latency histogram (`147e5ac` `s0` `flat_tel.csv`)
- `docs/media/a1_v2_sim2sim_15s.mp4`: V2.0 15 s @ 50 fps CPU MuJoCo Sim2Sim demo (`v2_p2_stairboost_30m`)
- `docs/media/a1_v2_sim2sim_15s_replay.mp4`: V2.0 Run 2 flat 15 s same-source replay
- `docs/media/a1_v2_sim2sim_slope_l5.mp4`: V2.0 Run 2 `slope:5` (13.3°) full 7.01 m climb-and-descent, 12 s replay
- `docs/media/a1_v2_upright_stair_l5.mp4`: V2.0 Run 3 `stair:5` (6 × 8.0 cm) full 5.64 m climb-and-descent, 12 s replay
