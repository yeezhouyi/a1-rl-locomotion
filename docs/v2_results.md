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

## 3. Phase 3: ONNX 3-Way Parity & C++17 Async Dual-Frequency Sim2Sim

- **3-way numerical parity (`tools/v2/export_onnx.py`, 1,000 random samples, opset 17)**:
  - `JAX (FP32) <-> ONNX Runtime`: max action error **`3.01e-6`**, max velocity estimate error **`8.64e-7`**
  - `PyTorch <-> ONNX Runtime`: max action error **`3.64e-6`**, max velocity estimate error **`6.56e-7`**
  - Gate (`< 1e-5`): **PASS (`true`)**
- **Solver floor audit (`tools/v2/solver_probe.py`)**: Warp (`iterations=12`) vs CPU MuJoCo (`iterations=100`) open-loop 4 s trajectory floor = `0.0081 rad` (`0.46°`).
- **C++17 zero-allocation deployment (`deploy_cpp/build/a1_sim2sim`)** — policy `v2_p2_stairboost_30m` (the same checkpoint behind Fig. 2, so Phase 2/3/4 share one provenance):
  - 50 Hz ONNX Runtime C++ + 500 Hz explicit PD torque loop + **15 ms delay ring queue** + **±1.0 m/s bidirectional lateral pushes** at `t = 5 s` and `t = 10 s`, on the **flat** deployment target `a1_sim2sim.xml` (62 geoms; the deploy XML is forced to `terrain="flat"` so training terrain can never leak into the target scene):
  - **`fallen = false`**, 750 samples @ 50 Hz over 15 s (`t = 0.00–14.98 s`, uniform `dt = 0.02 s`); artifacts: `a1_v2_sim2sim_15s.mp4` + `sim2sim_telemetry.csv`.
  - **Velocity tracking (`cmd_vx = 0.8 m/s`)**, steady-state window `t >= 1.0 s` (700 samples): `mean_vx = 0.692 m/s`, **`RMSE = 0.132 m/s`**, `std = 0.075 m/s`. Over all 750 samples the same metrics are `0.678 m/s` / `0.163 m/s` — the difference comes entirely from the 0–0.5 s startup transient, where `vx_gt` briefly dips to `-0.160 m/s` while the robot settles from its initial pose.
  - **Blind estimator**: `est_mae = 0.045 m/s` on the same `t >= 1.0 s` window (`0.046 m/s` over all 750 samples); ONNX $\hat{v}_t$ vs MuJoCo ground truth, includes both push transients.
  - **Post-push recovery (`8.5–15.0 s`)**: `mean_vx = 0.695 m/s`, `min_vx = 0.450 m/s`, **zero negative-velocity samples**, `mean_base_z = 0.204 m`, `min_base_z = 0.173 m` — well above the `0.13 m` fall threshold; no stall.
  - Inference latency: **`p50 = 41.1 μs` (0.041 ms)**, **`p99 = 110.6 μs` (0.111 ms)**, max `196.9 μs` — **4.5× margin** against the `< 0.50 ms` real-time gate.

### 3.1 Upgraded Phase 3 Validation: ONNX Parity, Real Positive-Work Telemetry, Cross-Engine Terrain Sim2Sim

- **3-way numerical parity (1,000 samples, opset 17)**: `JAX <-> ORT` max action / velocity-estimate error `4.05e-6 / 7.15e-7`; `PyTorch <-> ORT` `3.70e-6 / 1.01e-6` (gate `< 1e-5`, pass). The C++ runner now reports real `pos_power_w` (mechanical positive work) instead of the placeholder `0`.
- **C++17 Sim2Sim on CPU MuJoCo** (15 ms delay, 50 Hz ONNX policy + 500 Hz explicit PD). Flat numbers are quoted on the `t >= 1.0 s` steady-state window; latency percentiles are over the full run:

| Scenario | Run 2 (`v2_p2_family_replay_30m`) | Run 3 (`v2_p2_upright_trot_40m`) |
| :--- | :--- | :--- |
| **Flat, 15 s (`cmd_vx=0.8`, ±1.0 m/s pushes)** | `final_x=8.77 m`, `min_z=0.174 m`, `RMSE=0.126`, `est_mae=0.041`, `75.4 W`, `p50=45.4 µs / p99=96.5 µs` | `final_x=8.38 m`, `mean_z=0.212 m`, `min_z=0.179 m`, `RMSE=0.157`, `est_mae=0.047`, **`67.1 W`**, `p50=45.7 µs / p99=63.0 µs` |
| **`slope:5` (13.3° up/down, 12 s, `cmd_vx=0.65`)** | **Full climb and descent**: `final_x=7.01 m`, `max_z=0.800 m`, `min_z=0.180 m`, `RMSE=0.099`, `69.5 W` | Tops out, then touches down on the descent: `final_x=5.28 m`, `max_z=0.807 m`, `min_z=0.048 m` |
| **`stair:5` (6 × 8.0 cm up/down, 12 s, `cmd_vx=0.65`)** | Honest failure boundary: stalls at the first riser (`final_x=0.94 m`, `max_z=0.280 m`) | **Full climb and descent: `final_x=5.64 m`, `max_z=0.744 m`, `min_z=0.181 m`, `mean_vx=0.490 m/s`, `73.4 W`, `p50=47.3 µs / p99=81.4 µs`** |

- **Stance-height kinematic bound**: thigh `0.20 m` + calf `0.20 m`; with `DEFAULT_DOF_POS = (0.0, 0.9, -1.8) × 4` the rigid-body height is only `0.40 cos(0.9) = 0.249 m`. The `Kp = 30` gravity sag (~3–4 cm) puts static equilibrium at `0.21–0.22 m`, which matches Run 3's measured `mean_z = 0.212 m` exactly.
- **Future work**: raising the natural stance to `0.28 m` while removing the `slope:5` / `stair:5` trade-off needs a symmetric tall pose `(0.0, 0.72, -1.44) × 4` (rigid `0.321 m`, loaded ~`0.28 m`), a spawn height of `0.34 m` in `env_a1.py` / `xml_builder.py` / `deploy_cpp/src/main.cpp`, and training from scratch with a gentler height weight (e.g. `base_height = -8.0`).

## 4. Media & Artifacts

- `docs/media/fig1_algo_ood_coldstart.png`: Phase 1 4-algorithm OOD RMSE + cold-start curves (3-seed mean ± std)
- `docs/media/fig2_terrain_curriculum_heatmap.png`: Phase 2 30-lane blind terrain heatmap — **generated from `v2_p2_stairboost_30m`** (30M continuation run, 32 episodes/lane, 12 s horizon, 6.24 m success threshold), *not* from the 100M run whose high-level curriculum caused low-level forgetting (see §2)
- `docs/media/fig3_sim2sim_vel_push_tracking.png`: Phase 3 C++17 Sim2Sim $\hat{v}_t$ vs $v_t^{\text{gt}}$ under ±1.0 m/s pushes + inference latency histogram — from `v2_p2_stairboost_30m` on the flat deploy scene
- `docs/media/a1_v2_sim2sim_15s.mp4`: 15 s @ 50 fps CPU MuJoCo Sim2Sim demo (HUD: ONNX `p50/p99`, 15 ms delay, $\hat{v}_t$ vs $v_t^{\text{gt}}$, push markers) — from `v2_p2_stairboost_30m` on the flat 62-geom deployment scene; replaces the earlier 30 s clip recorded against the wall-colliding `terrain="curriculum"` target XML
- `docs/media/a1_v2_sim2sim_15s_replay.mp4`: 15 s same-source replay of the Run 2 flat trajectory — the exact C++ `--traj-csv` qpos is re-simulated and rendered, not an independent rollout
- `docs/media/a1_v2_sim2sim_slope_l5.mp4`: Run 2 `slope:5` (13.3°) full 7.01 m climb-and-descent, 12 s replay
- `docs/media/a1_v2_upright_stair_l5.mp4`: Run 3 `stair:5` (6 × 8.0 cm) full 5.64 m climb-and-descent, 12 s replay
