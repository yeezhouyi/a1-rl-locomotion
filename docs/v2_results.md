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

## 4. Media & Artifacts

- `docs/media/fig1_algo_ood_coldstart.png`: Phase 1 4-algorithm OOD RMSE + cold-start curves (3-seed mean ± std)
- `docs/media/fig2_terrain_curriculum_heatmap.png`: Phase 2 30-lane blind terrain heatmap — **generated from `v2_p2_stairboost_30m`** (30M continuation run, 32 episodes/lane, 12 s horizon, 6.24 m success threshold), *not* from the 100M run whose high-level curriculum caused low-level forgetting (see §2)
- `docs/media/fig3_sim2sim_vel_push_tracking.png`: Phase 3 C++17 Sim2Sim $\hat{v}_t$ vs $v_t^{\text{gt}}$ under ±1.0 m/s pushes + inference latency histogram — from `v2_p2_stairboost_30m` on the flat deploy scene
- `docs/media/a1_v2_sim2sim_15s.mp4`: 15 s @ 50 fps CPU MuJoCo Sim2Sim demo (HUD: ONNX `p50/p99`, 15 ms delay, $\hat{v}_t$ vs $v_t^{\text{gt}}$, push markers) — from `v2_p2_stairboost_30m` on the flat 62-geom deployment scene; replaces the earlier 30 s clip recorded against the wall-colliding `terrain="curriculum"` target XML
