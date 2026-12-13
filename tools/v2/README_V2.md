# Unitree A1 Locomotion V2 / V2.1 — Industrial Upgrade Runbook

End-to-end pipeline upgrading `a1-rl-locomotion` along four axes:
1. **Phase 1 (Algorithmic)**: Single-stage Asymmetric AC + DreamWaQ explicit velocity & beta-VAE latent estimator (`asym_est`) benchmarked head-to-head against `dr_ppo`, `rma_teacher`+`rma_student`, and `oracle` on identical MJX/Warp physics (`sim_dt=0.002`, 500 Hz explicit PD `Kp=30.0, Kd=0.8`).
2. **Phase 2 (Physical — V2.1 Unified Single Model)**: 10-level static box-geom terrain curriculum (`stairs 3->12 cm`, `slopes 5->20 deg`, `discrete +/-2->6 cm`, `margin="0"` for Warp MULTICCD) trained from scratch with `--v21-unified` (upright stance `(0, 0.72, -1.44)`, `spawn_z=0.34`, per-joint scale `(0.30, 0.70, 0.75)`, `H=10` history, training-only DreamWaQ contact & 45D height-scan decoder, 8 non-foot knee/shin contact sensors + `calf_fold` natural-gait guard, 4-quadrant torque-speed envelope, and Warp `warn_overflow=0`).
3. **Phase 3 (Engineering)**: Flax `.npz` -> PyTorch mirror -> self-contained single-file ONNX (`opset 17`, `<1e-5` parity) -> zero-allocation C++17 async dual-frequency (`50 Hz` ONNX + `500 Hz` explicit PD + `15 ms` delay queue) Sim2Sim in CPU MuJoCo, including the 42 s `composite_demo` one-shot course.
4. **Phase 4 (Evaluation)**: Multi-dimensional 3-seed metrics (`30-lane blind terrain`, `5-scenario OOD`, `CoT`, `RMSE`, `cold-start 0-1.0 s`, `v_hat MAE`, `p50/p99 latency`) and publication figures.

## Quickstart Commands (WSL `.venv-gpu` or Colab L4/T4)

```bash
# Step 0: Install V2/V2.1 GPU dependencies and fetch SHA256-verified Unitree A1 assets
pip install -r requirements-v2.txt
python tools/fetch_assets.py

# V2.1 Unified All-Terrain From-Scratch Training (70M steps, ~18.7 min on Colab L4 @ ~65k sps)
# Run with --seed 0 / 1 / 2 to reproduce the 3-seed benchmark.
XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python -m tools.v2.train_v2 \
    --algo asym_est --terrain curriculum --v21-unified \
    --envs 1024 --steps 70000000 --sim-dt 0.002 \
    --solver-iterations 12 --ls-iterations 20 --seed 0 --start-level 0 \
    --out outputs/v21_gait_70m_s0

# V2.1 Evaluation: 30-lane blind terrain (32 ep/lane) + 5-scenario flat OOD (64 ep/scenario)
python -m tools.v2.eval_terrain_v2 --run-dir outputs/v21_gait_70m_s0 --episodes-per-lane 32 --cmd-vx 0.65
python -m tools.v2.eval_v2 --run-dir outputs/v21_gait_70m_s0 --episodes 64 --out outputs/v21_gait_70m_s0/eval_ood.json

# Phase 3: Export self-contained single-file ONNX (<1e-5 parity) + all 5 Sim2Sim XMLs
python -m tools.v2.export_onnx \
    --run-dir outputs/v21_gait_70m_s0 \
    --out deploy_cpp/models/a1_policy.onnx \
    --extra-terrain slope:5,stair:5,discrete:5,composite

# Build & test C++17 zero-allocation Sim2Sim (MuJoCo 3.15.0 + ONNX Runtime 1.20.1)
cmake -S deploy_cpp -B deploy_cpp/build \
    -DMUJOCO_DIR=$HOME/sdk/mujoco-3.15.0 \
    -DONNXRUNTIME_DIR=$HOME/sdk/onnxruntime-linux-x64-1.20.1
cmake --build deploy_cpp/build -j
ctest --test-dir deploy_cpp/build --output-on-failure

# Run 42 s composite_demo one-shot course (flat+push -> 15 deg slope -> +/-5 cm blocks -> 8.5 cm stairs -> yaw turn -> stop)
./deploy_cpp/build/a1_sim2sim \
    --xml deploy_cpp/models/a1_sim2sim_composite.xml \
    --onnx deploy_cpp/models/a1_policy.onnx \
    --config deploy_cpp/models/policy_config.yaml \
    --cmd-schedule composite_demo --duration-s 42 --cmd-vx 0.75 --push-mps 1.0 --delay-ms 15 \
    --traj-csv outputs/composite_traj.csv --csv outputs/composite_tel.csv

# Render same-source replay video & generate benchmark figures
python -m tools.v2.render_sim2sim_video \
    --xml deploy_cpp/models/a1_sim2sim_composite.xml \
    --replay-traj outputs/composite_traj.csv \
    --out outputs/a1_v21_composite_oneshot.mp4 --duration-s 42
python -m tools.v2.plot_v2_benchmark \
    --terrain-json outputs/v21_gait_70m_s0/terrain_eval.json \
    --sim2sim-csv outputs/flat_tel.csv \
    --out-dir outputs/v2_figures
```

## Phase 1 Baseline Comparison Commands (Flat 4-Algorithm Benchmark)

```bash
python -m tools.v2.train_v2 --algo asym_est    --envs 1024 --steps 30000000 --sim-dt 0.002 --seed 0 --out outputs/v2_p1_asym_s0
python -m tools.v2.train_v2 --algo dr_ppo      --envs 1024 --steps 30000000 --sim-dt 0.002 --seed 0 --out outputs/v2_p1_dr_s0
python -m tools.v2.train_v2 --algo oracle      --envs 1024 --steps 30000000 --sim-dt 0.002 --seed 0 --out outputs/v2_p1_oracle_s0
python -m tools.v2.train_v2 --algo rma_teacher --envs 1024 --steps 20000000 --sim-dt 0.002 --seed 0 --out outputs/v2_p1_rma_t_s0
python -m tools.v2.train_v2 --algo rma_student --teacher-ckpt outputs/v2_p1_rma_t_s0/latest.npz --envs 1024 --steps 10000000 --sim-dt 0.002 --seed 0 --out outputs/v2_p1_rma_s_s0
```
