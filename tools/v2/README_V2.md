# Unitree A1 Locomotion V2 — Industrial Upgrade Runbook

End-to-end pipeline upgrading `a1-rl-locomotion` along three axes:
1. **Phase 1 (Algorithmic)**: Single-stage Asymmetric AC + DreamWaQ-lite explicit velocity & beta-VAE latent estimator (`asym_est`) benchmarked head-to-head against `dr_ppo`, `rma_teacher`+`rma_student`, and `oracle` on identical MJX/Warp physics.
2. **Phase 2 (Physical)**: 10-level static box-geom terrain curriculum (`stairs 3->12 cm`, `slopes 5->20 deg`, `discrete +/-2->6 cm`, `margin="0"` for Warp MULTICCD) + full DR + random pushes + blind-walking rewards.
3. **Phase 3 (Engineering)**: Flax `.npz` -> PyTorch mirror -> ONNX (`opset 17`, `<1e-5` parity) -> zero-allocation C++17 async dual-frequency (`50 Hz` ONNX + `500 Hz` explicit PD + `10-20 ms` delay queue) Sim2Sim in CPU MuJoCo.
4. **Phase 4 (Evaluation)**: Multi-dimensional metrics (`CoT`, `RMSE`, `cold-start 0-1.0 s`, `v_hat MAE`, `p50/p99 latency`) and 3 publication figures.

## Quickstart Commands (WSL `.venv-gpu`)

```bash
# Step 0: Measure Warp explicit-PD motor throughput (decide sim_dt=0.004 vs 0.002)
python tools/v2/throughput_probe.py --envs 1024 --ctrl-steps 200 --sim-dt 0.004 --impl warp --actuator motor
python tools/v2/throughput_probe.py --envs 1024 --ctrl-steps 200 --sim-dt 0.002 --impl warp --actuator motor

# Phase 1: Smoke test -> 4-way comparative benchmark (3 seeds x {dr_ppo, oracle, rma, asym_est})
python -m tools.v2.train_v2 --algo asym_est --envs 1024 --steps 30000000 --sim-dt 0.004 --seed 0 --out outputs/v2_p1_asym_s0
python -m tools.v2.train_v2 --algo dr_ppo   --envs 1024 --steps 30000000 --sim-dt 0.004 --seed 0 --out outputs/v2_p1_dr_s0
python -m tools.v2.train_v2 --algo oracle   --envs 1024 --steps 30000000 --sim-dt 0.004 --seed 0 --out outputs/v2_p1_oracle_s0
python -m tools.v2.train_v2 --algo rma_teacher --envs 1024 --steps 20000000 --sim-dt 0.004 --seed 0 --out outputs/v2_p1_rma_t_s0
python -m tools.v2.train_v2 --algo rma_student --teacher-ckpt outputs/v2_p1_rma_t_s0/latest.npz --envs 1024 --steps 10000000 --sim-dt 0.004 --seed 0 --out outputs/v2_p1_rma_s_s0

# OOD + Cold-start + Velocity MAE evaluation
python -m tools.v2.eval_v2 --run-dir outputs/v2_p1_asym_s0 --episodes 64

# Phase 2: 10-Level Box-Geom Terrain Curriculum
python -m tools.v2.train_v2 --algo asym_est --terrain curriculum --envs 1024 --steps 50000000 --sim-dt 0.004 --seed 0 --out outputs/v2_p2_curr_s0

# Phase 3: Export ONNX (<1e-5 parity) & run C++17 500Hz PD / 50Hz ONNX Sim2Sim
python tools/v2/export_onnx.py --run-dir outputs/v2_p2_curr_s0 --out deploy_cpp/models/a1_policy.onnx
cmake -S deploy_cpp -B deploy_cpp/build -DMUJOCO_DIR=$HOME/sdk/mujoco-3.15.0 -DONNXRUNTIME_DIR=$HOME/sdk/onnxruntime
cmake --build deploy_cpp/build -j
./deploy_cpp/build/a1_sim2sim --xml deploy_cpp/models/a1_sim2sim.xml --onnx deploy_cpp/models/a1_policy.onnx \
    --config deploy_cpp/models/policy_config.yaml --delay-ms 15 --push-mps 1.0 --csv deploy_cpp/sim2sim_telemetry.csv

# Phase 4: Generate 3 core figures
python tools/v2/plot_v2_benchmark.py --eval-glob "outputs/v2_p1_*/eval_ood.json" \
    --sim2sim-csv deploy_cpp/sim2sim_telemetry.csv --out-dir outputs/v2_figures
```
