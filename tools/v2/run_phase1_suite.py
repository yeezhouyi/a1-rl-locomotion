"""One-command Phase 1 4-way x 3-seed comparative benchmark runner + summary table.

Runs DR-PPO, Oracle, Two-Stage RMA (20M teacher + 10M student = 30M total budget),
and Single-Stage Asym+Est (30M) across seeds {0, 1, 2}, evaluates each on all 5
OOD scenarios, and writes a mean +/- std summary JSON.

Usage:
  python -m tools.v2.run_phase1_suite --out-root outputs/v2_phase1_suite --seeds 0 1 2
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def run_cmd(cmd):
    print("[SUITE]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs/v2_phase1_suite")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--episodes", type=int, default=64)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    eval_records = {algo: [] for algo in ("dr_ppo", "oracle", "rma_student", "asym_est")}

    for seed in args.seeds:
        for algo in ("dr_ppo", "oracle", "asym_est"):
            run_dir = out_root / f"{algo}_s{seed}"
            if not (run_dir / "latest.npz").exists():
                run_cmd([
                    py, "-m", "tools.v2.train_v2",
                    "--algo", algo, "--envs", str(args.envs),
                    "--steps", str(args.steps), "--sim-dt", "0.002",
                    "--seed", str(seed), "--out", str(run_dir),
                ])
            eval_json = run_dir / "eval_ood.json"
            if not eval_json.exists():
                run_cmd([py, "-m", "tools.v2.eval_v2", "--run-dir", str(run_dir), "--episodes", str(args.episodes)])
            eval_records[algo].append(json.loads(eval_json.read_text(encoding="utf-8")))

        # Two-stage RMA with identical total interaction budget (2/3 teacher + 1/3 student)
        t_steps = int(args.steps * 2 // 3)
        s_steps = args.steps - t_steps
        t_dir = out_root / f"rma_teacher_s{seed}"
        s_dir = out_root / f"rma_student_s{seed}"
        if not (t_dir / "latest.npz").exists():
            run_cmd([
                py, "-m", "tools.v2.train_v2",
                "--algo", "rma_teacher", "--envs", str(args.envs),
                "--steps", str(t_steps), "--sim-dt", "0.002",
                "--seed", str(seed), "--out", str(t_dir),
            ])
        if not (s_dir / "latest.npz").exists():
            run_cmd([
                py, "-m", "tools.v2.train_v2",
                "--algo", "rma_student", "--teacher-ckpt", str(t_dir / "latest.npz"),
                "--envs", str(args.envs), "--steps", str(s_steps), "--sim-dt", "0.002",
                "--seed", str(seed), "--out", str(s_dir),
            ])
        s_eval = s_dir / "eval_ood.json"
        if not s_eval.exists():
            run_cmd([py, "-m", "tools.v2.eval_v2", "--run-dir", str(s_dir), "--episodes", str(args.episodes)])
        eval_records["rma_student"].append(json.loads(s_eval.read_text(encoding="utf-8")))

    # Aggregate mean +/- std across seeds
    summary = {}
    for algo, recs in eval_records.items():
        summary[algo] = {}
        scenarios = recs[0]["scenarios"].keys()
        for sc in scenarios:
            summary[algo][sc] = {}
            for key in ("survival_rate", "lin_vel_rmse_mps", "yaw_rmse_radps",
                        "cot", "mean_action_delta", "cold_start_convergence_s", "vel_est_mae_mps"):
                vals = [r["scenarios"][sc][key] for r in recs if r["scenarios"][sc][key] is not None]
                if vals:
                    summary[algo][sc][key] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                    }

    summary_path = out_root / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SUITE] Done -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
