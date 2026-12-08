"""Phase 4: Generate the 3 publication-grade V2 benchmark figures.

1. fig1_algo_ood_coldstart.png:
   Groups multi-seed eval_ood.json files by `algo` (mean +/- std across seeds).
   Left panel:  OOD Linear Velocity RMSE (m/s, lower is better) across 5 scenarios
                (replaces saturated 100% survival bars with true discriminative RMSE).
   Right panel: 0..1.0 s Cold-Start Velocity Tracking Error (mean +/- std shaded band).
2. fig2_terrain_curriculum_heatmap.png:
   10-level x 3-terrain-family blind traversal success rate heatmap.
3. fig3_sim2sim_vel_push_tracking.png:
   CPU MuJoCo C++17 ONNX Sim2Sim velocity estimate v_hat vs ground truth v_gt
   under lateral pushes + inference latency histogram.
"""
import argparse
from collections import defaultdict
import csv
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ALGO_ORDER = ("oracle", "rma_student", "asym_est", "dr_ppo", "rma_teacher")
ALGO_LABELS = {
    "oracle": "Oracle (Privileged Upper Bound)",
    "rma_student": "Two-Stage RMA",
    "asym_est": "Single-Stage Asym+Est (V2)",
    "dr_ppo": "DR-PPO (No History)",
    "rma_teacher": "RMA Teacher",
}
ALGO_COLORS = {
    "oracle": "#2b6cb0",
    "rma_student": "#dd6b20",
    "asym_est": "#2f855a",
    "dr_ppo": "#718096",
    "rma_teacher": "#805ad5",
}


def plot_fig1_ood_coldstart(eval_files, out_path: Path):
    if not eval_files:
        return
    grouped = defaultdict(list)
    for fpath in eval_files:
        data = json.loads(Path(fpath).read_text(encoding="utf-8"))
        algo = data.get("algo", Path(fpath).parent.name)
        grouped[algo].append(data)

    algos = [a for a in ALGO_ORDER if a in grouped] + [a for a in sorted(grouped) if a not in ALGO_ORDER]
    scenarios = ["nominal", "slippery_0.25", "high_fric_1.25", "heavy_payload", "push_1.0ms"]
    sc_labels = ["Nominal", "Slippery\n(mu=0.25)", "High Fric\n(mu=1.25)", "Payload\n(+1.5 kg)", "Push\n(1.0 m/s)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    x = np.arange(len(scenarios))
    width = 0.80 / max(len(algos), 1)

    for idx, algo in enumerate(algos):
        runs = grouped[algo]
        label = f"{ALGO_LABELS.get(algo, algo)} (n={len(runs)})"
        color = ALGO_COLORS.get(algo, None)

        means, stds = [], []
        for s in scenarios:
            vals = [r["scenarios"][s]["lin_vel_rmse_mps"] for r in runs if s in r["scenarios"]]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))

        offset = (idx - (len(algos) - 1) / 2.0) * width
        ax1.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=3,
            color=color,
            alpha=0.9,
            label=label,
        )

        # Right panel: slippery mu=0.25 cold-start curve (mean +/- std across seeds)
        curves = np.array(
            [r["scenarios"]["slippery_0.25"]["cold_start_curve_50steps"] for r in runs],
            dtype=np.float32,
        )
        t = np.arange(curves.shape[1]) * 0.02
        c_mean = curves.mean(axis=0)
        c_std = curves.std(axis=0)
        ax2.plot(t, c_mean, linewidth=2.0, color=color, label=label)
        if len(runs) > 1:
            ax2.fill_between(t, c_mean - c_std, c_mean + c_std, color=color, alpha=0.15)

    ax1.set_xticks(x)
    ax1.set_xticklabels(sc_labels, fontsize=9)
    ax1.set_ylabel("Linear Velocity RMSE (m/s, lower is better)")
    ax1.set_title("OOD Velocity Tracking RMSE (Mean +/- Std across Seeds)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left")

    ax2.axhline(0.15, color="black", linestyle=":", linewidth=1.0, alpha=0.6, label="0.15 m/s threshold")
    ax2.set_xlabel("Time since cold start (s)")
    ax2.set_ylabel("Linear Vel Tracking Error (m/s)")
    ax2.set_title("Cold-Start Adaptation (0 - 1.0 s, Slippery mu=0.25)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_terrain_heatmap(terrain_json: Path, out_path: Path):
    if not terrain_json.exists():
        return
    data = json.loads(terrain_json.read_text(encoding="utf-8"))
    mat = np.asarray(data["success_matrix"], dtype=np.float32) * 100.0
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    im = ax.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Stairs (3->12 cm)", "Slopes (5->20 deg)", "Discrete (2->6 cm)"])
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"L{i+1}" for i in range(10)])
    ax.set_title("10-Level Blind Terrain Curriculum Success Rate (%)")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax.text(c, r, f"{mat[r, c]:.0f}%", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="Success Rate (%)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_sim2sim(csv_path: Path, out_path: Path):
    if not csv_path.exists():
        return
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    t = np.array([float(r["t"]) for r in rows])
    vx_gt = np.array([float(r["vx_gt"]) for r in rows])
    vx_est = np.array([float(r["vx_est"]) for r in rows])
    vy_gt = np.array([float(r["vy_gt"]) for r in rows])
    vy_est = np.array([float(r["vy_est"]) for r in rows])
    lat_us = np.array([float(r["latency_us"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), dpi=200, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(t, vx_gt, label="vx ground truth", linewidth=1.8)
    ax1.plot(t, vx_est, "--", label="vx estimator (ONNX)", linewidth=1.5)
    ax1.plot(t, vy_gt, label="vy ground truth (push)", linewidth=1.5, alpha=0.85)
    ax1.plot(t, vy_est, "--", label="vy estimator (ONNX)", linewidth=1.3, alpha=0.85)
    ax1.set_ylabel("Body Linear Velocity (m/s)")
    ax1.set_xlabel("Time (s)")
    ax1.set_title("CPU MuJoCo C++17 Sim2Sim: Velocity Estimator vs Ground Truth under Pushes")
    ax1.grid(alpha=0.3)
    ax1.legend(ncol=2, fontsize=8)

    p50 = np.percentile(lat_us, 50)
    p99 = np.percentile(lat_us, 99)
    ax2.hist(lat_us, bins=40, color="#2b6cb0", alpha=0.85)
    ax2.axvline(p50, color="orange", linestyle="--", label=f"p50 = {p50:.1f} us")
    ax2.axvline(p99, color="red", linestyle="--", label=f"p99 = {p99:.1f} us")
    ax2.set_xlabel("ONNX Inference Latency (microseconds)")
    ax2.set_ylabel("Count")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-glob", default="")
    ap.add_argument("--terrain-json", default="")
    ap.add_argument("--sim2sim-csv", default="")
    ap.add_argument("--out-dir", default="outputs/v2_figures")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_glob:
        plot_fig1_ood_coldstart(sorted(glob.glob(args.eval_glob)), out_dir / "fig1_algo_ood_coldstart.png")
    if args.terrain_json:
        plot_fig2_terrain_heatmap(Path(args.terrain_json), out_dir / "fig2_terrain_curriculum_heatmap.png")
    if args.sim2sim_csv:
        plot_fig3_sim2sim(Path(args.sim2sim_csv), out_dir / "fig3_sim2sim_vel_push_tracking.png")
    print(f"Saved available figures to {out_dir}")


if __name__ == "__main__":
    main()
