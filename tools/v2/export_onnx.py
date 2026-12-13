"""Phase 3: Export Flax/JAX V2/V2.1 .npz -> PyTorch mirror -> ONNX (opset 17)
+ paired policy_config.yaml + paired a1_sim2sim.xml (+ mesh assets) for deploy_cpp.

Verifies 3-way numerical parity (JAX/Flax <-> PyTorch <-> ONNX Runtime < 1e-5)
across 1,000 random observations with full IEEE FP32 precision in JAX.
"""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import yaml

from tools.v2.config import DEFAULT_DOF_POS
from tools.v2.xml_builder import write_sim2sim_xml_bundle

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "assets" / "unitree_a1"


def build_torch_policy(npz_path: Path, pcfg: dict):
    import torch
    from torch import nn

    raw = np.load(npz_path, allow_pickle=False)
    algo = pcfg["algo"]
    obs_dim = int(pcfg["obs_dim"])
    hist_len = int(pcfg["history_len"])

    obs_mean = torch.tensor(raw["obs_stats/mean"], dtype=torch.float32)
    obs_std = torch.sqrt(torch.tensor(raw["obs_stats/var"], dtype=torch.float32) + 1e-6)

    def load_linear(prefix: str) -> nn.Linear:
        w = raw[f"params/{prefix}/kernel"]
        b = raw[f"params/{prefix}/bias"]
        layer = nn.Linear(w.shape[0], w.shape[1])
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(w.T, dtype=torch.float32))
            layer.bias.copy_(torch.tensor(b, dtype=torch.float32))
        return layer

    class A1V2OnnxPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.algo = algo
            self.obs_dim = obs_dim
            self.hist_len = hist_len
            self.register_buffer("obs_mean", obs_mean)
            self.register_buffer("obs_std", obs_std)

            if algo == "asym_est":
                self.enc_fc0 = load_linear("params/enc_fc0")
                self.enc_fc1 = load_linear("params/enc_fc1")
                self.enc_vel = load_linear("params/enc_vel")
                self.enc_z_mu = load_linear("params/enc_z_mu")
            elif algo == "rma_student":
                self.adp_0 = load_linear("params/adapter/Dense_0")
                self.adp_1 = load_linear("params/adapter/Dense_1")
                self.adp_2 = load_linear("params/adapter/Dense_2")

            self.act_0 = load_linear("params/actor/Dense_0")
            self.act_1 = load_linear("params/actor/Dense_1")
            self.act_2 = load_linear("params/actor/Dense_2")
            self.act_3 = load_linear("params/actor/Dense_3")
            self.elu = nn.ELU()

        def forward(self, obs_hist_raw: torch.Tensor):
            b = obs_hist_raw.shape[0]
            h_frames = obs_hist_raw.view(b, self.hist_len, self.obs_dim)
            h_norm = torch.clamp((h_frames - self.obs_mean) / self.obs_std, -10.0, 10.0)
            o_t = h_norm[:, -1, :]
            h_flat = h_norm.reshape(b, self.hist_len * self.obs_dim)

            if self.algo == "asym_est":
                h = self.elu(self.enc_fc0(h_flat))
                h = self.elu(self.enc_fc1(h))
                v_hat = self.enc_vel(h)
                z_mu = self.enc_z_mu(h)
                actor_in = torch.cat([o_t, v_hat, z_mu], dim=-1)
            elif self.algo == "rma_student":
                z_hat = self.adp_2(self.elu(self.adp_1(self.elu(self.adp_0(h_flat)))))
                v_hat = torch.zeros((b, 3), dtype=obs_hist_raw.dtype, device=obs_hist_raw.device)
                actor_in = torch.cat([o_t, z_hat], dim=-1)
            elif self.algo == "dr_ppo":
                v_hat = torch.zeros((b, 3), dtype=obs_hist_raw.dtype, device=obs_hist_raw.device)
                actor_in = o_t
            else:
                raise ValueError(f"ONNX export is for blind policies, got {self.algo}")

            x = self.elu(self.act_0(actor_in))
            x = self.elu(self.act_1(x))
            x = self.elu(self.act_2(x))
            action = torch.clamp(self.act_3(x), -1.0, 1.0)
            return action, v_hat

    return A1V2OnnxPolicy().eval()


def run_jax_reference(npz_path: Path, pcfg: dict, test_x: np.ndarray):
    """Run original Flax/JAX forward pass with highest (IEEE FP32) matmul precision."""
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jp
    from tools.v2.networks import GaussianActorCritic, RMAStudentAdapter, load_checkpoint_npz, normalize_obs

    params, obs_stats, _ = load_checkpoint_npz(npz_path)
    algo = pcfg["algo"]
    obs_dim = int(pcfg["obs_dim"])
    hist_len = int(pcfg["history_len"])
    latent_dim = int(pcfg["latent_dim"])
    has_terrain_dec = bool(pcfg.get("terrain_decoder", False)) or ("dec_terrain_fc0" in params.get("params", {}))

    h_frames = jp.asarray(test_x).reshape(-1, hist_len, obs_dim)
    h_norm = normalize_obs(h_frames, obs_stats)
    o_t = h_norm[:, -1, :]
    h_flat = h_norm.reshape(-1, hist_len * obs_dim)
    dummy_priv = jp.zeros((test_x.shape[0], 108), dtype=jp.float32)

    if algo == "rma_student":
        adapter = RMAStudentAdapter(latent_dim=latent_dim)
        z_hat = adapter.apply({"params": {"adapter": params["params"]["adapter"]}}, h_flat)
        x = jp.concatenate([o_t, z_hat], axis=-1)
        for layer_name in ("Dense_0", "Dense_1", "Dense_2"):
            w = params["params"]["actor"][layer_name]["kernel"]
            b = params["params"]["actor"][layer_name]["bias"]
            x = jax.nn.elu(x @ w + b)
        act = jp.clip(x @ params["params"]["actor"]["Dense_3"]["kernel"] + params["params"]["actor"]["Dense_3"]["bias"], -1.0, 1.0)
        vel = jp.zeros((test_x.shape[0], 3), dtype=jp.float32)
        return np.asarray(act), np.asarray(vel)

    model = GaussianActorCritic(
        algo=algo,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        terrain_decoder=has_terrain_dec,
    )
    out = model.apply(params, o_t, h_flat, dummy_priv, jax.random.PRNGKey(0), deterministic=True)
    act = jp.clip(out["mean"], -1.0, 1.0)
    vel = out.get("v_hat", jp.zeros((test_x.shape[0], 3), dtype=jp.float32))
    return np.asarray(act), np.asarray(vel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="deploy_cpp/models/a1_policy.onnx")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument(
        "--extra-terrain",
        default="",
        help="Optional comma-separated Sim2Sim XMLs, e.g. slope:5,stair:5,discrete:5,composite",
    )
    args = ap.parse_args()

    import onnxruntime as ort
    import torch

    run_dir = Path(args.run_dir)
    pcfg = yaml.safe_load((run_dir / "policy_config.yaml").read_text(encoding="utf-8"))
    npz_path = run_dir / "latest.npz"
    out_onnx = Path(args.out)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    model = build_torch_policy(npz_path, pcfg)
    flat_dim = int(pcfg["history_flat_dim"])
    dummy = torch.zeros((1, flat_dim), dtype=torch.float32)

    export_kwargs = dict(
        opset_version=17,
        input_names=["obs_hist"],
        output_names=["action", "vel_est"],
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy,), str(out_onnx), **export_kwargs)

    (out_onnx.parent / "policy_config.yaml").write_text(
        (run_dir / "policy_config.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    default_dof_pos = tuple(float(v) for v in pcfg.get("default_dof_pos", DEFAULT_DOF_POS))
    spawn_z = float(pcfg.get("spawn_z", 0.28))

    xml_out = write_sim2sim_xml_bundle(
        DEFAULT_ASSETS,
        out_onnx.parent,
        sim_dt=float(pcfg.get("sim_dt", 0.002)),
        terrain="flat",
        iterations=100,
        filename="a1_sim2sim.xml",
        default_dof_pos=default_dof_pos,
        spawn_z=spawn_z,
    )
    extra_xmls = []
    if args.extra_terrain:
        for spec in (s.strip() for s in args.extra_terrain.split(",") if s.strip()):
            safe_tag = spec.replace(":", "_l")
            extra_path = write_sim2sim_xml_bundle(
                DEFAULT_ASSETS,
                out_onnx.parent,
                sim_dt=float(pcfg.get("sim_dt", 0.002)),
                terrain=spec,
                iterations=100,
                filename=f"a1_sim2sim_{safe_tag}.xml",
                default_dof_pos=default_dof_pos,
                spawn_z=spawn_z,
            )
            extra_xmls.append(str(extra_path))

    rng = np.random.default_rng(2026)
    test_x = rng.normal(0.0, 0.5, size=(args.samples, flat_dim)).astype(np.float32)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    pt_acts, pt_vels, ort_acts, ort_vels = [], [], [], []
    with torch.inference_mode():
        for i in range(args.samples):
            xi = test_x[i : i + 1]
            pa, pv = model(torch.from_numpy(xi))
            oa, ov = sess.run(None, {"obs_hist": xi})
            pt_acts.append(pa.numpy())
            pt_vels.append(pv.numpy())
            ort_acts.append(oa)
            ort_vels.append(ov)

    pt_act_arr = np.concatenate(pt_acts, axis=0)
    pt_vel_arr = np.concatenate(pt_vels, axis=0)
    ort_act_arr = np.concatenate(ort_acts, axis=0)
    ort_vel_arr = np.concatenate(ort_vels, axis=0)

    pt_ort_act = float(np.max(np.abs(pt_act_arr - ort_act_arr)))
    pt_ort_vel = float(np.max(np.abs(pt_vel_arr - ort_vel_arr)))

    jax_ort_act = None
    jax_ort_vel = None
    try:
        jax_act_arr, jax_vel_arr = run_jax_reference(npz_path, pcfg, test_x)
        jax_ort_act = float(np.max(np.abs(jax_act_arr - ort_act_arr)))
        jax_ort_vel = float(np.max(np.abs(jax_vel_arr - ort_vel_arr)))
    except ImportError:
        pass

    passed = (pt_ort_act < 1e-5 and pt_ort_vel < 1e-5) and (
        jax_ort_act is None or (jax_ort_act < 1e-5 and jax_ort_vel < 1e-5)
    )

    report = {
        "onnx_path": str(out_onnx),
        "xml_path": str(xml_out),
        "extra_xmls": extra_xmls,
        "algo": pcfg["algo"],
        "sim_dt": float(pcfg.get("sim_dt", 0.002)),
        "samples": args.samples,
        "pt_vs_ort_max_act_err": pt_ort_act,
        "pt_vs_ort_max_vel_err": pt_ort_vel,
        "jax_vs_ort_max_act_err": jax_ort_act,
        "jax_vs_ort_max_vel_err": jax_ort_vel,
        "passed_1e5": bool(passed),
    }
    print(json.dumps(report, indent=2))
    if not passed:
        raise RuntimeError(f"ONNX 3-way parity check failed: {report}")


if __name__ == "__main__":
    main()
