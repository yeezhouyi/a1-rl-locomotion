"""Physics-only MJX throughput probe for the A1 model (fixed for MJX 3.15+ Warp).

Builds the MJX model straight from assets/unitree_a1/a1.xml and measures
50 Hz control-step throughput at a given sim_dt (0.004 vs 0.002), supporting
both the original <position> actuators and V2 explicit-PD <motor> actuators.

Usage:
  python tools/v2/throughput_probe.py --envs 1024 --ctrl-steps 200 --sim-dt 0.004 --impl warp --actuator motor
  python tools/v2/throughput_probe.py --envs 1024 --ctrl-steps 200 --sim-dt 0.002 --impl warp --actuator motor
"""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets" / "unitree_a1"
DEFAULT_Q0 = jp.array([0.0, 0.9, -1.8] * 4, dtype=jp.float32)


def build_xml(sim_dt, cone, impratio, integrator="Euler", actuator="position"):
    root = ET.parse(ASSET / "a1.xml").getroot()
    root.find("compiler").set("meshdir", "")
    root.find("compiler").set("texturedir", "")
    opt = root.find("option")
    opt.attrib.update(
        timestep=str(sim_dt),
        cone=cone,
        impratio=str(impratio),
        integrator=integrator,
        iterations="4",
        ls_iterations="5",
    )
    # Warp MULTICCD requires zero margin on all geoms (including <default>).
    for geom in root.iter("geom"):
        geom.set("margin", "0")
    if actuator == "motor":
        for joint in root.findall(".//default//joint"):
            joint.set("damping", "0")
            joint.set("frictionloss", "0")
        act = root.find("actuator")
        new_act = ET.Element("actuator")
        for child in list(act):
            ET.SubElement(
                new_act,
                "motor",
                name=child.get("name"),
                joint=child.get("joint"),
                gear="1",
                ctrlrange="-33.5 33.5",
                forcerange="-33.5 33.5",
            )
        root.remove(act)
        root.append(new_act)

    world = root.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.1",
        contype="1",
        conaffinity="0",
        friction="0.6",
        condim="3",
        margin="0",
    )
    return ET.tostring(root, encoding="unicode")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--ctrl-steps", type=int, default=200)
    ap.add_argument("--sim-dt", type=float, default=0.004)
    ap.add_argument("--ctl-dt", type=float, default=0.02)
    ap.add_argument("--impl", default="auto", choices=["auto", "warp", "jax"])
    ap.add_argument("--actuator", default="position", choices=["position", "motor"])
    ap.add_argument("--cone", default="pyramidal")
    ap.add_argument("--impratio", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    nsub = int(round(args.ctl_dt / args.sim_dt))
    assets = {p.name: p.read_bytes() for p in (ASSET / "assets").iterdir() if p.is_file()}
    m = mujoco.MjModel.from_xml_string(
        build_xml(args.sim_dt, args.cone, args.impratio, actuator=args.actuator),
        assets=assets,
    )

    impl_used = None
    errors = []
    for impl in ([args.impl] if args.impl != "auto" else ["warp", "jax"]):
        try:
            mx = mjx.put_model(m, impl=impl) if impl != "jax" else mjx.put_model(m)
            naconmax = 48 * args.envs
            if impl != "jax":
                # MJX 3.15+ Warp make_data requires the raw mujoco.MjModel, not mjx.Model.
                d0 = mjx.make_data(m, impl=impl, naconmax=naconmax, njmax=320)
            else:
                d0 = mjx.make_data(mx)
            impl_used = impl
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{impl}: {type(exc).__name__}: {exc}")
            mx = d0 = None
    if impl_used is None:
        print(json.dumps(dict(status="error", errors=errors), indent=2))
        raise SystemExit(1)

    nj = mx.nu
    batch = jax.vmap(lambda _: d0)(jp.arange(args.envs))
    ctrl = jp.broadcast_to(DEFAULT_Q0, (args.envs, nj))

    if args.actuator == "motor":
        def one_control_step(d, q_des):
            def substep(carry, _):
                q = carry.qpos[7:19]
                dq = carry.qvel[6:18]
                tau = jp.clip(30.0 * (q_des - q) - 0.8 * dq, -33.5, 33.5)
                carry = mjx.step(mx, carry.replace(ctrl=tau))
                return carry, None

            d, _ = jax.lax.scan(substep, d, None, length=nsub)
            return d, d.qpos[0]
    else:
        def one_control_step(d, c):
            def substep(carry, _):
                return mjx.step(mx, carry), None

            d = d.replace(ctrl=c)
            d, _ = jax.lax.scan(substep, d, None, length=nsub)
            return d, d.qpos[0]

    step = jax.jit(jax.vmap(one_control_step))

    t0 = time.perf_counter()
    for i in range(args.warmup):
        batch, _ = step(batch, ctrl.at[:, 0].set(0.1 * float(i % 3)))
    jax.block_until_ready(batch.qpos)
    warm = time.perf_counter() - t0

    t0 = time.perf_counter()
    trace = []
    for i in range(args.ctrl_steps):
        batch, x = step(batch, ctrl.at[:, 0].set(0.1 * float(i % 3)))
        if i % 20 == 0:
            trace.append(float(jp.mean(x)))
    jax.block_until_ready(batch.qpos)
    dt = time.perf_counter() - t0

    print(json.dumps(dict(
        status="ok",
        impl=impl_used,
        actuator=args.actuator,
        envs=args.envs,
        ctrl_steps=args.ctrl_steps,
        sim_dt=args.sim_dt,
        ctl_dt=args.ctl_dt,
        n_substeps=nsub,
        cone=args.cone,
        impratio=args.impratio,
        ctrl_steps_per_s=args.envs * args.ctrl_steps / dt,
        physics_steps_per_s=args.envs * args.ctrl_steps * nsub / dt,
        elapsed_s=dt,
        warmup_s=warm,
        mean_x_sample=trace[:4],
    ), indent=2))


if __name__ == "__main__":
    main()
