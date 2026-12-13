"""Build V2/V2.1 Unitree A1 MJCF XML directly from assets/unitree_a1/a1.xml.

Key V2 Sim2Sim alignment choices:
1. Converts <position> actuators to torque <motor> actuators ([-33.5, 33.5] Nm)
   with zero implicit joint damping/frictionloss so 100% of Kp/Kd lives in the
   explicit PD law shared verbatim by MJX training and deploy_cpp (via policy_config.yaml).
2. Sets margin="0" on ALL geoms (including <default>) for Warp MULTICCD stability.
3. Supports exporting standalone flat / single-lane / composite Sim2Sim XML + assets
   bundles for deploy_cpp, with configurable home keyframe (spawn_z + default_dof_pos).
"""
from pathlib import Path
import shutil
from typing import Dict, Sequence, Tuple
import xml.etree.ElementTree as ET

from tools.v2.config import DEFAULT_DOF_POS


def build_a1_v2_xml(
    asset_root: Path,
    sim_dt: float = 0.002,
    cone: str = "pyramidal",
    impratio: float = 1.0,
    terrain: str = "flat",
    iterations: int = 12,
    ls_iterations: int = 20,
    meshdir: str = "",
    default_dof_pos: Sequence[float] = DEFAULT_DOF_POS,
    spawn_z: float = 0.28,
) -> Tuple[str, Dict[str, bytes]]:
    """Return (xml_string, mesh_assets_dict) ready for mujoco.MjModel.from_xml_string."""
    asset_root = Path(asset_root)
    xml_path = asset_root / "a1.xml"
    if not xml_path.exists():
        raise FileNotFoundError(f"Expected Unitree A1 XML at {xml_path}")

    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", meshdir)
    compiler.set("texturedir", meshdir)

    opt = root.find("option")
    opt.attrib.update(
        timestep=str(sim_dt),
        iterations=str(iterations),
        ls_iterations=str(ls_iterations),
        integrator="Euler",
        cone=cone,
        impratio=str(impratio),
    )

    # Zero implicit damping/frictionloss so 100% of PD damping is controlled
    # explicitly via policy_config.yaml (Kp/Kd) in both MJX and C++17.
    for joint in root.findall(".//default//joint"):
        joint.set("damping", "0.0")
        joint.set("frictionloss", "0.0")

    old_act = root.find("actuator")
    new_act = ET.Element("actuator")
    for child in list(old_act):
        ET.SubElement(
            new_act,
            "motor",
            name=child.get("name"),
            joint=child.get("joint"),
            gear="1",
            ctrlrange="-33.5 33.5",
            forcerange="-33.5 33.5",
        )
    root.remove(old_act)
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
        friction="0.8 0.02 0.01",
        condim="3",
        margin="0",
        rgba="0.32 0.37 0.42 1",
    )

    if terrain == "curriculum":
        from tools.v2.terrain_curriculum import append_curriculum_geoms
        append_curriculum_geoms(world)
    elif terrain == "composite":
        from tools.v2.terrain_curriculum import append_composite_course_geoms
        append_composite_course_geoms(world)
    elif ":" in terrain:
        from tools.v2.terrain_curriculum import append_single_lane_geoms
        fam_name, lvl_str = terrain.split(":", 1)
        fam_map = {"stair": 0, "stairs": 0, "slope": 1, "slopes": 1, "discrete": 2}
        if fam_name not in fam_map:
            raise ValueError(f"Unknown single-lane terrain family: {fam_name}")
        append_single_lane_geoms(world, fam_map[fam_name], int(lvl_str))

    for geom in root.iter("geom"):
        geom.set("margin", "0")

    for geom in world.iter("geom"):
        if geom.get("name") == "floor" or geom.get("type") == "box":
            continue
        is_visual = geom.get("class") == "visual"
        geom.attrib.update(
            contype="0",
            conaffinity="0" if is_visual else "1",
            condim="3",
        )

    trunk = world.find("body[@name='trunk']")
    ET.SubElement(trunk, "site", name="imu", pos="0 0 0", size="0.008", group="5")
    ET.SubElement(
        trunk,
        "camera",
        name="track",
        pos="1.2 -2.0 0.8",
        xyaxes="0.85 0.5 0 -0.25 0.42 0.87",
        mode="trackcom",
    )

    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")

    for leg in ("FR", "FL", "RR", "RL"):
        thigh = world.find(f".//body[@name='{leg}_thigh']")
        thigh3_geom = thigh.find("geom[@class='thigh3']")
        if thigh3_geom is not None:
            thigh3_geom.set("name", f"{leg}_thigh3")
            ET.SubElement(
                sensor,
                "contact",
                name=f"{leg}_thigh_contact_found",
                geom1=f"{leg}_thigh3",
                reduce="mindist",
                num="1",
                data="found",
            )
        calf = world.find(f".//body[@name='{leg}_calf']")
        calf1_geom = calf.find("geom[@class='calf1']")
        if calf1_geom is not None:
            calf1_geom.set("name", f"{leg}_calf1")
            ET.SubElement(
                sensor,
                "contact",
                name=f"{leg}_calf_contact_found",
                geom1=f"{leg}_calf1",
                reduce="mindist",
                num="1",
                data="found",
            )
        foot_geom = calf.find("geom[@class='foot']")
        foot_geom.set("name", f"{leg}_foot")
        ET.SubElement(calf, "site", name=f"{leg}_foot_site", pos="0 0 -0.2", size="0.008", group="5")
        ET.SubElement(
            sensor,
            "contact",
            name=f"{leg}_contact_found",
            geom1=f"{leg}_foot",
            reduce="mindist",
            num="1",
            data="found",
        )

    key = root.find("keyframe/key[@name='home']")
    if key is not None:
        q_str = " ".join(f"{float(v):g}" for v in default_dof_pos)
        key.set("qpos", f"0 0 {float(spawn_z):g} 1 0 0 0 {q_str}")
        key.set("ctrl", "0 0 0 0 0 0 0 0 0 0 0 0")

    ET.indent(root)
    xml_str = ET.tostring(root, encoding="unicode")
    assets = {p.name: p.read_bytes() for p in (asset_root / "assets").iterdir() if p.is_file()}
    return xml_str, assets


def write_sim2sim_xml_bundle(
    asset_root: Path,
    out_dir: Path,
    sim_dt: float = 0.002,
    terrain: str = "flat",
    iterations: int = 100,
    filename: str = "a1_sim2sim.xml",
    default_dof_pos: Sequence[float] = DEFAULT_DOF_POS,
    spawn_z: float = 0.28,
) -> Path:
    """Materialize a1_sim2sim.xml + mesh assets/ for deploy_cpp/src/main.cpp."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_str, _ = build_a1_v2_xml(
        asset_root,
        sim_dt=sim_dt,
        terrain=terrain,
        iterations=iterations,
        ls_iterations=50,
        meshdir="assets",
        default_dof_pos=default_dof_pos,
        spawn_z=spawn_z,
    )
    xml_out = out_dir / filename
    xml_out.write_text(xml_str, encoding="utf-8")

    dst_assets = out_dir / "assets"
    if dst_assets.exists():
        shutil.rmtree(dst_assets)
    shutil.copytree(Path(asset_root) / "assets", dst_assets)
    return xml_out
