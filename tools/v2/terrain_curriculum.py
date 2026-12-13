"""Phase 2: 10-Level Box-Geom Terrain Curriculum & Composite Course for Warp/MJX & CPU MuJoCo.

Avoids MJX hfield slowdown and foot tunneling by constructing a fixed-size
array of static <geom type="box" margin="0"/> lanes (3 terrain families x 10 levels):
  - Family 0 (Stairs):   Level 1 (3 cm riser, 30 cm tread) -> Level 10 (12 cm riser, 26 cm tread)
  - Family 1 (Slopes):   Level 1 (5 deg)                   -> Level 10 (20 deg)
  - Family 2 (Discrete): Level 1 (+/-2 cm blocks)          -> Level 10 (+/-6 cm blocks)

Also provides a continuous composite showcase course (flat -> 15 deg slope ->
+/-5 cm discrete blocks -> 8.5 cm stairs -> open flat finish zone) for single-take
C++17 Sim2Sim verification.
"""
import math
from typing import Tuple
import xml.etree.ElementTree as ET

try:
    import jax.numpy as jp
except ImportError:
    import numpy as jp

NUM_FAMILIES = 3
NUM_LEVELS = 10
LANE_WIDTH = 2.4
LANE_SPACING_Y = 3.2
FAMILY_SPACING_X = 14.0
STAIR_NUM_STEPS = 6
COMPOSITE_LANE_WIDTH = 3.2


def stair_params(level: int) -> Tuple[float, float]:
    frac = level / float(NUM_LEVELS - 1)
    riser = 0.03 + frac * (0.12 - 0.03)
    tread = 0.30 - frac * (0.30 - 0.26)
    return riser, tread


def slope_angle_rad(level: int) -> float:
    deg = 5.0 + (level / float(NUM_LEVELS - 1)) * (20.0 - 5.0)
    return math.radians(deg)


def discrete_amp_m(level: int) -> float:
    return 0.02 + (level / float(NUM_LEVELS - 1)) * (0.06 - 0.02)


def lane_center_xy(family: int, level: int) -> Tuple[float, float]:
    x0 = family * FAMILY_SPACING_X
    y0 = (level - (NUM_LEVELS - 1) / 2.0) * LANE_SPACING_Y
    return x0, y0


def append_curriculum_geoms(world: ET.Element) -> int:
    count = 0

    def add_box(name, x, y, z, sx, sy, sz, rgba, euler=None):
        nonlocal count
        attrs = dict(
            name=name,
            type="box",
            pos=f"{x:.4f} {y:.4f} {z:.4f}",
            size=f"{sx:.4f} {sy:.4f} {sz:.4f}",
            contype="1",
            conaffinity="0",
            condim="3",
            friction="1.0 0.02 0.01",
            margin="0",
            rgba=rgba,
        )
        if euler is not None:
            attrs["euler"] = euler
        ET.SubElement(world, "geom", **attrs)
        count += 1

    half_w = LANE_WIDTH * 0.5

    for lvl in range(NUM_LEVELS):
        x0, y0 = lane_center_xy(0, lvl)
        riser, tread = stair_params(lvl)
        x_start = x0 + 1.2
        for i in range(STAIR_NUM_STEPS):
            h = (i + 1) * riser
            cx = x_start + (i + 0.5) * tread
            add_box(f"st_l{lvl}_u{i}", cx, y0, h * 0.5, tread * 0.5, half_w, h * 0.5, "0.30 0.52 0.72 1")
        summit_h = STAIR_NUM_STEPS * riser
        summit_len = 1.0
        summit_x = x_start + STAIR_NUM_STEPS * tread + summit_len * 0.5
        add_box(f"st_l{lvl}_top", summit_x, y0, summit_h * 0.5, summit_len * 0.5, half_w, summit_h * 0.5, "0.45 0.68 0.80 1")
        down_start = x_start + STAIR_NUM_STEPS * tread + summit_len
        for i in range(STAIR_NUM_STEPS):
            h = (STAIR_NUM_STEPS - i) * riser
            cx = down_start + (i + 0.5) * tread
            add_box(f"st_l{lvl}_d{i}", cx, y0, h * 0.5, tread * 0.5, half_w, h * 0.5, "0.30 0.52 0.72 1")

        x0, y0 = lane_center_xy(1, lvl)
        ang = slope_angle_rad(lvl)
        run = 2.4
        peak_h = run * math.tan(ang)
        thickness = 0.06
        half_len = math.hypot(run, peak_h) * 0.5
        x_up = x0 + 1.2 + run * 0.5
        z_mid = peak_h * 0.5 - thickness * math.cos(ang)
        add_box(f"sl_l{lvl}_up", x_up, y0, z_mid, half_len, half_w, thickness, "0.36 0.62 0.42 1", f"0 {-ang:.5f} 0")
        top_x = x0 + 1.2 + run + 0.6
        add_box(f"sl_l{lvl}_top", top_x, y0, peak_h * 0.5, 0.6, half_w, peak_h * 0.5, "0.50 0.74 0.48 1")
        x_dn = x0 + 1.2 + run + 1.2 + run * 0.5
        add_box(f"sl_l{lvl}_dn", x_dn, y0, z_mid, half_len, half_w, thickness, "0.36 0.62 0.42 1", f"0 {ang:.5f} 0")

        x0, y0 = lane_center_xy(2, lvl)
        amp = discrete_amp_m(lvl)
        block_dx = 0.60
        for b in range(10):
            h = amp * (1.0 if (b % 2 == 0) else 0.45)
            cx = x0 + 1.2 + (b + 0.5) * block_dx
            add_box(f"ob_l{lvl}_b{b}", cx, y0, h * 0.5, block_dx * 0.48, half_w, h * 0.5, "0.68 0.52 0.34 1")

    return count


def curriculum_ground_height(x, y):
    fam = jp.clip(jp.round(x / FAMILY_SPACING_X), 0, NUM_FAMILIES - 1).astype(jp.int32)
    lvl_f = jp.clip(jp.round(y / LANE_SPACING_Y + (NUM_LEVELS - 1) / 2.0), 0, NUM_LEVELS - 1)
    y_center = (lvl_f - (NUM_LEVELS - 1) / 2.0) * LANE_SPACING_Y
    in_lane = jp.abs(y - y_center) <= (LANE_WIDTH * 0.5)

    frac = lvl_f / float(NUM_LEVELS - 1)
    x_local = x - fam.astype(jp.float32) * FAMILY_SPACING_X - 1.2

    riser = 0.03 + frac * (0.12 - 0.03)
    tread = 0.30 - frac * (0.30 - 0.26)
    up_idx = jp.clip(jp.floor(x_local / tread) + 1.0, 0.0, float(STAIR_NUM_STEPS))
    down_start = STAIR_NUM_STEPS * tread + 1.0
    dn_idx = jp.clip(float(STAIR_NUM_STEPS) - jp.floor((x_local - down_start) / tread), 0.0, float(STAIR_NUM_STEPS))
    h_stairs = jp.minimum(up_idx, dn_idx) * riser
    h_stairs = jp.where(x_local < 0.0, 0.0, h_stairs)

    ang = jp.deg2rad(5.0 + frac * (20.0 - 5.0))
    run = 2.4
    peak_h = run * jp.tan(ang)
    h_up = jp.clip(x_local * jp.tan(ang), 0.0, peak_h)
    h_dn = jp.clip((2.0 * run + 1.2 - x_local) * jp.tan(ang), 0.0, peak_h)
    h_slope = jp.minimum(h_up, h_dn)

    amp = 0.02 + frac * (0.06 - 0.02)
    b_idx = jp.floor(x_local / 0.60)
    in_blocks = (b_idx >= 0.0) & (b_idx < 10.0)
    h_obs = jp.where((b_idx % 2.0) < 0.5, amp, 0.45 * amp)
    h_obs = jp.where(in_blocks, h_obs, 0.0)

    h = jp.where(fam == 0, h_stairs, jp.where(fam == 1, h_slope, h_obs))
    return jp.where(in_lane, h, 0.0)


def lane_spawn_xy(family, level):
    x0 = family.astype(jp.float32) * FAMILY_SPACING_X + 0.3
    y0 = (level.astype(jp.float32) - (NUM_LEVELS - 1) / 2.0) * LANE_SPACING_Y
    return x0, y0


def append_single_lane_geoms(world: ET.Element, family: int, level: int) -> int:
    """Append a single terrain lane (stairs/slope/discrete) centered at x>=1.2, y=0.0
    for cross-engine CPU MuJoCo C++17 Sim2Sim verification.
    """
    fam = int(max(0, min(NUM_FAMILIES - 1, family)))
    lvl = int(max(0, min(NUM_LEVELS - 1, level)))
    count = 0

    def add_box(name, x, y, z, sx, sy, sz, rgba, euler=None):
        nonlocal count
        attrs = dict(
            name=name,
            type="box",
            pos=f"{x:.4f} {y:.4f} {z:.4f}",
            size=f"{sx:.4f} {sy:.4f} {sz:.4f}",
            contype="1",
            conaffinity="0",
            condim="3",
            friction="1.0 0.02 0.01",
            margin="0",
            rgba=rgba,
        )
        if euler is not None:
            attrs["euler"] = euler
        ET.SubElement(world, "geom", **attrs)
        count += 1

    half_w = LANE_WIDTH * 0.5
    x0, y0 = 0.0, 0.0
    if fam == 0:  # Stairs
        riser, tread = stair_params(lvl)
        x_start = x0 + 1.2
        for i in range(STAIR_NUM_STEPS):
            h = (i + 1) * riser
            cx = x_start + (i + 0.5) * tread
            add_box(f"st_l{lvl}_u{i}", cx, y0, h * 0.5, tread * 0.5, half_w, h * 0.5, "0.30 0.52 0.72 1")
        summit_h = STAIR_NUM_STEPS * riser
        summit_len = 1.0
        summit_x = x_start + STAIR_NUM_STEPS * tread + summit_len * 0.5
        add_box(f"st_l{lvl}_top", summit_x, y0, summit_h * 0.5, summit_len * 0.5, half_w, summit_h * 0.5, "0.45 0.68 0.80 1")
        down_start = x_start + STAIR_NUM_STEPS * tread + summit_len
        for i in range(STAIR_NUM_STEPS):
            h = (STAIR_NUM_STEPS - i) * riser
            cx = down_start + (i + 0.5) * tread
            add_box(f"st_l{lvl}_d{i}", cx, y0, h * 0.5, tread * 0.5, half_w, h * 0.5, "0.30 0.52 0.72 1")
    elif fam == 1:  # Slopes
        ang = slope_angle_rad(lvl)
        run = 2.4
        peak_h = run * math.tan(ang)
        thickness = 0.06
        half_len = math.hypot(run, peak_h) * 0.5
        x_up = x0 + 1.2 + run * 0.5
        z_mid = peak_h * 0.5 - thickness * math.cos(ang)
        add_box(f"sl_l{lvl}_up", x_up, y0, z_mid, half_len, half_w, thickness, "0.36 0.62 0.42 1", f"0 {-ang:.5f} 0")
        top_x = x0 + 1.2 + run + 0.6
        add_box(f"sl_l{lvl}_top", top_x, y0, peak_h * 0.5, 0.6, half_w, peak_h * 0.5, "0.50 0.74 0.48 1")
        x_dn = x0 + 1.2 + run + 1.2 + run * 0.5
        add_box(f"sl_l{lvl}_dn", x_dn, y0, z_mid, half_len, half_w, thickness, "0.36 0.62 0.42 1", f"0 {ang:.5f} 0")
    else:  # Discrete
        amp = discrete_amp_m(lvl)
        block_dx = 0.60
        for b in range(10):
            h = amp * (1.0 if (b % 2 == 0) else 0.45)
            cx = x0 + 1.2 + (b + 0.5) * block_dx
            add_box(f"ob_l{lvl}_b{b}", cx, y0, h * 0.5, block_dx * 0.48, half_w, h * 0.5, "0.68 0.52 0.34 1")
    return count


def append_composite_course_geoms(world: ET.Element) -> int:
    """Append a continuous all-in-one showcase course along +x (y=0, width=3.2 m):
      1. Flat runway + lateral push zone: x in [0.0, 4.0]
      2. 15 deg up/down slope:            x in [4.0, 10.0]
      3. Flat transition:                 x in [10.0, 11.2]
      4. +/-5 cm discrete rough blocks:   x in [11.2, 17.2]
      5. Flat transition:                 x in [17.2, 18.4]
      6. 6 x 8.5 cm up/down stairs:       x in [18.4, 22.76]
      7. Open flat finish zone:           x >= 22.76 (for turn / sidestep / stop)
    """
    count = 0

    def add_box(name, x, y, z, sx, sy, sz, rgba, euler=None):
        nonlocal count
        attrs = dict(
            name=name,
            type="box",
            pos=f"{x:.4f} {y:.4f} {z:.4f}",
            size=f"{sx:.4f} {sy:.4f} {sz:.4f}",
            contype="1",
            conaffinity="0",
            condim="3",
            friction="1.0 0.02 0.01",
            margin="0",
            rgba=rgba,
        )
        if euler is not None:
            attrs["euler"] = euler
        ET.SubElement(world, "geom", **attrs)
        count += 1

    half_w = COMPOSITE_LANE_WIDTH * 0.5
    y0 = 0.0

    # Stage 2: 15 deg up/down slope starting at x=4.0
    ang = math.radians(15.0)
    run = 2.4
    peak_h = run * math.tan(ang)
    thickness = 0.06
    half_len = math.hypot(run, peak_h) * 0.5
    z_mid = peak_h * 0.5 - thickness * math.cos(ang)
    add_box("comp_sl_up", 4.0 + run * 0.5, y0, z_mid, half_len, half_w, thickness, "0.36 0.62 0.42 1", f"0 {-ang:.5f} 0")
    add_box("comp_sl_top", 4.0 + run + 0.6, y0, peak_h * 0.5, 0.6, half_w, peak_h * 0.5, "0.50 0.74 0.48 1")
    add_box("comp_sl_dn", 4.0 + run + 1.2 + run * 0.5, y0, z_mid, half_len, half_w, thickness, "0.36 0.62 0.42 1", f"0 {ang:.5f} 0")

    # Stage 4: +/-5 cm alternating discrete blocks starting at x=11.2
    amp = 0.05
    block_dx = 0.60
    for b in range(10):
        h = amp * (1.0 if (b % 2 == 0) else 0.45)
        cx = 11.2 + (b + 0.5) * block_dx
        add_box(f"comp_ob_b{b}", cx, y0, h * 0.5, block_dx * 0.48, half_w, h * 0.5, "0.68 0.52 0.34 1")

    # Stage 6: 6 x 8.5 cm up/down stairs starting at x=18.4
    riser, tread = 0.085, 0.28
    x_st = 18.4
    for i in range(STAIR_NUM_STEPS):
        h = (i + 1) * riser
        cx = x_st + (i + 0.5) * tread
        add_box(f"comp_st_u{i}", cx, y0, h * 0.5, tread * 0.5, half_w, h * 0.5, "0.30 0.52 0.72 1")
    summit_h = STAIR_NUM_STEPS * riser
    summit_len = 1.0
    summit_x = x_st + STAIR_NUM_STEPS * tread + summit_len * 0.5
    add_box("comp_st_top", summit_x, y0, summit_h * 0.5, summit_len * 0.5, half_w, summit_h * 0.5, "0.45 0.68 0.80 1")
    down_start = x_st + STAIR_NUM_STEPS * tread + summit_len
    for i in range(STAIR_NUM_STEPS):
        h = (STAIR_NUM_STEPS - i) * riser
        cx = down_start + (i + 0.5) * tread
        add_box(f"comp_st_d{i}", cx, y0, h * 0.5, tread * 0.5, half_w, h * 0.5, "0.30 0.52 0.72 1")

    return count


def composite_ground_height(x, y):
    """Analytical ground height matching append_composite_course_geoms."""
    in_lane = jp.abs(y) <= (COMPOSITE_LANE_WIDTH * 0.5)

    # Stage 2: 15 deg slope [4.0, 10.0]
    ang = jp.deg2rad(15.0)
    run = 2.4
    peak_h = run * jp.tan(ang)
    xl_sl = x - 4.0
    h_up = jp.clip(xl_sl * jp.tan(ang), 0.0, peak_h)
    h_dn = jp.clip((2.0 * run + 1.2 - xl_sl) * jp.tan(ang), 0.0, peak_h)
    h_slope = jp.minimum(h_up, h_dn)

    # Stage 4: +/-5 cm blocks [11.2, 17.2]
    b_idx = jp.floor((x - 11.2) / 0.60)
    in_blocks = (b_idx >= 0.0) & (b_idx < 10.0)
    h_obs = jp.where((b_idx % 2.0) < 0.5, 0.05, 0.45 * 0.05)
    h_obs = jp.where(in_blocks, h_obs, 0.0)

    # Stage 6: 6 x 8.5 cm stairs [18.4, 22.76]
    riser, tread = 0.085, 0.28
    xl_st = x - 18.4
    up_idx = jp.clip(jp.floor(xl_st / tread) + 1.0, 0.0, float(STAIR_NUM_STEPS))
    down_start = STAIR_NUM_STEPS * tread + 1.0
    dn_idx = jp.clip(float(STAIR_NUM_STEPS) - jp.floor((xl_st - down_start) / tread), 0.0, float(STAIR_NUM_STEPS))
    h_stairs = jp.minimum(up_idx, dn_idx) * riser
    h_stairs = jp.where(xl_st < 0.0, 0.0, h_stairs)

    return jp.where(in_lane, h_slope + h_obs + h_stairs, 0.0)
