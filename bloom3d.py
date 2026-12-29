"""
bloom3d.py — Animated 3D ASCII Blooming Flower ("let it bloom")
Inspired by @edjonesv's procedural 3D ASCII art in Python (NumPy + Pygame).

Controls:
  SPACE      — Restart bloom cycle
  P          — Pause / Resume
  Mouse Drag — Orbit flower in 3D
  ESC / Q    — Quit
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import time
import numpy as np
import pygame

# ── Configuration ────────────────────────────────────────────────────────────
W, H = 1000, 880
BG = (0, 0, 0)
DURATION = 10.2
SETTLE = 0.14
FONT_SIZE = 11

RAMP = " .,:;-~=+*#%@"
RAMP_ARR = np.array(list(RAMP))
MSG = "let it bloom "
LETTERS = np.array(list("letitbloom·.*+"))
GLITCH = "#@%*+=-:;!?/\\|[]{}<>~^&8$"


def smoothstep(e0: float, e1: float, x: float | np.ndarray) -> float | np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(x: float) -> float:
    t = float(np.clip(x, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(x: float) -> float:
    t = float(np.clip(x, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


# ── Precomputed Petal & Stamen Parametric Grids ──────────────────────────────
class FlowerModel:
    """Precomputes UV grids and random particle attributes for 60 FPS vectorized evaluation."""

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)

        # 4 concentric whirls of broad, rounded rose/camellia petals:
        # (count, length, half_width, open_angle_deg, closed_angle_deg, delay, whirl_id, az_off)
        self.whirl_specs = [
            # Outer 5 wide rounded rose lobes (cupping upward & outward, ~76 deg from +Y)
            (5, 0.96, 0.54, 76.0, 12.0, 0.00, 0, math.pi * 0.5),
            # Mid-outer 5 cupped petals nestled in the valleys (+36 deg offset)
            (5, 0.84, 0.48, 58.0, 9.0, 0.16, 1, math.pi * 0.5 + math.pi / 5.0),
            # Mid-inner 5 chalice petals
            (5, 0.68, 0.40, 41.0, 6.0, 0.31, 2, math.pi * 0.5 + 0.10),
            # Innermost 4 delicate petals framing the golden pollen heart
            (4, 0.50, 0.31, 26.0, 4.0, 0.45, 3, math.pi / 4.0 + 0.25),
        ]

        nu, nv = 48, 42
        u = np.linspace(0.0, 0.995, nu, dtype=np.float32)
        v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)
        self.uu, self.vv = np.meshgrid(u, v, indexing="ij")  # (nu, nv)

        # Stack per-petal static attributes into contiguous (P, 1, 1) / (P, nu, nv) float32 tensors for 150+ FPS
        az_l, len_l, wid_l, open_l, delay_l, wid_id_l, ruf_l = [], [], [], [], [], [], []
        fly_l, pid_l, wjit_l, wspd_l, wlift_l, wphs_l, wspy_l, wspz_l = [], [], [], [], [], [], [], []

        pid_counter = 1
        for count, length, width, open_deg, _closed_deg, delay, wid, az_off in self.whirl_specs:
            for k in range(count):
                az_l.append(az_off + (2.0 * math.pi * k) / count + rng.uniform(-0.04, 0.04))
                len_l.append(length * rng.uniform(0.96, 1.04))
                wid_l.append(width * rng.uniform(0.96, 1.04))
                open_l.append(math.radians(open_deg + rng.uniform(-2.5, 2.5)))
                delay_l.append(delay + k * 0.025)
                wid_id_l.append(float(wid))
                ruf_l.append(rng.uniform(0.0, 2.0 * math.pi))

                fly_l.append(rng.random((nu, nv)) < 0.16)
                pid_l.append(np.arange(pid_counter, pid_counter + nu * nv, dtype=np.int32).reshape(nu, nv))
                pid_counter += nu * nv

                wjit_l.append(rng.uniform(-0.18, 0.22, size=(nu, nv)).astype(np.float32))
                wspd_l.append(rng.uniform(0.82, 1.28, size=(nu, nv)).astype(np.float32))
                wlift_l.append(rng.uniform(0.55, 1.25, size=(nu, nv)).astype(np.float32))
                wphs_l.append(rng.uniform(0.0, 2.0 * math.pi, size=(nu, nv)).astype(np.float32))
                wspy_l.append(rng.normal(0.0, 0.42, size=(nu, nv)).astype(np.float32))
                wspz_l.append(rng.normal(0.0, 0.42, size=(nu, nv)).astype(np.float32))

        self.p_az = np.array(az_l, dtype=np.float32)[:, None, None]
        self.p_ca = np.cos(self.p_az)
        self.p_sa = np.sin(self.p_az)
        self.p_len = np.array(len_l, dtype=np.float32)[:, None, None]
        self.p_wid = np.array(wid_l, dtype=np.float32)[:, None, None]
        self.p_open = np.array(open_l, dtype=np.float32)[:, None, None]
        self.p_delay = np.array(delay_l, dtype=np.float32)[:, None, None]
        self.p_whirl = np.array(wid_id_l, dtype=np.float32)[:, None, None]
        self.p_ruf = np.array(ruf_l, dtype=np.float32)[:, None, None]

        self.p_flyer = np.stack(fly_l, axis=0)
        self.p_ids = np.stack(pid_l, axis=0)
        self.p_wjit = np.stack(wjit_l, axis=0)
        self.p_wspd = np.stack(wspd_l, axis=0)
        self.p_wlift = np.stack(wlift_l, axis=0)
        self.p_wphs = np.stack(wphs_l, axis=0)
        self.p_wspy = np.stack(wspy_l, axis=0)
        self.p_wspz = np.stack(wspz_l, axis=0)

        # Precompute golden stamen / pollen cushion core (compact nestled golden heart)
        nth, nph = 40, 72
        th = np.linspace(0.0, math.pi * 0.85, nth, dtype=np.float32)
        ph = np.linspace(0.0, 2.0 * math.pi, nph, endpoint=False, dtype=np.float32)
        tt, pp = np.meshgrid(th, ph, indexing="ij")
        bump = 1.0 + 0.05 * np.sin(10.0 * tt) * np.cos(12.0 * pp)
        cr = 0.215 * bump
        self.core_x = (cr * np.sin(tt) * np.cos(pp)).ravel()
        self.core_z = (cr * np.sin(tt) * np.sin(pp)).ravel()
        self.core_y = (cr * 0.76 * np.cos(tt) + 0.06).ravel()

        cn = np.stack(
            [
                np.sin(tt) * np.cos(pp),
                np.cos(tt) / 0.72,
                np.sin(tt) * np.sin(pp),
            ],
            axis=-1,
        ).reshape(-1, 3)
        cn /= np.linalg.norm(cn, axis=-1, keepdims=True) + 1e-6
        self.core_n = cn.astype(np.float32)
        self.core_top = np.clip((np.cos(tt).ravel() + 0.3) / 1.3, 0.0, 1.0).astype(np.float32)

        nc = self.core_x.shape[0]
        self.core_flyer = rng.random(nc) < 0.34
        self.core_pids = np.arange(pid_counter, pid_counter + nc, dtype=np.int32)
        self.core_jitter = rng.uniform(0.0, 0.28, size=nc).astype(np.float32)
        self.core_vel = rng.normal(0.0, 1.0, size=(nc, 3)).astype(np.float32)
        self.core_speed = rng.uniform(0.85, 1.35, size=nc).astype(np.float32)


class BloomRenderer:
    def __init__(self, rows: int, cols: int, cw: int, ch: int) -> None:
        self.rows = rows
        self.cols = cols
        self.cw = cw
        self.ch = ch
        self.model = FlowerModel()

        # Prebuild tiled "let it bloom " message grid with diagonal row stagger
        msg_arr = np.array(list(MSG))
        rr = np.arange(rows)[:, None]
        cc = np.arange(cols)[None, :]
        self.msg_grid = msg_arr[(cc + rr * 5) % len(msg_arr)]

    def rasterize(
        self,
        t: float,
        extra_yaw: float = 0.0,
        extra_pitch: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        # Before bud emergence or after golden dust fades out -> text_layer only
        if t < 0.88 or t > 9.75:
            return None

        rows, cols = self.rows, self.cols
        uu, vv = self.model.uu, self.model.vv

        # Timeline curves
        # 0.88 -> 3.3s: overall flower growth from seed to full size
        grow = 0.08 + 0.92 * ease_out_cubic((t - 0.88) / 2.45)
        # 2.25 -> 5.45s: layered petal unfurling (stays a tight upright rosebud until ~2.3s)
        bloom_master = float(np.clip((t - 2.25) / 3.15, 0.0, 1.0))

        # Camera orientation: upright during early bud, tilting ~44 deg toward viewer as it blooms
        # so we look directly into the lush rose chalice and see its golden heart!
        bud_to_bloom = ease_in_out((t - 1.8) / 2.6)
        yaw = 0.20 + (t - 0.88) * 0.48 + extra_yaw
        pitch = 0.32 + 0.46 * bud_to_bloom + 0.05 * math.sin(t * 0.9) + extra_pitch

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # Rotation matrix R = Rx(pitch) @ Ry(yaw)
        r00, r01, r02 = cy, 0.0, sy
        r10, r11, r12 = sp * sy, cp, -sp * cy
        r20, r21, r22 = -cp * sy, sp, cp * cy

        # Light directions in view space (luminous upper-front-left key light + soft fill)
        key_l = np.array([-0.26, 0.62, 0.74], dtype=np.float32)
        key_l /= np.linalg.norm(key_l)
        fill_l = np.array([0.42, -0.18, 0.89], dtype=np.float32)
        fill_l /= np.linalg.norm(fill_l)
        half_v = key_l + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        half_v /= np.linalg.norm(half_v)

        pts_x: list[np.ndarray] = []
        pts_y: list[np.ndarray] = []
        pts_z: list[np.ndarray] = []
        pts_lum: list[np.ndarray] = []
        pts_col: list[np.ndarray] = []
        pts_fly: list[np.ndarray] = []
        pts_pid: list[np.ndarray] = []

        # Wind begins sweeping across petals at t = 7.55s
        wind_active = t > 7.50
        m = self.model
        uu3 = uu[None, :, :]
        vv3 = vv[None, :, :]

        # Fully vectorized 3D evaluation across all 19 petals simultaneously in float32!
        base_taper = np.float32(0.26) + np.float32(0.74) * smoothstep(0.0, 0.36, uu3).astype(np.float32)
        round_tip = (np.maximum(np.float32(0.0), np.float32(1.0) - (uu3 ** np.float32(3.4))) ** np.float32(0.36))
        heart_rim = np.float32(1.0) - np.float32(0.05) * (uu3 * uu3) * np.exp(-((vv3 * np.float32(3.2)) ** 2))
        base_profile = (base_taper * round_tip * heart_rim).astype(np.float32)

        raw_open = np.clip((np.float32(bloom_master) - m.p_delay) / np.maximum(np.float32(1.0) - m.p_delay, np.float32(0.28)), np.float32(0.0), np.float32(1.0))
        open_t = (raw_open * raw_open * (np.float32(3.0) - np.float32(2.0) * raw_open)).astype(np.float32)
        one_m_open = np.float32(1.0) - open_t

        plen = m.p_len * np.float32(grow)
        bud_arch = np.float32(math.pi * 0.88) * uu3
        r_bud = plen * (np.float32(0.06) + np.float32(0.42) * np.sin(bud_arch) * (np.float32(1.0) - np.float32(0.11) * m.p_whirl))
        y_bud = plen * (np.float32(-0.32) + np.float32(0.96 * 0.55) * (np.float32(1.0) - np.cos(bud_arch)))

        ang = m.p_open * (np.float32(0.18) + np.float32(0.82) * (uu3 ** np.float32(0.82))) + np.float32(0.14) * smoothstep(0.68, 1.0, uu3).astype(np.float32)
        sin_upi = np.sin(uu3 * np.float32(math.pi))
        r_open = plen * (np.float32(0.10) + np.float32(0.94) * uu3 * np.sin(ang))
        y_open = plen * (np.float32(-0.12) + np.float32(0.86) * uu3 * np.cos(ang) + np.float32(0.12) * sin_upi)

        r_spine = r_bud * one_m_open + r_open * open_t
        y_spine = y_bud * one_m_open + y_open * open_t

        half_w = m.p_wid * np.float32(grow) * base_profile * (np.float32(0.52) + np.float32(0.48) * open_t)
        cup_depth = (np.float32(0.24) * one_m_open + np.float32(0.16) * open_t) * plen * np.sin(uu3 * np.float32(math.pi * 0.92))
        ruffle = np.float32(0.022) * open_t * plen * (uu3 * uu3) * np.sin(vv3 * np.float32(4.2) + m.p_ruf)

        arc_k = np.float32(1.25) * one_m_open + np.float32(0.82) * open_t
        lat_span = half_w * np.sin(vv3 * arc_k) / np.sin(arc_k)
        inward_cup = (cup_depth + half_w * (np.float32(0.55) * one_m_open + np.float32(0.22) * open_t)) * (vv3 * vv3)

        r_local = np.maximum(np.float32(0.02), r_spine - inward_cup * np.float32(0.72))
        y_local = y_spine + inward_cup * np.float32(0.36) + ruffle

        fx = r_local * m.p_ca - lat_span * m.p_sa
        fz = r_local * m.p_sa + lat_span * m.p_ca
        fy = y_local

        vx = np.float32(r00) * fx + np.float32(r01) * fy + np.float32(r02) * fz
        vy = np.float32(r10) * fx + np.float32(r11) * fy + np.float32(r12) * fz
        vz = np.float32(r20) * fx + np.float32(r21) * fy + np.float32(r22) * fz

        # Fast central-difference surface normals in view space (no np.gradient / np.cross overhead)
        dux = np.empty_like(vx)
        duy = np.empty_like(vy)
        duz = np.empty_like(vz)
        dux[:, 1:-1, :] = vx[:, 2:, :] - vx[:, :-2, :]
        dux[:, 0, :] = vx[:, 1, :] - vx[:, 0, :]
        dux[:, -1, :] = vx[:, -1, :] - vx[:, -2, :]
        duy[:, 1:-1, :] = vy[:, 2:, :] - vy[:, :-2, :]
        duy[:, 0, :] = vy[:, 1, :] - vy[:, 0, :]
        duy[:, -1, :] = vy[:, -1, :] - vy[:, -2, :]
        duz[:, 1:-1, :] = vz[:, 2:, :] - vz[:, :-2, :]
        duz[:, 0, :] = vz[:, 1, :] - vz[:, 0, :]
        duz[:, -1, :] = vz[:, -1, :] - vz[:, -2, :]

        dvx = np.empty_like(vx)
        dvy = np.empty_like(vy)
        dvz = np.empty_like(vz)
        dvx[:, :, 1:-1] = vx[:, :, 2:] - vx[:, :, :-2]
        dvx[:, :, 0] = vx[:, :, 1] - vx[:, :, 0]
        dvx[:, :, -1] = vx[:, :, -1] - vx[:, :, -2]
        dvy[:, :, 1:-1] = vy[:, :, 2:] - vy[:, :, :-2]
        dvy[:, :, 0] = vy[:, :, 1] - vy[:, :, 0]
        dvy[:, :, -1] = vy[:, :, -1] - vy[:, :, -2]
        dvz[:, :, 1:-1] = vz[:, :, 2:] - vz[:, :, :-2]
        dvz[:, :, 0] = vz[:, :, 1] - vz[:, :, 0]
        dvz[:, :, -1] = vz[:, :, -1] - vz[:, :, -2]

        nx = dvy * duz - dvz * duy
        ny = dvz * dux - dvx * duz
        nz = dvx * duy - dvy * dux
        inv_len = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz + np.float32(1e-12))
        nx *= inv_len
        ny *= inv_len
        nz *= inv_len

        flip = nz < np.float32(0.0)
        sgn = np.where(flip, np.float32(-1.0), np.float32(1.0))
        nx *= sgn
        ny *= sgn
        nz *= sgn

        kdot = nx * key_l[0] + ny * key_l[1] + nz * key_l[2]
        ndotl = np.clip(kdot, np.float32(0.0), np.float32(1.0))
        wrap_diff = np.clip((kdot + np.float32(0.35)) * np.float32(1.0 / 1.35), np.float32(0.0), np.float32(1.0))
        fill_diff = np.clip(nx * fill_l[0] + ny * fill_l[1] + nz * fill_l[2], np.float32(0.0), np.float32(1.0))
        hdot = np.clip(nx * half_v[0] + ny * half_v[1] + nz * half_v[2], np.float32(0.0), np.float32(1.0))
        spec = hdot ** np.float32(9.0)
        rim = (np.float32(1.0) - np.clip(nz, np.float32(0.0), np.float32(1.0))) ** np.float32(2.4)

        bud_crown = one_m_open * np.clip((uu3 - np.float32(0.35)) * np.float32(1.0 / 0.65), np.float32(0.0), np.float32(1.0)) * np.float32(0.24)
        cavity_ao = (np.float32(0.26) + np.float32(0.74) * smoothstep(0.0, 0.56, uu3).astype(np.float32)) * (np.float32(1.0) - np.float32(0.16) * (vv3 ** 4))
        whirl_ao = np.float32(1.0) - np.float32(0.06) * m.p_whirl * (np.float32(1.0) - np.float32(0.6) * open_t)
        underside_dim = np.where(flip, np.float32(0.82), np.float32(1.0))

        lum = (
            np.float32(0.10)
            + np.float32(0.72) * (ndotl * np.float32(0.55) + wrap_diff * np.float32(0.45))
            + np.float32(0.12) * fill_diff
            + np.float32(0.34) * spec
            + np.float32(0.18) * rim
            + bud_crown
        )
        lum = np.clip(lum * cavity_ao * whirl_ao * underside_dim, np.float32(0.04), np.float32(1.0))

        shadow_c = np.array([0.26, 0.04, 0.12], dtype=np.float32)
        mid_c = np.array([0.86, 0.36, 0.56], dtype=np.float32)
        hi_c = np.array([1.00, 0.90, 0.95], dtype=np.float32)
        gold_bounce = np.array([1.00, 0.74, 0.24], dtype=np.float32)

        t_mid = np.clip(lum * np.float32(1.0 / 0.56), np.float32(0.0), np.float32(1.0))[..., None]
        t_hi = np.clip((lum - np.float32(0.54)) * np.float32(1.0 / 0.42), np.float32(0.0), np.float32(1.0))[..., None]
        col = shadow_c * (np.float32(1.0) - t_mid) + mid_c * t_mid
        col = col * (np.float32(1.0) - t_hi) + hi_c * t_hi

        inner_w_scale = np.where(m.p_whirl >= 2.0, np.float32(0.42), np.float32(0.12))
        inner_warmth = (open_t * ((np.float32(1.0) - uu3) ** np.float32(2.8)) * inner_w_scale)[..., None]
        col = col * (np.float32(1.0) - inner_warmth) + gold_bounce * inner_warmth

        if wind_active:
            t_rel = np.float32(7.56) + np.float32(0.26) * (vx + np.float32(0.85)) + np.float32(0.08) * m.p_whirl - np.float32(0.14) * uu3 + m.p_wjit
            dt = np.float32(t) - t_rel
            released = dt > np.float32(0.0)
            keep = (~released) | m.p_flyer

            dt_pos = np.maximum(np.float32(0.0), dt)
            gust_x = (np.float32(1.35) * dt_pos + np.float32(2.45) * (dt_pos ** np.float32(1.75))) * m.p_wspd
            gust_y = (
                (np.float32(0.36) * dt_pos + np.float32(0.58) * (dt_pos ** np.float32(1.45))) * m.p_wlift
                + np.float32(0.12) * np.sin(dt_pos * np.float32(7.5) + m.p_wphs)
                + m.p_wspy * dt_pos * np.float32(0.55)
            )
            gust_z = m.p_wspz * dt_pos * np.float32(0.65)

            vx = vx + np.where(released, gust_x, np.float32(0.0))
            vy = vy + np.where(released, gust_y, np.float32(0.0))
            vz = vz + np.where(released, gust_z, np.float32(0.0))

            fade = np.where(released, np.clip(np.float32(1.0) - dt_pos * np.float32(1.0 / 1.35), np.float32(0.0), np.float32(1.0)) ** np.float32(1.35), np.float32(1.0))
            keep &= fade > np.float32(0.05)

            lum = lum * fade
            col = col * fade[..., None]
            fly_mask = released & m.p_flyer

            if np.any(keep):
                pts_x.append(vx[keep])
                pts_y.append(vy[keep])
                pts_z.append(vz[keep])
                pts_lum.append(lum[keep])
                pts_col.append(col[keep])
                pts_fly.append(fly_mask[keep])
                pts_pid.append(m.p_ids[keep])
        else:
            pts_x.append(vx.ravel())
            pts_y.append(vy.ravel())
            pts_z.append(vz.ravel())
            pts_lum.append(lum.ravel())
            pts_col.append(col.reshape(-1, 3))
            pts_fly.append(np.zeros(vx.size, dtype=bool))
            pts_pid.append(m.p_ids.ravel())

        # ── Golden Stamen / Pollen Core ───────────────────────────────────────
        # Revealed when pink petals blow off at t ~ 8.3-8.8s, then drifts right & bursts into golden dust!
        core_scale = grow * (0.45 + 0.55 * ease_out_cubic((t - 2.2) / 2.2))
        cx0 = self.model.core_x * core_scale
        cy0 = (self.model.core_y - 0.08) * core_scale
        cz0 = self.model.core_z * core_scale

        cvx = r00 * cx0 + r01 * cy0 + r02 * cz0
        cvy = r10 * cx0 + r11 * cy0 + r12 * cz0
        cvz = r20 * cx0 + r21 * cy0 + r22 * cz0

        cn_x = r00 * self.model.core_n[:, 0] + r01 * self.model.core_n[:, 1] + r02 * self.model.core_n[:, 2]
        cn_y = r10 * self.model.core_n[:, 0] + r11 * self.model.core_n[:, 1] + r12 * self.model.core_n[:, 2]
        cn_z = r20 * self.model.core_n[:, 0] + r21 * self.model.core_n[:, 1] + r22 * self.model.core_n[:, 2]
        cn_v = np.stack([cn_x, cn_y, cn_z], axis=-1)

        c_diff = np.clip((np.sum(cn_v * key_l, axis=-1) + 0.4) / 1.4, 0.0, 1.0)
        c_spec = np.clip(np.sum(cn_v * half_v, axis=-1), 0.0, 1.0) ** 10
        clum = np.clip(0.24 + 0.62 * c_diff + 0.25 * c_spec, 0.08, 1.0)

        gold_dark = np.array([0.48, 0.26, 0.03], dtype=np.float32)
        gold_mid = np.array([0.96, 0.68, 0.14], dtype=np.float32)
        gold_hi = np.array([1.00, 0.94, 0.56], dtype=np.float32)
        ct1 = np.clip(clum / 0.6, 0.0, 1.0)[:, None]
        ct2 = np.clip((clum - 0.55) / 0.45, 0.0, 1.0)[:, None]
        ccol = (gold_dark * (1.0 - ct1) + gold_mid * ct1) * (1.0 - ct2) + gold_hi * ct2

        cfly = np.zeros_like(cvx, dtype=bool)
        cpids = self.model.core_pids

        if t > 8.48:
            # 8.48 -> 9.05s: whole golden orb detaches and glides rightward on the breeze
            glide_dt = t - 8.48
            cvx = cvx + 0.85 * glide_dt + 1.55 * (glide_dt ** 1.8)
            cvy = cvy + 0.16 * glide_dt + 0.08 * math.sin(glide_dt * 6.0)

            # 8.95 -> 9.70s: golden orb bursts & scatters into shimmering golden dust off the right edge
            burst_dt = t - (8.94 + self.model.core_jitter)
            burst = burst_dt > 0.0
            b_pos = np.maximum(0.0, burst_dt)

            keep_c = (~burst) | self.model.core_flyer
            cvx = cvx + np.where(burst, (1.6 * b_pos + 2.2 * b_pos ** 1.6) * self.model.core_speed, 0.0)
            cvy = cvy + np.where(burst, self.model.core_vel[:, 1] * 0.65 * b_pos + 0.25 * b_pos, 0.0)
            cvz = cvz + np.where(burst, self.model.core_vel[:, 2] * 0.65 * b_pos, 0.0)

            cfade = np.where(burst, np.clip(1.0 - b_pos / 0.68, 0.0, 1.0) ** 1.3, 1.0)
            keep_c &= cfade > 0.05

            clum = clum * cfade
            ccol = ccol * cfade[:, None]
            cfly = burst & self.model.core_flyer

            cvx = cvx[keep_c]
            cvy = cvy[keep_c]
            cvz = cvz[keep_c]
            clum = clum[keep_c]
            ccol = ccol[keep_c]
            cfly = cfly[keep_c]
            cpids = cpids[keep_c]

        if cvx.size > 0:
            pts_x.append(cvx)
            pts_y.append(cvy)
            pts_z.append(cvz)
            pts_lum.append(clum)
            pts_col.append(ccol)
            pts_fly.append(cfly)
            pts_pid.append(cpids)

        if not pts_x:
            return None

        all_x = np.concatenate(pts_x)
        all_y = np.concatenate(pts_y)
        all_z = np.concatenate(pts_z)
        all_lum = np.concatenate(pts_lum)
        all_col = np.concatenate(pts_col, axis=0)
        all_fly = np.concatenate(pts_fly)
        all_pid = np.concatenate(pts_pid)

        # Perspective projection to pixel space -> character cell (row, col)
        cam_dist = 3.6
        depth = cam_dist - all_z  # smaller depth = closer to camera
        valid_z = depth > 0.4
        if not np.any(valid_z):
            return None

        fov_px = min(W, H) * 0.94
        inv_d = fov_px / np.maximum(depth, 0.4)

        # Center slightly below geometric midpoint so upward petals sit balanced
        cx_px = (cols * self.cw) * 0.50
        cy_px = (rows * self.ch) * 0.52

        scr_x = cx_px + all_x * inv_d
        scr_y = cy_px - all_y * inv_d

        # Lightweight 2-tap horizontal micro-splat on solid petals eliminates any sub-cell gaps at 120+ FPS
        solid = (~all_fly) & valid_z
        if np.any(solid):
            sx_s = scr_x[solid]
            sy_s = scr_y[solid]
            dp_s = depth[solid] + np.float32(0.003)
            lm_s = all_lum[solid]
            cl_s = all_col[solid]
            fl_s = all_fly[solid]
            id_s = all_pid[solid]

            hcw = np.float32(self.cw * 0.44)
            scr_x = np.concatenate([scr_x, sx_s + hcw])
            scr_y = np.concatenate([scr_y, sy_s])
            depth = np.concatenate([depth, dp_s])
            all_lum = np.concatenate([all_lum, lm_s])
            all_col = np.concatenate([all_col, cl_s], axis=0)
            all_fly = np.concatenate([all_fly, fl_s])
            all_pid = np.concatenate([all_pid, id_s])
            valid_z = np.concatenate([valid_z, np.ones(sx_s.size, dtype=bool)])

        cc = (scr_x / self.cw).astype(np.int32)
        rr = (scr_y / self.ch).astype(np.int32)

        in_bounds = valid_z & (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        if not np.any(in_bounds):
            return None

        rr = rr[in_bounds]
        cc = cc[in_bounds]
        depth = depth[in_bounds]
        all_lum = all_lum[in_bounds]
        all_col = all_col[in_bounds]
        all_fly = all_fly[in_bounds]
        all_pid = all_pid[in_bounds]

        # Lock-free O(N) int64 bit-packed Z-buffer: upper bits = quantized depth, lower 24 bits = point index
        n_pts = rr.shape[0]
        pt_idx = np.arange(n_pts, dtype=np.int64)
        depth_q = np.clip((depth * 200000.0).astype(np.int64), 0, (1 << 38) - 1)
        keys = (depth_q << 24) | pt_idx

        max_key = np.iinfo(np.int64).max
        zbuf = np.full(rows * cols, max_key, dtype=np.int64)
        flat = rr * cols + cc
        np.minimum.at(zbuf, flat, keys)

        hit_flat = np.nonzero(zbuf < max_key)[0]
        if hit_flat.size == 0:
            return None

        winners = zbuf[hit_flat] & 0xFFFFFF

        Lg = np.zeros((rows, cols), dtype=np.float32)
        Cg = np.zeros((rows, cols, 3), dtype=np.float32)
        Dg = np.full((rows, cols), 10.0, dtype=np.float32)
        Fg = np.zeros((rows, cols), dtype=bool)
        Pg = np.zeros((rows, cols), dtype=np.int32)

        hr = hit_flat // cols
        hc = hit_flat % cols

        Lg[hr, hc] = all_lum[winners]
        Cg[hr, hc] = all_col[winners]
        Dg[hr, hc] = depth[winners]
        Fg[hr, hc] = all_fly[winners]
        Pg[hr, hc] = all_pid[winners]

        return Lg, Cg, Dg, Fg, Pg


def edge_chars(filled: np.ndarray, Dg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Detects outer silhouette edges and internal foreground petal overlap boundaries,
    assigning oriented ASCII contour characters (_, -, |, /, \\).
    """
    rows, cols = filled.shape
    f_pad = np.pad(filled, 1, mode="constant", constant_values=False)
    d_pad = np.pad(Dg, 1, mode="constant", constant_values=10.0)

    up_f, dn_f = f_pad[:-2, 1:-1], f_pad[2:, 1:-1]
    lt_f, rt_f = f_pad[1:-1, :-2], f_pad[1:-1, 2:]

    # Outer boundary: filled cell adjacent to at least one empty cell
    outer_edge = filled & (~(up_f & dn_f & lt_f & rt_f))

    # Internal petal overlap: only genuine petal-over-petal depth jumps (avoids false lines on single petals)
    depth_step = 0.32
    up_d, dn_d = d_pad[:-2, 1:-1], d_pad[2:, 1:-1]
    lt_d, rt_d = d_pad[1:-1, :-2], d_pad[1:-1, 2:]
    inner_edge = filled & (
        (up_f & ((up_d - Dg) > depth_step))
        | (dn_f & ((dn_d - Dg) > depth_step))
        | (lt_f & ((lt_d - Dg) > depth_step))
        | (rt_f & ((rt_d - Dg) > depth_step))
    )

    edge = outer_edge | inner_edge

    # Smooth inverse-depth presence field for clean Sobel tangent orientation
    inv_d = np.where(filled, np.clip(4.6 - Dg, 0.2, 4.5), 0.0)
    p = np.pad(inv_d, 1, mode="edge")

    # Sobel gradient: dc > 0 means shape interior is to the right; dr > 0 means shape interior is below
    dc = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    # Scale vertical gradient because character height ch ≈ 2 * cw
    dr = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.55

    abs_dc = np.abs(dc)
    abs_dr = np.abs(dr)

    ech = np.full((rows, cols), "-", dtype="<U1")
    # Mostly horizontal boundary (normal vertical)
    top_mask = (abs_dr >= abs_dc * 1.45) & (dr > 0)
    bot_mask = (abs_dr >= abs_dc * 1.45) & (dr <= 0)
    # Mostly vertical boundary (normal horizontal)
    vert_mask = abs_dc >= abs_dr * 1.65
    # Diagonal boundaries: dr * dc > 0 -> '/', dr * dc < 0 -> '\\'
    diag_mask = ~(top_mask | bot_mask | vert_mask)

    ech[top_mask] = "_"
    ech[bot_mask] = "-"
    ech[vert_mask] = "|"
    ech[diag_mask & ((dr * dc) >= 0)] = "/"
    ech[diag_mask & ((dr * dc) < 0)] = "\\"

    return edge, ech


def text_layer(
    t: float,
    rows: int,
    cols: int,
    gen: np.random.Generator,
) -> list[tuple[str, int, int, tuple[int, int, int]]]:
    """
    Renders the centered intro prompt:
      0.00..0.28s  -> faint pulsing seed dot '.'
      0.28..0.78s  -> typewriter 'bloom()_'
      0.78..0.95s  -> glitch morph '[#8%*]' right into the emerging 3D bud
      9.75..10.2s  -> faint seed dot returning at center for seamless loop
    """
    mid_r = rows // 2 + 1
    mid_c = cols // 2
    out: list[tuple[str, int, int, tuple[int, int, int]]] = []

    if t < 0.28 or t >= 9.75:
        pulse = 0.55 + 0.45 * math.sin(t * 10.0)
        v = int(130 + 90 * pulse)
        out.append((".", mid_c, mid_r, (v, int(v * 0.92), v)))
        return out

    if 0.28 <= t < 0.80:
        target = "bloom()"
        n_chars = min(len(target), int((t - 0.28) / 0.052) + 1)
        shown = target[:n_chars]
        cursor = "_" if int(t * 14) % 2 == 0 or n_chars < len(target) else "_"
        full = shown + cursor
        start_c = mid_c - len(target) // 2
        for i, ch in enumerate(full):
            rgb = (240, 232, 240) if ch != "_" else (255, 195, 220)
            out.append((ch, start_c + i, mid_r, rgb))
        return out

    if 0.80 <= t < 0.96:
        # Digital glitch collapse into the seed bud
        span = max(3, int(round(7 - (t - 0.80) * 24)))
        start_c = mid_c - span // 2
        for i in range(span):
            ch = GLITCH[int(gen.integers(len(GLITCH)))]
            out.append((ch, start_c + i, mid_r, (255, 210, 230)))
        return out

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Animated 3D ASCII blooming flower")
    parser.add_argument("--record", action="store_true", help="Render full frame sequence to --out-dir")
    parser.add_argument("--preview-times", type=str, default="", help="Comma-separated timestamps to render as PNGs")
    parser.add_argument("--out-dir", type=str, default="frames", help="Output directory for recorded/preview frames")
    args = parser.parse_args()

    headless_preview = bool(args.preview_times)
    if headless_preview:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    pygame.display.set_caption("bloom3d.py")

    flags = 0
    screen = pygame.display.set_mode((W, H), flags)
    clock = pygame.time.Clock()

    # Crisp monospace font
    font = pygame.font.SysFont("consolas,couriernew,monospace", FONT_SIZE, bold=False)
    cw, ch = font.size("M")
    cw = max(cw, 6)
    ch = max(ch, 12)

    cols = W // cw
    rows = H // ch

    @functools.lru_cache(maxsize=16384)
    def glyph(chr_: str, rgb: tuple[int, int, int]) -> pygame.Surface:
        return font.render(chr_, True, rgb)

    renderer = BloomRenderer(rows=rows, cols=cols, cw=cw, ch=ch)
    MSG_GRID = renderer.msg_grid

    first_on = np.full((rows, cols), np.inf, dtype=np.float64)
    gen = np.random.default_rng(2026)

    preview_list: list[float] = []
    if headless_preview:
        os.makedirs(args.out_dir, exist_ok=True)
        preview_list = [float(x.strip()) for x in args.preview_times.split(",") if x.strip()]

    RECORD = args.record
    FPS_RECORD = 60
    if RECORD:
        os.makedirs(args.out_dir, exist_ok=True)

    start = time.perf_counter()
    pause_offset = 0.0
    paused = False
    last_t = -1.0
    frame = 0

    dragging = False
    extra_yaw = 0.0
    extra_pitch = 0.0

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (
                e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)
            ):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
                first_on[:] = np.inf
                paused = False
            if e.type == pygame.KEYDOWN and e.key == pygame.K_p:
                if not paused:
                    pause_offset = time.perf_counter() - start
                    paused = True
                else:
                    start = time.perf_counter() - pause_offset
                    paused = False
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                dragging = True
            if e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                dragging = False
            if e.type == pygame.MOUSEMOTION and dragging:
                dx, dy = e.rel
                extra_yaw += dx * 0.008
                extra_pitch = float(np.clip(extra_pitch + dy * 0.006, -0.7, 0.7))

        if not dragging:
            extra_yaw *= 0.96
            extra_pitch *= 0.96

        if headless_preview:
            if frame >= len(preview_list):
                pygame.quit()
                return
            t = preview_list[frame]
        elif RECORD:
            t = frame / FPS_RECORD
        elif paused:
            t = pause_offset % DURATION
        else:
            t = (time.perf_counter() - start) % DURATION

        if t < last_t and not headless_preview:
            first_on[:] = np.inf
        last_t = t

        screen.fill(BG)
        blits: list[tuple[pygame.Surface, tuple[int, int]]] = []

        res = renderer.rasterize(t, extra_yaw=extra_yaw, extra_pitch=extra_pitch)
        if res is not None:
            Lg, Cg, Dg, Fg, Pg = res
            filled = Lg > 0.03
            edge, ech = edge_chars(filled, Dg)
            edge &= ~Fg

            chars = RAMP_ARR[np.clip((Lg * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
            chars = np.where(Lg > 0.86, MSG_GRID, chars)
            chars = np.where(edge, ech, chars)
            chars = np.where(Fg, LETTERS[Pg % len(LETTERS)], chars)

            colr = np.where(edge[..., None], Cg * 1.25 + 0.06, Cg)

            if t < 5.5 and not headless_preview:
                first_on[filled & np.isinf(first_on)] = t
                first_on[~filled] = np.inf
                glitching = filled & ((t - first_on) < SETTLE)
                colr = np.where(glitching[..., None], colr * 0.5 + 0.45, colr)
            else:
                glitching = np.zeros_like(filled)

            colr = (np.clip(colr, 0.0, 1.0) * 255 // 10 * 10).astype(int)
            rows_i, cols_i = np.nonzero(filled)
            for rr, cc in zip(rows_i.tolist(), cols_i.tolist()):
                chr_ = GLITCH[int(gen.integers(len(GLITCH)))] if glitching[rr, cc] else chars[rr, cc]
                if chr_ == " ":
                    continue
                rgb = (int(colr[rr, cc, 0]), int(colr[rr, cc, 1]), int(colr[rr, cc, 2]))
                if rgb == (0, 0, 0):
                    continue
                blits.append((glyph(chr_, rgb), (cc * cw, rr * ch)))

        for chr_, cc, rr, rgb in text_layer(t, rows, cols, gen):
            if 0 <= cc < cols and 0 <= rr < rows:
                blits.append((glyph(chr_, rgb), (cc * cw, rr * ch)))

        screen.blits(blits, doreturn=False)

        # Dual-radius additive glow bloom (identical to @edjonesv's Pygame technique)
        for div in (5, 10):
            small = pygame.transform.smoothscale(screen, (W // div, H // div))
            screen.blit(
                pygame.transform.smoothscale(small, (W, H)),
                (0, 0),
                special_flags=pygame.BLEND_ADD,
            )

        pygame.display.flip()

        if headless_preview:
            out_path = os.path.join(args.out_dir, f"preview_{frame:02d}_t{t:.2f}.png")
            pygame.image.save(screen, out_path)
            print(f"Saved {out_path}")
        elif RECORD:
            pygame.image.save(screen, f"{args.out_dir}/f_{frame:04d}.png")
            if frame + 1 >= int(DURATION * FPS_RECORD):
                print("завершено!")
                pygame.quit()
                return
        else:
            clock.tick(60)

        frame += 1


if __name__ == "__main__":
    main()
