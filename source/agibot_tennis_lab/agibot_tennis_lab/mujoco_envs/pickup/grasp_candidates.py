"""Deterministic static grasp-candidate solver for the left-hand pickup task.

Implements the A0 procedure frozen in left_hand_pickup_cfg.py:

1. For each candidate approach tilt (support-contact elevation above the ball
   equator) solve a 17-DOF IK (7 left-arm + 10 left-hand active joints) with a
   fixed residual and a fixed two-seed multistart.  For the three-finger family
   the thumb/index/arm part is frozen from the two-finger solution and only the
   middle PIP joint is solved (staged), so both families share one wrist pose.
2. Evaluate static gates: support-dip gaps, non-support clearances, table
   clearance, joint margins, opposition angle and a linearized friction-cone
   force-closure LP.
3. Evaluate the 21-sample closure path (plus one teacher overshoot sample).
4. Scan the tilt grid, select the two frozen tilts by the pre-registered rule
   (largest minimum table clearance among statically admissible pairs) and
   emit the 12-row candidate table.

All numbers are deterministic; there is no RNG anywhere in this module.
"""

from __future__ import annotations

import numpy as np
import mujoco
from scipy.optimize import least_squares, linprog

from ..tasks import left_hand_pickup_cfg as cfg


def _nid(m, objtype, name):
    return int(mujoco.mj_name2id(m, objtype, name))


# Support fingers per family.  GI/GIM keep the A0 v2 definition; WRAP (R2) is
# the three-finger envelope family solved at zero/negative tilt.
SUPPORT_NAMES_BY_FAMILY = {
    "GI": ("thumb", "index"),
    "GIM": ("thumb", "index", "middle"),
    "WRAP": ("thumb", "index", "middle"),
}


def support_names_for(family):
    """Support-finger names of a family; unknown families are an error."""
    try:
        return SUPPORT_NAMES_BY_FAMILY[family]
    except KeyError:
        raise ValueError("unknown grasp family: %r (known: %s)"
                         % (family, sorted(SUPPORT_NAMES_BY_FAMILY)))


def tilt_tag(deg):
    """Candidate id tag for a tilt: 30 -> 'T30', -10 -> 'Tneg10'."""
    deg = int(round(float(deg)))
    return "T%02d" % deg if deg >= 0 else "Tneg%02d" % abs(deg)


def min_support_elevation(gates):
    """Lowest support-contact elevation (deg) reported by ``static_gates``."""
    elevs = [float(s["elevation_deg"]) for s in gates["supports"].values()]
    return min(elevs) if elevs else None


class PickupKinematics:
    """Name-resolved kinematics helper around one MjModel/MjData pair."""

    def __init__(self, model_path=None):
        self.model_path = str(model_path or cfg.SCENE_PATH)
        self.m = mujoco.MjModel.from_xml_path(self.model_path)
        m = self.m
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, 0)

        self.arm_qadr = [_nid(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in cfg.ARM_JOINTS]
        self.arm_qadr = [int(m.jnt_qposadr[j]) for j in self.arm_qadr]
        self.arm_dofadr = [int(m.jnt_dofadr[j]) for j in
                           [_nid(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in cfg.ARM_JOINTS]]
        self.hand_qadr = [int(m.jnt_qposadr[_nid(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
                          for n in cfg.HAND_ACTIVE_JOINTS]
        self.hand_dofadr = [int(m.jnt_dofadr[_nid(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
                            for n in cfg.HAND_ACTIVE_JOINTS]
        self.mimic = []
        for jn, src, k in cfg.HAND_MIMIC:
            self.mimic.append((int(m.jnt_qposadr[_nid(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]),
                               int(m.jnt_qposadr[_nid(m, mujoco.mjtObj.mjOBJ_JOINT, src)]),
                               float(k)))
        self.mimic_qadr = [x[0] for x in self.mimic]
        self.jrange = np.array(
            [m.jnt_range[_nid(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
             for n in list(cfg.ARM_JOINTS) + list(cfg.HAND_ACTIVE_JOINTS)]
        )
        self.qadr17 = self.arm_qadr + self.hand_qadr

        self.ball_body = _nid(m, mujoco.mjtObj.mjOBJ_BODY, cfg.BALL_BODY)
        self.ball_joint = int(m.body_jntadr[self.ball_body])
        self.ball_qadr = int(m.jnt_qposadr[self.ball_joint])
        self.ball_dofadr = int(m.jnt_dofadr[self.ball_joint])
        self.ball_mass = float(m.body_mass[self.ball_body])
        ball_geom = _nid(m, mujoco.mjtObj.mjOBJ_GEOM, cfg.BALL_BODY)
        self.ball_radius = float(m.geom_size[ball_geom][0])
        self.ball_friction = np.array(m.geom_friction[ball_geom])

        self.palm_body = _nid(m, mujoco.mjtObj.mjOBJ_BODY, cfg.PALM_BODY)
        self.hand_base_body = _nid(m, mujoco.mjtObj.mjOBJ_BODY, cfg.HAND_BASE_BODY)

        self.support_geoms = {k: _nid(m, mujoco.mjtObj.mjOBJ_GEOM, v)
                              for k, v in cfg.SUPPORT_GEOMS.items()}
        hand_bodies = set()
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if name and (name.startswith("L_") or name == cfg.HAND_BASE_BODY):
                hand_bodies.add(b)
        self.hand_geoms = sorted(
            g for g in range(m.ngeom)
            if m.geom_bodyid[g] in hand_bodies
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("collision_0")
        )
        self.lo = self.jrange[:, 0] + cfg.IK_BOUNDS_EPS
        self.hi = self.jrange[:, 1] - cfg.IK_BOUNDS_EPS

    # ── pose helpers ────────────────────────────────────────────────────────

    def apply(self, q17):
        d = self.d
        for adr, v in zip(self.qadr17, q17):
            d.qpos[adr] = float(v)
        for qadr, src_adr, k in self.mimic:
            d.qpos[qadr] = k * d.qpos[src_adr]
        mujoco.mj_kinematics(self.m, d)

    def verts(self, gid):
        m, d = self.m, self.d
        vid = int(m.geom_dataid[gid])
        a, n = int(m.mesh_vertadr[vid]), int(m.mesh_vertnum[vid])
        return m.mesh_vert[a:a + n] @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]

    def surf(self, gid, ball=None):
        ball = cfg.BALL_NOMINAL if ball is None else ball
        W = self.verts(gid)
        dist = np.linalg.norm(W - ball, axis=1)
        i = int(dist.argmin())
        return (float(dist[i] - self.ball_radius), W[i].copy(), (W[i] - ball) / dist[i])

    def table_clearance(self):
        W_min = None
        x0, x1, y0, y1 = cfg.TABLE_FOOTPRINT
        for g in self.hand_geoms:
            W = self.verts(g)
            inside = (W[:, 0] >= x0) & (W[:, 0] <= x1) & (W[:, 1] >= y0) & (W[:, 1] <= y1)
            if inside.any():
                z = float(W[inside, 2].min())
                W_min = z if W_min is None else min(W_min, z)
        return 9.0 if W_min is None else W_min - cfg.TABLE_TOP_Z

    def joint_margin(self, q17):
        margin = np.minimum(q17 - self.jrange[:, 0], self.jrange[:, 1] - q17)
        i = int(margin.argmin())
        name = (list(cfg.ARM_JOINTS) + list(cfg.HAND_ACTIVE_JOINTS))[i]
        return float(margin[i]), name

    def ball_in_palm(self):
        R = self.d.xmat[self.palm_body].reshape(3, 3)
        p = self.d.xpos[self.palm_body]
        return R.T @ (cfg.BALL_NOMINAL - p)

    def palm_normal_angle_deg(self):
        R = self.d.xmat[self.palm_body].reshape(3, 3)
        n = R @ np.array([1.0, 0.0, 0.0])
        to_ball = cfg.BALL_NOMINAL - self.d.xpos[self.palm_body]
        to_ball = to_ball / max(np.linalg.norm(to_ball), 1e-12)
        return float(np.degrees(np.arccos(np.clip(float(n @ to_ball), -1.0, 1.0))))

    # ── IK ──────────────────────────────────────────────────────────────────

    def _ik_residual(self, family, h_target):
        support = [self.support_geoms["thumb"], self.support_geoms["index"]]
        ball = cfg.BALL_NOMINAL

        def residual(q):
            self.apply(q)
            r = []
            uh = []
            for gid in support:
                gap, point, u = self.surf(gid, ball)
                r.append(200.0 * (gap - cfg.IK_SUPPORT_TARGET_M))
                r.append(cfg.IK_SUPPORT_PENALTY
                         * max(0.0, cfg.IK_SUPPORT_HARD_M - gap))
                r.append(cfg.IK_HEIGHT_WEIGHT * ((point[2] - ball[2]) - h_target))
                h = np.array([u[0], u[1], 0.0])
                uh.append(h / max(np.linalg.norm(h), 1e-9))
            r.append(np.array([cfg.IK_OPPOSITION_WEIGHT * (1.0 + float(np.dot(uh[0], uh[1])))]))
            for gid in self.hand_geoms:
                if gid in support:
                    continue
                gap = np.linalg.norm(self.verts(gid) - ball, axis=1).min() - self.ball_radius
                r.append(np.array([cfg.IK_NONSUPPORT_WEIGHT
                                   * max(0.0, cfg.IK_NONSUPPORT_TARGET_M - gap)]))
            tabpen = 0.0
            x0, x1, y0, y1 = cfg.TABLE_FOOTPRINT
            for gid in self.hand_geoms:
                W = self.verts(gid)
                inside = (W[:, 0] >= x0) & (W[:, 0] <= x1) & (W[:, 1] >= y0) & (W[:, 1] <= y1)
                if inside.any():
                    tabpen = max(tabpen, (cfg.TABLE_TOP_Z + cfg.IK_TABLE_TARGET_M)
                                 - float(W[inside, 2].min()))
            r.append(np.array([cfg.IK_TABLE_WEIGHT * max(0.0, tabpen)]))
            mh = np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q)
            r.append(cfg.IK_JOINT_MARGIN_WEIGHT
                     * np.maximum(0.0, cfg.IK_JOINT_MARGIN_TARGET_RAD - mh))
            return np.concatenate([np.atleast_1d(x) for x in r])

        return residual

    def solve_two_finger(self, tilt_deg, seeds=None):
        h_target = (self.ball_radius + cfg.IK_SUPPORT_TARGET_M) * np.sin(
            np.deg2rad(tilt_deg))
        res = self._ik_residual("GI", h_target)
        best = None
        provenance = []
        for ix, seed in enumerate(cfg.IK_SEEDS if seeds is None else tuple(seeds)):
            sol = least_squares(
                res, np.clip(np.asarray(seed, dtype=float), self.lo, self.hi),
                bounds=(self.lo, self.hi),
                max_nfev=cfg.IK_MAX_NFEV, xtol=cfg.IK_XTOL, ftol=cfg.IK_FTOL,
            )
            q = np.array(sol.x)
            gaps = [self.surf(self.support_geoms["thumb"])[0],
                    self.surf(self.support_geoms["index"])[0]]
            tab = self.table_clearance()
            cost = sum(abs(g - cfg.IK_SUPPORT_TARGET_M) for g in gaps)
            cost += 10.0 * max(0.0, cfg.GATE_TABLE_MIN_M - tab)
            provenance.append({"seed_index": ix, "cost": float(cost),
                               "status": str(sol.status)})
            if best is None or cost < best[0]:
                best = (cost, q, ix)
        return best[1], {"tilt_deg": float(tilt_deg), "h_target_m": float(h_target),
                         "cost": float(best[0]), "best_seed_index": int(best[2]),
                         "n_seeds": len(provenance), "seed_costs": provenance}

    def solve_middle_stage(self, q17_gi):
        """Solve only the middle PIP so the middle dip reaches the ball 1 mm."""
        q_base = np.array(q17_gi, dtype=float)
        active = list(cfg.HAND_ACTIVE_JOINTS)
        mid_ix = 7 + active.index("L_middle_pip_joint")
        lo_p, hi_p = self.jrange[7 + active.index("L_middle_pip_joint")]
        mid_gid = self.support_geoms["middle"]
        index_gid = self.support_geoms["index"]

        def residual(x):
            q = q_base.copy()
            q[mid_ix] = float(x[0])
            self.apply(q)
            gap, _, _ = self.surf(mid_gid)
            Wi = self.verts(index_gid)
            Wm = self.verts(mid_gid)
            gap_im = float(np.linalg.norm(Wm[:, None, :] - Wi[None, :, :], axis=2).min())
            return np.array([
                100.0 * (gap - cfg.IK_SUPPORT_TARGET_M),
                cfg.IK_SUPPORT_PENALTY * max(0.0, 0.0002 - gap),
                50.0 * max(0.0, cfg.MIDDLE_SELF_GAP_MIN_M - gap_im),
            ])

        best = None
        for pip0 in (0.3, 0.5, 0.7, 0.9, 1.1):
            sol = least_squares(
                residual, np.array([np.clip(pip0, lo_p + 1e-4, hi_p - 1e-4)]),
                bounds=([lo_p + 1e-4], [hi_p - 1e-4]),
                max_nfev=cfg.MIDDLE_STAGE_MAX_NFEV,
            )
            q = q_base.copy()
            q[mid_ix] = float(sol.x[0])
            self.apply(q)
            gap, _, _ = self.surf(mid_gid)
            Wi = self.verts(index_gid)
            Wm = self.verts(mid_gid)
            gap_im = float(np.linalg.norm(Wm[:, None, :] - Wi[None, :, :], axis=2).min())
            score = abs(gap - cfg.IK_SUPPORT_TARGET_M) + max(0.0, cfg.MIDDLE_SELF_GAP_MIN_M - gap_im)
            if best is None or score < best[0] - 1e-12:
                best = (score, q)
        return best[1], {"middle_pip_rad": float(best[1][mid_ix]),
                         "score": float(best[0])}

    # ── force closure ───────────────────────────────────────────────────────

    def force_closure(self, contacts, mu=None, facets=None):
        """Feasibility of static equilibrium under the inscribed cone.

        contacts: list of (point_on_ball_surface, outward_unit_normal).
        The finger applies F to the ball with n.F <= 0 inside the cone
        hull of rays -(n + mu*d) over discrete tangent directions d.
        """
        mu = cfg.GATE_FRICTION_MU if mu is None else float(mu)
        facets = cfg.GATE_CONE_FACETS if facets is None else int(facets)
        k = len(contacts)
        nv = facets * k
        F = np.zeros((3, nv))
        for i, (p, n) in enumerate(contacts):
            a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(n, a)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            ang = np.linspace(0.0, 2.0 * np.pi, facets, endpoint=False)
            dirs = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
            for j in range(facets):
                F[:, facets * i + j] = -(n + mu * dirs[j])
        W = np.zeros((6, nv))
        ball = cfg.BALL_NOMINAL
        for i, (p, n) in enumerate(contacts):
            for j in range(facets):
                f = F[:, facets * i + j]
                W[0:3, facets * i + j] = f
                W[3:6, facets * i + j] = np.cross(p - ball, f)
        b = np.array([0.0, 0.0, self.ball_mass * 9.81, 0.0, 0.0, 0.0])
        res = linprog(np.zeros(nv), A_eq=W, b_eq=b,
                      bounds=[(0.0, None)] * nv, method="highs")
        return bool(res.status == 0)

    def required_mu_ratio(self, contacts, mu_ref=None):
        """min mu / mu_ref that yields force closure; None if structural.

        A value <= 1 means closure holds at the physical mu_ref; None means no
        friction coefficient makes the linearized system feasible.
        """
        mu_ref = cfg.GATE_FRICTION_MU if mu_ref is None else float(mu_ref)

        def feasible(mu):
            return self.force_closure(contacts, mu=mu)

        if not feasible(mu_ref):
            if not feasible(1e4):
                return None
            lo, hi = mu_ref, 1e4
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if feasible(mid):
                    hi = mid
                else:
                    lo = mid
                if hi - lo <= 1e-3:
                    break
            return float(hi / mu_ref)
        lo, hi = 1e-4, mu_ref
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if feasible(mid):
                hi = mid
            else:
                lo = mid
            if hi - lo <= 1e-3:
                break
        return float(hi / mu_ref)

    # ── gates ───────────────────────────────────────────────────────────────

    def _opposition(self, normals):
        """Angle between horizontal outward normal projections, in degrees.

        Opposed fingertips have outward normals pointing at each other through
        the ball, so a perfect pinch gives 180 deg; the gate requires >= 150.
        """
        out = {}
        thumb = normals["thumb"]
        for other in normals:
            if other == "thumb":
                continue
            h1 = np.array([thumb[0], thumb[1], 0.0])
            h2 = np.array([normals[other][0], normals[other][1], 0.0])
            cosang = float(np.dot(h1, h2) / max(np.linalg.norm(h1) * np.linalg.norm(h2), 1e-12))
            out[other] = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
        return out

    def static_gates(self, q17, family):
        q17 = np.asarray(q17, dtype=float)
        self.apply(q17)
        ball = cfg.BALL_NOMINAL
        names = list(support_names_for(family))
        supports = {}
        for name in names:
            gap, point, u = self.surf(self.support_geoms[name])
            elev = float(np.degrees(np.arcsin(np.clip(
                (point[2] - ball[2]) / max(np.linalg.norm(point - ball), 1e-12),
                -1.0, 1.0))))
            supports[name] = {
                "gap_m": gap, "point_m": point.tolist(), "normal": u.tolist(),
                "elevation_deg": elev,
            }
        other_gap = min(
            np.linalg.norm(self.verts(g) - ball, axis=1).min() - self.ball_radius
            for g in self.hand_geoms if g not in self.support_geoms.values()
        )
        table = self.table_clearance()
        margin, margin_joint = self.joint_margin(q17)
        opposition = self._opposition({n: np.array(s["normal"]) for n, s in supports.items()})
        contacts = [(np.array(s["point_m"]), np.array(s["normal"])) for s in supports.values()]
        fc_ok = self.force_closure(contacts)
        ratio = self.required_mu_ratio(contacts)

        gates = {
            "supports_in_range": bool(all(
                cfg.GATE_SUPPORT_MIN_M - 1e-4 <= s["gap_m"] <= cfg.GATE_SUPPORT_MAX_M
                for s in supports.values())),
            "other_ball_clearance": bool(other_gap >= cfg.GATE_OTHER_BALL_MIN_M),
            "table_clearance": bool(table >= cfg.GATE_TABLE_MIN_M),
            "joint_margins": bool(margin >= cfg.GATE_JOINT_MARGIN_MIN_RAD),
            # Success requires the thumb opposed to *at least one* finger; the
            # remaining GIM support may sit off-axis (recorded per finger).
            "opposition": bool(any(v >= cfg.GATE_OPPOSITION_MIN_DEG
                                   for v in opposition.values())),
            "force_closure": bool(fc_ok),
        }
        failures = [k for k, ok in gates.items() if not ok]
        return {
            "family": family,
            "supports": supports,
            "other_ball_min_m": float(other_gap),
            "table_clearance_m": float(table),
            "joint_margin_rad": float(margin),
            "joint_margin_joint": margin_joint,
            "opposition_deg": opposition,
            "force_closure": {"feasible": bool(fc_ok), "required_mu_ratio": ratio},
            "palm_normal_angle_deg": self.palm_normal_angle_deg(),
            "ball_in_palm_m": self.ball_in_palm().tolist(),
            "gates": gates,
            "failures": failures,
            "pass": bool(not failures),
        }

    def closure_path(self, q17, family):
        q17 = np.asarray(q17, dtype=float)
        q_arm = q17[:7]
        q_closed = q17[7:]
        support_names = list(support_names_for(family))
        samples = []
        alphas = np.linspace(0.0, 1.0, cfg.PATH_SAMPLES)
        for alpha in alphas:
            q = np.concatenate([q_arm, cfg.HAND_OPEN + alpha * (q_closed - cfg.HAND_OPEN)])
            self.apply(q)
            support_gaps = {n: self.surf(self.support_geoms[n])[0] for n in support_names}
            min_ball = min(
                np.linalg.norm(self.verts(g) - cfg.BALL_NOMINAL, axis=1).min() - self.ball_radius
                for g in self.hand_geoms)
            Wi = self.verts(self.support_geoms["index"])
            Wm = self.verts(self.support_geoms["middle"])
            gap_im = float(np.linalg.norm(Wm[:, None, :] - Wi[None, :, :], axis=2).min())
            samples.append({
                "alpha": float(alpha),
                "support_gaps_m": support_gaps,
                "min_hand_ball_m": float(min_ball),
                "table_clearance_m": float(self.table_clearance()),
                "index_middle_gap_m": gap_im,
            })
        # Teacher contact-seeking overshoot beyond c_max (bounded soft contact).
        alpha_sq = cfg.OVERSHOOT_FACTOR
        q = np.concatenate([q_arm, cfg.HAND_OPEN + alpha_sq * (q_closed - cfg.HAND_OPEN)])
        self.apply(q)
        overshoot = {
            "alpha": float(alpha_sq),
            "support_gaps_m": {n: self.surf(self.support_geoms[n])[0] for n in support_names},
            "table_clearance_m": float(self.table_clearance()),
            "other_ball_min_m": float(min(
                np.linalg.norm(self.verts(g) - cfg.BALL_NOMINAL, axis=1).min() - self.ball_radius
                for g in self.hand_geoms if g not in self.support_geoms.values())),
        }
        pre = samples[0]
        last = samples[-1]
        gates = {
            "pregrasp_ball_clearance": bool(pre["min_hand_ball_m"] >= cfg.PREGRASP_BALL_MIN_M),
            "pregrasp_table_clearance": bool(pre["table_clearance_m"] >= cfg.PREGRASP_TABLE_MIN_M),
            "no_penetration": bool(all(s["min_hand_ball_m"] >= cfg.PATH_PENETRATION_MIN_M
                                       for s in samples)),
            "table_clearance": bool(all(s["table_clearance_m"] >= cfg.PATH_TABLE_MIN_M
                                        for s in samples)),
            "monotone_supports": bool(all(
                all(samples[i + 1]["support_gaps_m"][n] <= samples[i]["support_gaps_m"][n] + 5e-4
                    for n in support_names)
                for i in range(len(samples) - 1))),
            "overshoot_supports": bool(all(
                g >= cfg.OVERSHOOT_SUPPORT_MIN_M for g in overshoot["support_gaps_m"].values())),
            "overshoot_other_ball": bool(overshoot["other_ball_min_m"] >= cfg.OVERSHOOT_OTHER_MIN_M),
            "overshoot_table": bool(overshoot["table_clearance_m"] >= cfg.OVERSHOOT_TABLE_MIN_M),
        }
        failures = [k for k, ok in gates.items() if not ok]
        return {
            "family": family,
            "samples": samples,
            "overshoot": overshoot,
            "gates": gates,
            "failures": failures,
            "pass": bool(not failures),
        }

    # ── scan / selection / table ────────────────────────────────────────────

    def scan_tilts(self):
        rows = []
        for tilt in cfg.A0_TILT_SCAN_DEG:
            q_gi, gi_info = self.solve_two_finger(tilt)
            gi_gates = self.static_gates(q_gi, "GI")
            gi_path = self.closure_path(q_gi, "GI")
            gi_pass = bool(gi_gates["pass"] and gi_path["pass"])
            row_gi = {
                "family": "GI", "tilt_deg": float(tilt),
                "q17": q_gi.tolist(), "ik": gi_info,
                "static": gi_gates, "path": gi_path,
                "admissible": gi_pass,
            }
            rows.append(row_gi)

            q_gim, mid_info = self.solve_middle_stage(q_gi)
            gim_gates = self.static_gates(q_gim, "GIM")
            gim_path = self.closure_path(q_gim, "GIM")
            gim_pass = bool(gim_gates["pass"] and gim_path["pass"])
            row_gim = {
                "family": "GIM", "tilt_deg": float(tilt),
                "q17": q_gim.tolist(), "ik": mid_info,
                "static": gim_gates, "path": gim_path,
                "admissible": gim_pass,
            }
            rows.append(row_gim)

        per_tilt = {}
        for row in rows:
            if row["admissible"]:
                clearance = row["static"]["table_clearance_m"]
                per_tilt[row["tilt_deg"]] = max(per_tilt.get(row["tilt_deg"], -9.0), clearance)
        ranked = sorted(per_tilt.items(), key=lambda kv: (-kv[1], kv[0]))
        selected = sorted(t for t, _ in ranked[:2])
        return {
            "rows": rows,
            "admissible_tilt_clearance_m": {str(k): v for k, v in per_tilt.items()},
            "selected_tilts_deg": [float(t) for t in selected],
        }

    def build_candidate_table(self, scan, families=None, diagnostics=False):
        by_key = {(r["family"], r["tilt_deg"]): r for r in scan["rows"]}
        families = tuple(cfg.FAMILIES if families is None else families)
        candidates = []
        for family in families:
            for tilt in scan["selected_tilts_deg"]:
                row = by_key[(family, tilt)]
                q17 = np.array(row["q17"])
                q_arm = q17[:7]
                q_closed = q17[7:]
                self.apply(q17)
                mimic_closed = [float(self.d.qpos[a]) for a in self.mimic_qadr]
                for frac in cfg.CLOSURE_FRACTIONS:
                    q_cmd = cfg.HAND_OPEN + frac * (q_closed - cfg.HAND_OPEN)
                    self.apply(np.concatenate([q_arm, q_cmd]))
                    gaps = {n: self.surf(self.support_geoms[n])[0]
                            for n in row["static"]["supports"]}
                    # Teacher squeeze pose (contract R1): support fingers get the
                    # frozen OVERSHOOT on their own closure delta; non-support
                    # joints stay at the commanded fraction.
                    q_sq = np.array(q_cmd, dtype=float, copy=True)
                    sup = list(cfg.SUPPORT_ACTIVE_IDX)
                    q_sq[sup] = (cfg.HAND_OPEN[sup]
                                 + cfg.OVERSHOOT_FACTOR * frac
                                 * (q_closed[sup] - cfg.HAND_OPEN[sup]))
                    self.apply(np.concatenate([q_arm, q_sq]))
                    sq_gaps = {n: self.surf(self.support_geoms[n])[0]
                               for n in row["static"]["supports"]}
                    contact_capable = bool(all(
                        abs(g) <= cfg.CONTACT_CAPABLE_MAX_GAP_M
                        for g in sq_gaps.values()))
                    cid = "%s-%s-C%02d" % (family, tilt_tag(tilt),
                                           int(round(frac * 100)))
                    cand = {
                        "id": cid,
                        "family": family,
                        "tilt_deg": float(tilt),
                        "closure_fraction": float(frac),
                        "q_arm": q_arm.tolist(),
                        "q_hand_open": cfg.HAND_OPEN.tolist(),
                        "q_hand_closed": q_closed.tolist(),
                        "hand_mimic_closed": mimic_closed,
                        "static_feasible": bool(row["admissible"]),
                        "static_failures": list(row["static"]["failures"]) + list(row["path"]["failures"]),
                        "support_gaps_at_fraction_m": gaps,
                        "support_gaps_at_squeeze_m": sq_gaps,
                        "contact_capable": contact_capable,
                        "table_clearance_closed_m": row["static"]["table_clearance_m"],
                        "joint_margin_closed_rad": row["static"]["joint_margin_rad"],
                        "force_closure": row["static"]["force_closure"],
                    }
                    if diagnostics:
                        # R2 recording only: envelope share, contact elevation
                        # and the distance to the frozen in-hand centre, all
                        # measured at the commanded (alpha = fraction) pose.
                        cand["envelope"] = self.envelope_metrics(
                            np.concatenate([q_arm, q_cmd]), family)
                    candidates.append(cand)
        return candidates

    def envelope_metrics(self, q17, family):
        """Envelope / contact-elevation / in-hand distance diagnostics (R2).

        ``wrap_frac_m[name]`` is the share of that support dip's mesh vertices
        inside (ball radius + WRAP_BAND_M) in the applied pose, i.e. how much of
        the finger *wraps* the ball rather than touching it at one point.
        ``lower_wrap_frac_m[name]`` restricts that share to vertices below the
        ball equator, which is the quantity the user asked for (抓下半部分);
        ``equator_vertex_share_m`` is the share of the dip mesh below the
        equator regardless of distance.  All three are recorded, never gated.
        """
        q17 = np.asarray(q17, dtype=float)
        self.apply(q17)
        ball = cfg.BALL_NOMINAL
        wrap, low, below, elevs = {}, {}, {}, {}
        for name in support_names_for(family):
            gid = self.support_geoms[name]
            W = self.verts(gid)
            dist = np.linalg.norm(W - ball, axis=1)
            in_band = dist <= self.ball_radius + cfg.WRAP_BAND_M
            under = W[:, 2] < ball[2]
            wrap[name] = float(np.mean(in_band))
            low[name] = float(np.mean(in_band & under))
            below[name] = float(np.mean(under))
            _gap, point, _u = self.surf(gid)
            off = point - ball
            elevs[name] = float(np.degrees(np.arcsin(np.clip(
                float(off[2]) / max(float(np.linalg.norm(off)), 1e-12),
                -1.0, 1.0))))
        bip = self.ball_in_palm()
        center = np.asarray(cfg.IN_HAND_CENTER_M, dtype=float)
        return {
            "band_m": float(cfg.WRAP_BAND_M),
            "wrap_frac_m": wrap,
            "lower_wrap_frac_m": low,
            "equator_vertex_share_m": below,
            "support_elevation_deg": elevs,
            "min_support_elevation_deg": float(min(elevs.values())),
            "ball_in_palm_m": [float(x) for x in bip],
            "in_hand_dist_to_frozen_center_m": float(
                np.linalg.norm(bip - center)),
            "in_frozen_hand_region": bool(
                np.linalg.norm(bip - center) <= cfg.IN_HAND_RADIUS_M),
        }

    # ── Revision R2: enveloping wrap scan ───────────────────────────────────

    def scan_wrap(self):
        """Descending-tilt continuation scan for lower-hemisphere envelopes.

        Same residual, same gates, same closure path as ``scan_tilts``; only the
        tilt targets (0 and negative = contacts at/below the equator) and the
        deterministic warm start (the frozen v2 GI-T30 solution, then the
        previous, lower tilt) differ.  Contract 14.10 additionally allows an
        *explicit registered seed pose* per tilt: it changes how a pose is
        found, never how it is judged -- the seed is scored by the untouched
        ``static_gates``/``closure_path`` and the frozen residual cost at it is
        recorded for audit.  No RNG.
        """
        rows = []
        base, base_info = self.solve_two_finger(cfg.TILT_DEGREES[0])
        prev = np.asarray(base, dtype=float)
        prev_tilt = float(cfg.TILT_DEGREES[0])
        for tilt in cfg.WRAP_TILT_SCAN_DEG:
            q_gi, gi_info = self.solve_two_finger(
                tilt, seeds=(prev,) + tuple(cfg.IK_SEEDS))
            q_wrap, mid_info = self.solve_middle_stage(q_gi)
            chain_gates = self.static_gates(q_wrap, cfg.WRAP_FAMILY)
            chain_path = self.closure_path(q_wrap, cfg.WRAP_FAMILY)
            ik = dict(gi_info)
            ik.update(mid_info)
            ik.update({"warm_start_from_tilt_deg": prev_tilt,
                       "warm_start_is_frozen_v2_seed": bool(
                           prev_tilt == cfg.TILT_DEGREES[0])})
            row = {
                "family": cfg.WRAP_FAMILY, "tilt_deg": float(tilt),
                "q17": q_wrap.tolist(), "ik": ik,
                "static": chain_gates, "path": chain_path,
                "admissible": bool(chain_gates["pass"] and chain_path["pass"]),
                "solution_source": "frozen_ik_chain",
                "chain": {
                    "static_failures": list(chain_gates["failures"]),
                    "path_failures": list(chain_path["failures"]),
                    "table_clearance_m": chain_gates["table_clearance_m"],
                    "min_support_elevation_deg": min_support_elevation(
                        chain_gates),
                },
                "seed": None,
            }
            if not row["admissible"]:
                row["seed"] = self._wrap_seed_trial(float(tilt), row)
                if row["seed"].get("adopted"):
                    q_seed = np.array(row["seed"]["q17"], dtype=float)
                    gates = self.static_gates(q_seed, cfg.WRAP_FAMILY)
                    path = self.closure_path(q_seed, cfg.WRAP_FAMILY)
                    row.update({
                        "q17": q_seed.tolist(),
                        "static": gates, "path": path, "admissible": True,
                        "solution_source": "registered_seed",
                    })
                    row["ik"] = dict(ik, solution_source="registered_seed",
                                     label=row["seed"]["label"])
            rows.append(row)
            prev = q_gi
            prev_tilt = float(tilt)

        per_tilt = {}
        for row in rows:
            if row["admissible"]:
                clearance = row["static"]["table_clearance_m"]
                per_tilt[row["tilt_deg"]] = max(
                    per_tilt.get(row["tilt_deg"], -9.0), clearance)
        # Pre-registered R2 rule: the two LOWEST admissible tilts, tie-break on
        # the larger minimum table clearance.
        ranked = sorted(per_tilt.items(), key=lambda kv: (kv[0], -kv[1]))
        selected = sorted(t for t, _ in ranked[:2])
        return {
            "rows": rows,
            "admissible_tilt_clearance_m": {str(k): v for k, v in per_tilt.items()},
            "selected_tilts_deg": [float(t) for t in selected],
            "selection_rule": cfg.WRAP_TILT_SELECTION_RULE,
            "warm_start": {"family": "GI", "tilt_deg": float(cfg.TILT_DEGREES[0]),
                           "cost": float(base_info["cost"]),
                           "q17": [float(x) for x in base]},
        }

    def _wrap_seed_trial(self, tilt_deg, row):
        """Score registered wrap seed poses for one tilt (contract 14.10).

        The seed pose is judged by the unmodified frozen gates; only the frozen
        IK residual cost is reported for audit.  The first admissible seed in
        registration order is adopted.  Raises on a malformed literal.
        """
        out = {"tilt_deg": float(tilt_deg), "tried": [], "adopted": False,
               "label": None, "q17": None}
        for sd in cfg.WRAP_SEED_POSES:
            if abs(float(sd["tilt_deg"]) - float(tilt_deg)) > 1e-12:
                continue
            q_seed = np.array(sd["q17"], dtype=float)
            if q_seed.shape != (17,):
                raise ValueError("WRAP_SEED_POSES[%s] must hold 17 joint "
                                 "values, got %s" % (sd["label"], q_seed.shape))
            if np.any(~np.isfinite(q_seed)):
                raise ValueError("WRAP_SEED_POSES[%s] is not finite"
                                 % sd["label"])
            h_target = ((self.ball_radius + cfg.IK_SUPPORT_TARGET_M)
                        * np.sin(np.deg2rad(tilt_deg)))
            cost = float(np.linalg.norm(self._ik_residual("GI", h_target)(q_seed)))
            trial = {"label": sd["label"], "provenance": sd["provenance"],
                     "residual_cost_at_seed": cost,
                     "chain_residual_cost": row["ik"]["cost"]}
            gates = self.static_gates(q_seed, cfg.WRAP_FAMILY)
            path = self.closure_path(q_seed, cfg.WRAP_FAMILY)
            trial.update({
                "static_failures": list(gates["failures"]),
                "path_failures": list(path["failures"]),
                "table_clearance_m": gates["table_clearance_m"],
                "min_support_elevation_deg": min_support_elevation(gates),
                "admissible": bool(gates["pass"] and path["pass"]),
            })
            out["tried"].append(trial)
            if trial["admissible"] and not out["adopted"]:
                out.update({"adopted": True, "label": sd["label"],
                            "q17": q_seed.tolist()})
        return out

    def build_wrap_candidate_table(self, scan):
        return self.build_candidate_table(
            scan, families=(cfg.WRAP_FAMILY,), diagnostics=True)


# ── module-level helpers ────────────────────────────────────────────────────

def first_statically_feasible(candidates):
    for row in candidates:
        if row["static_feasible"]:
            return row
    return None


def contact_capable_candidates(candidates):
    """Revision R1 screen population, in frozen candidate-table order."""
    return [c for c in candidates
            if c["static_feasible"] and c["contact_capable"]]


def wrap_screen_population(candidates, max_size=2):
    """Revision R2 screen population (contract §14.4).

    WRAP family, statically feasible, contact-capable and at the *full* closure
    fraction (the envelope is deepest there), in frozen table order, capped at
    ``max_size`` candidates.
    """
    pop = [c for c in candidates
           if c["family"] == cfg.WRAP_FAMILY
           and c["static_feasible"] and c["contact_capable"]
           and abs(float(c["closure_fraction"]) - 1.0) <= 1e-12]
    return pop[:int(max_size)]
