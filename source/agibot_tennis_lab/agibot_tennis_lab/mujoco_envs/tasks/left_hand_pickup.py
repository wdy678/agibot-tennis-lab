"""Left-hand tabletop pickup environment skeleton (numpy API, no rsl_rl).

Scope: A0 skeleton frozen before any research episode.  It provides
reset/step/state/contact monitoring used by the A0 audits and by the later
scripted teacher.  It deliberately does not implement rewards, a teacher or a
policy observation layout; those are Stage B/C work.

Invariants enforced here (contract §7):

* ``reset`` is the only method that writes the toss-ball qpos/qvel.  ``step``
  writes only ``data.ctrl`` and calls ``mj_step``.
* The ball is a free body; no equality, weld, mocap, applied force or hidden
  support is created at runtime.
* Actions are ``[q_arm(7), closure_fraction(1)]``; the finger command is the
  frozen linear closure path from ``HAND_OPEN`` to the candidate closed pose.
"""

from __future__ import annotations

import numpy as np
import mujoco

from . import left_hand_pickup_cfg as cfg


class LeftHandPickupEnv:
    ACTION_DIM = 8  # 7 left-arm joint targets + 1 closure fraction

    def __init__(self, scene_path=None, grasp=None):
        self.model = mujoco.MjModel.from_xml_path(str(scene_path or cfg.SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        m = self.model

        def jid(name):
            return int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name))

        def qadr(name):
            return int(m.jnt_qposadr[jid(name)])

        def dadr(name):
            return int(m.jnt_dofadr[jid(name)])

        self.arm_joint_ids = [jid(n) for n in cfg.ARM_JOINTS]
        self.arm_qadr = [qadr(n) for n in cfg.ARM_JOINTS]
        self.arm_dadr = [dadr(n) for n in cfg.ARM_JOINTS]
        self.hand_joint_ids = [jid(n) for n in cfg.HAND_ACTIVE_JOINTS]
        self.hand_qadr = [qadr(n) for n in cfg.HAND_ACTIVE_JOINTS]
        self.hand_dadr = [dadr(n) for n in cfg.HAND_ACTIVE_JOINTS]
        self.mimic_qadr = [qadr(n) for n, _, _ in cfg.HAND_MIMIC]

        self.arm_act = [self._actuator_for_joint(j) for j in self.arm_joint_ids]
        self.hand_act = [self._actuator_for_joint(j) for j in self.hand_joint_ids]
        self.arm_range = np.array([m.jnt_range[j] for j in self.arm_joint_ids])
        self.hand_range = np.array([m.jnt_range[j] for j in self.hand_joint_ids])

        self.ball_body = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg.BALL_BODY))
        self.ball_joint = int(m.body_jntadr[self.ball_body])
        self.ball_qadr = int(m.jnt_qposadr[self.ball_joint])
        self.ball_dadr = int(m.jnt_dofadr[self.ball_joint])
        self.ball_geom = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cfg.BALL_BODY))
        self.ball_radius = float(m.geom_size[self.ball_geom][0])

        self.table_body = int(mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "pingpong_table"))
        self.table_geoms = {g for g in range(m.ngeom)
                            if m.geom_bodyid[g] == self.table_body}

        self.support_body_ids = {
            "thumb": int(mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, cfg.MONITOR_REQUIRED_SUPPORT["thumb"][0])),
            "opposing": tuple(
                int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b))
                for b in cfg.MONITOR_REQUIRED_SUPPORT["opposing"]),
        }
        self.palm_body = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg.PALM_BODY))

        # Left-hand / left-arm robot body set and parent map for self-contact.
        self.left_hand_bodies = set()
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if name and (name.startswith("L_") or name == cfg.HAND_BASE_BODY):
                self.left_hand_bodies.add(b)
        self.left_arm_bodies = set()
        for name in ("left_shoulder_pitch_Link", "left_shoulder_roll_Link",
                     "left_shoulder_yaw_Link", "left_elbow_Link",
                     "left_wrist_roll_Link", "left_wrist_pitch_Link",
                     "left_wrist_yaw_Link"):
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name))
            if bid >= 0:
                self.left_arm_bodies.add(bid)
        self.robot_bodies = {b for b in range(m.nbody)
                             if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
                             and m.body_rootid[b] == m.body_rootid[1]}

        self._closed_hand_q = None
        if grasp is not None:
            self.set_grasp(grasp)

        self._default_qpos = m.key_qpos[0].copy()
        self._scripted_ctrl = np.zeros(m.nu)
        for aid in range(m.nu):
            jnt = int(m.actuator_trnid[aid, 0])
            self._scripted_ctrl[aid] = self._default_qpos[int(m.jnt_qposadr[jnt])]

        self._step_count = 0
        self.reset()

    # ── setup helpers ───────────────────────────────────────────────────────

    def _actuator_for_joint(self, joint_id):
        for aid in range(self.model.nu):
            if self.model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT \
                    and int(self.model.actuator_trnid[aid, 0]) == joint_id:
                return int(aid)
        raise RuntimeError("no actuator for joint id %d" % joint_id)

    def set_grasp(self, grasp):
        """Attach a frozen candidate row; closure interpolates to its closed pose."""
        q_closed = np.asarray(grasp["q_hand_closed"], dtype=float)
        if q_closed.shape != (len(cfg.HAND_ACTIVE_JOINTS),):
            raise ValueError("q_hand_closed must have 10 entries")
        self._closed_hand_q = q_closed

    # ── reset (the only ball writer) ────────────────────────────────────────

    def reset(self, ball_offset_xy=(0.0, 0.0), arm_jitter=None):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self._seed_arm_start(arm_jitter)
        self._reset_ball_pose(ball_offset_xy)
        self.data.ctrl[:] = self._scripted_ctrl
        self._write_hand_command(cfg.HAND_OPEN)
        self.data.ctrl[self.arm_act] = self.data.qpos[self.arm_qadr]
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._observation(), self._info()

    def _seed_arm_start(self, arm_jitter):
        if arm_jitter is None:
            return
        jitter = np.asarray(arm_jitter, dtype=float)
        if jitter.shape != (len(cfg.ARM_JOINTS),):
            raise ValueError("arm_jitter must have 7 entries")
        for adr, j in zip(self.arm_qadr, jitter):
            self.data.qpos[adr] += float(j)

    def _reset_ball_pose(self, ball_offset_xy):
        offset = np.asarray(ball_offset_xy, dtype=float)
        if offset.shape != (2,):
            raise ValueError("ball_offset_xy must have 2 entries")
        pose = np.concatenate([cfg.BALL_NOMINAL + np.array([offset[0], offset[1], 0.0]),
                               np.array([1.0, 0.0, 0.0, 0.0])])
        self.data.qpos[self.ball_qadr:self.ball_qadr + 7] = pose
        self.data.qvel[self.ball_dadr:self.ball_dadr + 6] = 0.0

    # ── step (only ctrl writes + mj_step) ──────────────────────────────────

    def _write_hand_command(self, q_hand):
        self.data.ctrl[self.hand_act] = np.clip(q_hand, self.hand_range[:, 0],
                                                self.hand_range[:, 1])

    def step(self, action):
        action = np.asarray(action, dtype=float).reshape(-1)
        if action.shape != (self.ACTION_DIM,):
            raise ValueError("action must have %d entries" % self.ACTION_DIM)
        if not np.all(np.isfinite(action)):
            raise ValueError("non-finite action")
        q_arm = np.clip(action[:7], self.arm_range[:, 0], self.arm_range[:, 1])
        alpha = float(np.clip(action[7], 0.0, 1.0))
        if self._closed_hand_q is None:
            q_hand = cfg.HAND_OPEN
        else:
            q_hand = cfg.HAND_OPEN + alpha * (self._closed_hand_q - cfg.HAND_OPEN)
        self.data.ctrl[self.arm_act] = q_arm
        self._write_hand_command(q_hand)
        for _ in range(cfg.DECIMATION):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        done = self._step_count >= cfg.MAX_EPISODE_STEPS
        return self._observation(), {**self._info(), "done": done,
                                     "step": self._step_count}

    # ── state / monitoring ─────────────────────────────────────────────────

    def _contact_flags(self):
        flags = {
            "ball_table": False,
            "thumb_support": False,
            "opposing_support": False,
            "ball_hand_penetration_m": 0.0,
            "forbidden_contact": False,
            "forbidden_penetration_m": 0.0,
        }
        d = self.data
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            dist = float(con.dist)
            involves_ball = self.ball_geom in (g1, g2)
            other_body = b2 if g1 == self.ball_geom else b1
            if involves_ball:
                if other_body == self.table_body:
                    flags["ball_table"] = True
                if other_body == self.support_body_ids["thumb"]:
                    flags["thumb_support"] = True
                if other_body in self.support_body_ids["opposing"]:
                    flags["opposing_support"] = True
                flags["ball_hand_penetration_m"] = max(
                    flags["ball_hand_penetration_m"], max(0.0, -dist))
                if other_body in self.robot_bodies and \
                        other_body not in self.left_hand_bodies:
                    flags["forbidden_contact"] = True
                    flags["forbidden_penetration_m"] = max(
                        flags["forbidden_penetration_m"], max(0.0, -dist))
            else:
                if b1 == self.table_body or b2 == self.table_body:
                    other = b2 if b1 == self.table_body else b1
                    if other in self.robot_bodies:
                        flags["forbidden_contact"] = True
                        flags["forbidden_penetration_m"] = max(
                            flags["forbidden_penetration_m"], max(0.0, -dist))
                elif b1 in self.left_hand_bodies and b2 in self.left_hand_bodies:
                    parent = self.model.body_parentid
                    if not (parent[b1] == b2 or parent[b2] == b1):
                        flags["forbidden_contact"] = True
                        flags["forbidden_penetration_m"] = max(
                            flags["forbidden_penetration_m"], max(0.0, -dist))
        return flags

    def get_full_state(self):
        d = self.data
        flags = self._contact_flags()
        R = d.xmat[self.palm_body].reshape(3, 3)
        ball_pos = d.qpos[self.ball_qadr:self.ball_qadr + 3].copy()
        ball_quat = d.qpos[self.ball_qadr + 3:self.ball_qadr + 7].copy()
        ball_vel = d.qvel[self.ball_dadr:self.ball_dadr + 3].copy()
        ball_w = d.qvel[self.ball_dadr + 3:self.ball_dadr + 6].copy()
        palm_pos = d.xpos[self.palm_body].copy()
        palm_quat = d.xquat[self.palm_body].copy()
        return {
            "sim_time_s": float(d.time),
            "pelvis_pose": np.concatenate([d.qpos[0:3], d.qpos[3:7]]).copy(),
            "arm_q": d.qpos[self.arm_qadr].copy(),
            "arm_qdot": d.qvel[self.arm_dadr].copy(),
            "hand_q": d.qpos[self.hand_qadr].copy(),
            "hand_qdot": d.qvel[self.hand_dadr].copy(),
            "hand_mimic_q": d.qpos[self.mimic_qadr].copy(),
            "ball_pose": np.concatenate([ball_pos, ball_quat]),
            "ball_linvel": ball_vel,
            "ball_angvel": ball_w,
            "palm_pose": np.concatenate([palm_pos, palm_quat]),
            "ball_in_palm": R.T @ (ball_pos - palm_pos),
            "ball_palm_rel_pos": ball_pos - palm_pos,
            # The palm is welded to the fixed pelvis, so its linear velocity is
            # zero and the relative velocity equals the ball velocity.
            "ball_palm_rel_vel": ball_vel.copy(),
            "ball_bottom_z": float(ball_pos[2] - self.ball_radius),
            "contacts": flags,
            "joint_limit_violation": bool(self._joint_limit_violation()),
            "nan_state": bool(not np.all(np.isfinite(d.qpos))),
        }

    def _joint_limit_violation(self, tol=1e-6):
        q = self.data.qpos
        for jid_ in self.arm_joint_ids + self.hand_joint_ids:
            lo, hi = self.model.jnt_range[jid_]
            v = q[int(self.model.jnt_qposadr[jid_])]
            if v < lo - tol or v > hi + tol:
                return True
        return False

    def _observation(self):
        """Provisional state vector; the policy obs layout is frozen in Stage C."""
        s = self.get_full_state()
        return np.concatenate([
            s["arm_q"], s["hand_q"], s["ball_in_palm"],
            s["ball_linvel"], [s["ball_bottom_z"] - cfg.TABLE_TOP_Z],
            [min(self._step_count * cfg.CONTROL_DT / cfg.EPISODE_LENGTH_S, 1.0)],
        ])

    def _info(self):
        s = self.get_full_state()
        return {
            "sim_time_s": s["sim_time_s"],
            "ball_bottom_z": s["ball_bottom_z"],
            "ball_table": s["contacts"]["ball_table"],
            "thumb_support": s["contacts"]["thumb_support"],
            "opposing_support": s["contacts"]["opposing_support"],
            "forbidden_contact": s["contacts"]["forbidden_contact"],
            "forbidden_penetration_m": s["contacts"]["forbidden_penetration_m"],
            "ball_hand_penetration_m": s["contacts"]["ball_hand_penetration_m"],
            "joint_limit_violation": s["joint_limit_violation"],
            "nan_state": s["nan_state"],
        }
