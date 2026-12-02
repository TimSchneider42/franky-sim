"""Kinematics of one FR3 in its base frame (both arms use the same model, one instance per
thread)."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pinocchio as pin

from franky_sim.mujoco_simulator import MujocoSimulator

TCP_OFFSET = 0.1034  # hand frame -> TCP between the finger tips (franky's default)
JOINT_VELOCITY_LIMITS = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])


class ArmKinematics:
    def __init__(self):
        sim = MujocoSimulator()
        sim.add_robot(position=(0.0, 0.0, 0.0))
        for body in sim.worldbody[-1].iter("body"):
            if body.get("name") == "robot0_hand":
                ET.SubElement(
                    body, "site", name="robot0_tcp", pos=f"0 0 {TCP_OFFSET}", size="0.004"
                )
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(sim.scene, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "robot0_tcp")
        joints = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_fr3_joint{j}")
            for j in range(1, 8)
        ]
        self.qpos_addrs = [int(self.model.jnt_qposadr[j]) for j in joints]
        self.dof_addrs = [int(self.model.jnt_dofadr[j]) for j in joints]
        self.lower = self.model.jnt_range[joints, 0]
        self.upper = self.model.jnt_range[joints, 1]

    def margin(self, q: np.ndarray) -> float:
        """Distance of the configuration to the nearest joint limit."""
        return float(np.min(np.minimum(q - self.lower, self.upper - q)))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qpos_addrs] = q
        mujoco.mj_kinematics(self.model, self.data)
        return (
            self.data.site_xpos[self.site].copy(),
            self.data.site_xmat[self.site].reshape(3, 3).copy(),
        )

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """6x7 TCP Jacobian [linear; angular]."""
        self.data.qpos[self.qpos_addrs] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
        return np.vstack([jacp[:, self.dof_addrs], jacr[:, self.dof_addrs]])

    def ik(
        self, pos: np.ndarray, rot: np.ndarray, seed: np.ndarray, rot_weight: float = 0.5
    ) -> tuple[np.ndarray, float]:
        """Damped least-squares IK; returns the configuration and the position residual."""
        lo, hi = self.lower, self.upper
        q = np.clip(np.array(seed, dtype=float), lo + 0.05, hi - 0.05)
        err = np.zeros(6)
        for _ in range(300):
            p, R = self.fk(q)
            err[:3] = pos - p
            err[3:] = rot_weight * pin.log3(rot @ R.T)
            if np.linalg.norm(err[:3]) < 1e-5 and np.linalg.norm(err[3:]) < 1e-4 * rot_weight:
                break
            J = self.jacobian(q)
            J[3:] *= rot_weight
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
            step = min(1.0, 0.3 / (np.linalg.norm(dq) + 1e-9))
            q = np.clip(q + step * dq, lo + 0.02, hi - 0.02)
        return q, float(np.linalg.norm(pos - self.fk(q)[0]))

    def joint_velocity_for(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Joint velocities moving the TCP with linear velocity ``v`` and no rotation."""
        W = np.diag(JOINT_VELOCITY_LIMITS)
        Jw = self.jacobian(q) @ W
        twist = np.concatenate([v, np.zeros(3)])
        return W @ (Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-6 * np.eye(6), twist))

    def joint_acceleration_for(self, q: np.ndarray, dq: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Joint accelerations giving TCP acceleration ``a`` and no angular acceleration."""
        eps = 1e-5
        J = self.jacobian(q)
        jdot_dq = (self.jacobian(q + eps * dq) - J) @ dq / eps
        W = np.diag(JOINT_VELOCITY_LIMITS)
        Jw = J @ W
        target = np.concatenate([a, np.zeros(3)]) - jdot_dq
        return W @ (Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-6 * np.eye(6), target))
