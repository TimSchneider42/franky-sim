"""The two-robot MuJoCo scene and the geometry of the pattern."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from franky_sim.mujoco_simulator import MujocoSimulator

from .config import JuggleConfig
from .kinematics import TCP_OFFSET, ArmKinematics

MIRROR = np.array([-1, 1, -1, 1, -1, 1, -1])  # joint signs of the mirrored posture
SEED_Q = np.array([-0.92, 0.86, 1.05, -1.81, 1.76, 1.34, -1.47])  # throw posture of the robot at -y


@dataclass(frozen=True)
class ArmFrame:
    """Placement of a robot base in the world (both robots face +x, standing at +/- y)."""

    index: int
    position: np.ndarray

    @property
    def side(self) -> float:
        return float(np.sign(self.position[1]))

    def to_base(self, p_world: np.ndarray) -> np.ndarray:
        return np.asarray(p_world, dtype=float) - self.position


def arm_frames(cfg: JuggleConfig) -> list[ArmFrame]:
    return [
        ArmFrame(0, np.array([0.0, cfg.base_y, cfg.pedestal_height])),
        ArmFrame(1, np.array([0.0, -cfg.base_y, cfg.pedestal_height])),
    ]


def throw_dir(cfg: JuggleConfig, arm: ArmFrame) -> np.ndarray:
    """Unit vector of the throw: up and across towards the other arm."""
    return np.array([0.0, -arm.side * cfg.throw_vx, cfg.throw_vz]) / cfg.throw_speed


def hand_orientation(cfg: JuggleConfig, arm: ArmFrame) -> np.ndarray:
    """Hand axis along the throw direction (the incoming ball arrives along the opposite direction,
    straight into the pocket between the fingers); the fingers close along the viewing axis."""
    z = throw_dir(cfg, arm)
    y = np.array([1.0, 0.0, 0.0])
    return np.column_stack([np.cross(y, z), y, z])


def spots(cfg: JuggleConfig, arm: ArmFrame) -> tuple[np.ndarray, np.ndarray]:
    """Catch spot (outside of the base) and throw spot (inside), world frame."""
    s = arm.side
    catch = np.array(
        [
            cfg.hand_forward + s * cfg.depth_offset,
            s * (cfg.base_y + cfg.lane_offset),
            cfg.hand_height,
        ]
    )
    throw = np.array(
        [
            cfg.hand_forward - s * cfg.depth_offset,
            s * (cfg.base_y - cfg.lane_offset),
            cfg.hand_height,
        ]
    )
    return catch, throw


def key_configs(
    cfg: JuggleConfig, frames: list[ArmFrame], kin: ArmKinematics
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(q_throw, q_catch) per arm; the robot at +y is seeded with the mirror image of the other's
    solution."""
    configs = [None, None]
    for arm in sorted(frames, key=lambda a: a.side):
        seed = SEED_Q if arm.side < 0 else configs[1 - arm.index][0] * MIRROR
        catch, throw = spots(cfg, arm)
        rot = hand_orientation(cfg, arm)
        q_throw, r_t = kin.ik(arm.to_base(throw), rot, seed)
        q_catch, r_c = kin.ik(arm.to_base(catch), rot, q_throw)
        if max(r_t, r_c) > 1e-3:
            raise RuntimeError(f"arm {arm.index}: key poses are not reachable")
        configs[arm.index] = (q_throw, q_catch)
    return configs


def raise_simulator_limits(robot, cfg: JuggleConfig) -> None:
    """franky-sim clips torques and finger speed/force to the real hardware's limits, which are far
    too low for juggling; replace its torque interface and hand goal with scaled limits."""
    model, data = robot._BaseRobot__model, robot._BaseRobot__data
    lo = np.asarray(robot.torque_limit_low, dtype=float) * cfg.torque_scale
    hi = np.asarray(robot.torque_limit_high, dtype=float) * cfg.torque_scale

    def torque_control(torques, has_new_command: bool = True) -> None:
        tau = np.asarray(torques, dtype=float)
        robot._tracked_state_components["tau_J_d"].set(
            robot._BaseRobot__t, tau, call_observers=has_new_command
        )
        pin.computeGeneralizedGravity(model, data, np.array(robot._get_state().q))
        total = np.clip(tau + data.g, lo, hi)
        robot._applied_torques = total.copy()
        for i, dof in enumerate(robot._dof_addrs):
            robot._data.qfrc_applied[dof] = total[i]

    def set_hand_goal(width: float, velocity: float, force: float) -> None:
        robot._hand_goal_width = float(width)
        robot._hand_goal_velocity = min(float(velocity), cfg.finger_speed)
        robot._hand_goal_force = min(float(force), cfg.grip_force)

    robot.torque_control = torque_control
    robot.set_hand_goal = set_hand_goal
    robot._kp_hand = np.array([10000.0, 10000.0])
    robot._kv_hand = np.array([5.0, 5.0])


def build_scene(
    cfg: JuggleConfig, frames: list[ArmFrame], initial_q: list[np.ndarray], headless: bool
):
    sim = MujocoSimulator(enable_visualization=not headless, gravity=(0.0, 0.0, -cfg.gravity))
    friction = " ".join(str(f) for f in cfg.ball_friction)
    robots = []
    for arm in frames:
        robot = sim.add_robot(
            position=tuple(arm.position),
            initial_q=tuple(initial_q[arm.index]),
            initial_hand_width=2.0 * cfg.ball_radius + 0.002,
        )
        raise_simulator_limits(robot, cfg)
        robots.append(robot)
        for body in sim.worldbody[-1].iter("body"):
            name = body.get("name")
            if name == f"robot{arm.index}_hand":
                ET.SubElement(
                    body,
                    "site",
                    name=f"robot{arm.index}_tcp",
                    pos=f"0 0 {TCP_OFFSET}",
                    size="0.004",
                    rgba="0 0 0 0",
                )
            if name in (f"robot{arm.index}_left_finger", f"robot{arm.index}_right_finger"):
                # custom fingertip pads that clamp the ball at its equator
                ET.SubElement(
                    body,
                    "geom",
                    type="box",
                    size="0.015 0.004 0.015",
                    pos="0 0.0055 0.032",
                    rgba="0.15 0.15 0.15 1",
                    mass="0.005",
                    condim="6",
                    friction=friction,
                    solref="0.002 1",
                )

    option = sim.scene.find("option")
    option.set("cone", "elliptic")
    option.set("impratio", "10")
    option.set("noslip_iterations", "5")  # without it the held ball creeps down the tilted palm
    ET.SubElement(sim.scene.find("visual"), "global", azimuth="180", elevation="-12")
    ET.SubElement(
        sim.scene,
        "statistic",
        center=f"{cfg.hand_forward} 0 {cfg.hand_height + 0.3 * cfg.apex_height:.2f}",
        extent="2.4",
    )
    asset = sim.scene.find("asset")
    for i, rgb in enumerate(cfg.ball_colors[: cfg.n_balls]):
        ET.SubElement(
            asset,
            "material",
            name=f"ball{i}",
            rgba=f"{rgb[0]} {rgb[1]} {rgb[2]} 1",
            specular="1.0",
            shininess="0.8",
        )
        body = ET.SubElement(sim.worldbody, "body", name=f"ball{i}", pos=f"0 0 {1.0 + 0.1 * i}")
        ET.SubElement(body, "freejoint", name=f"ball{i}_joint")
        ET.SubElement(
            body,
            "geom",
            name=f"ball{i}_geom",
            type="sphere",
            size=f"{cfg.ball_radius}",
            mass=f"{cfg.ball_mass}",
            material=f"ball{i}",
            condim="6",
            friction=friction,
            solref="0.002 1",
        )
    ET.SubElement(asset, "material", name="pedestal", rgba="0.32 0.33 0.37 1")
    h = cfg.pedestal_height
    for arm in frames:
        ET.SubElement(
            sim.worldbody,
            "geom",
            type="cylinder",
            size=f"0.17 {h / 2:.4f}",
            pos=f"{arm.position[0]} {arm.position[1]} {h / 2:.4f}",
            material="pedestal",
        )
    return sim, robots
