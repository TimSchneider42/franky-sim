"""One franky client per arm.  The arm streams a joint impedance reference (position, velocity
and an inverse-dynamics feed-forward torque) at 1 kHz; the reference is a chain of quintic joint
polynomials that meets the incoming ball, carries it through the scoop and passes the throw pose at
throw velocity."""

import math
import threading
import time

import franky
import numpy as np
import pinocchio as pin

from .config import JuggleConfig
from .kinematics import ArmKinematics
from .referee import Referee
from .scene import ArmFrame, hand_orientation, spots, throw_dir


def quintic(p0, v0, a0, p1, v1, a1, T):
    """Coefficients of the polynomial with the given boundary position/velocity/acceleration."""
    p0, v0, a0, p1, v1, a1 = (np.asarray(x, dtype=float) for x in (p0, v0, a0, p1, v1, a1))
    c0, c1, c2 = p0, v0, 0.5 * a0
    d = p1 - c0 - c1 * T - c2 * T**2
    dv = v1 - c1 - 2.0 * c2 * T
    da = a1 - 2.0 * c2
    c3 = (10.0 * d - 4.0 * dv * T + 0.5 * da * T**2) / T**3
    c4 = (-15.0 * d + 7.0 * dv * T - da * T**2) / T**4
    c5 = (6.0 * d - 3.0 * dv * T + 0.5 * da * T**2) / T**5
    return np.stack([c0, c1, c2, c3, c4, c5], axis=1)


class Trajectory:
    """Piecewise quintic joint trajectory; holds the final position after the last segment."""

    def __init__(self, t0: float, q0, dq0=None, ddq0=None):
        self.t0 = t0
        self.q0 = np.asarray(q0, dtype=float)
        self.dq0 = np.zeros(7) if dq0 is None else np.asarray(dq0, dtype=float)
        self.ddq0 = np.zeros(7) if ddq0 is None else np.asarray(ddq0, dtype=float)
        self.segments: list[tuple[float, float, np.ndarray]] = (
            []
        )  # (start time, duration, coefficients)

    @staticmethod
    def evaluate(c: np.ndarray, s: float):
        q = c @ np.array([1.0, s, s**2, s**3, s**4, s**5])
        dq = c @ np.array([0.0, 1.0, 2 * s, 3 * s**2, 4 * s**3, 5 * s**4])
        ddq = c @ np.array([0.0, 0.0, 2.0, 6 * s, 12 * s**2, 20 * s**3])
        return q, dq, ddq

    @property
    def end_time(self) -> float:
        return self.segments[-1][0] + self.segments[-1][1] if self.segments else self.t0

    def end_state(self):
        if not self.segments:
            return self.q0, self.dq0, self.ddq0
        _, T, c = self.segments[-1]
        return self.evaluate(c, T)

    def add(self, q1, dq1=None, duration: float = 0.1, ddq1=None) -> None:
        q, dq, ddq = self.end_state()
        dq1 = np.zeros(7) if dq1 is None else dq1
        ddq1 = np.zeros(7) if ddq1 is None else ddq1
        self.segments.append(
            (self.end_time, duration, quintic(q, dq, ddq, q1, dq1, ddq1, duration))
        )

    def state_at(self, t: float):
        if t <= self.t0 or not self.segments:
            return self.q0, self.dq0, self.ddq0
        for ts, T, c in self.segments:
            if t < ts + T:
                return self.evaluate(c, t - ts)
        return (
            self.evaluate(self.segments[-1][2], self.segments[-1][1])[0],
            np.zeros(7),
            np.zeros(7),
        )


class ArmController(threading.Thread):
    def __init__(
        self,
        cfg: JuggleConfig,
        frame: ArmFrame,
        hostname: str,
        referee: Referee,
        q_throw,
        q_catch,
        log=print,
    ):
        super().__init__(daemon=True, name=f"arm{frame.index}")
        self.cfg, self.frame, self.index, self.hostname, self.referee, self.log = (
            cfg,
            frame,
            frame.index,
            hostname,
            referee,
            log,
        )
        self.kin = (
            ArmKinematics()
        )  # one model per thread: the IK and Jacobians write into its MjData
        self.hand = referee.hands[self.index]
        self.stop_event = threading.Event()
        self.robot: franky.Robot | None = None
        self.motion: franky.JointImpedanceTrackingMotion | None = None

        # feed-forward: the simulator's pinocchio model plus the MuJoCo joint properties it does not
        # know
        robot = referee.robots[self.index]
        self.pin_model = robot._BaseRobot__model
        self.pin_data = pin.Data(self.pin_model)
        dofs = list(robot._dof_addrs)
        self.armature = referee.model.dof_armature[dofs].copy()
        self.joint_damping = referee.model.dof_damping[dofs].copy()
        self.joint_friction = referee.model.dof_frictionloss[dofs].copy()

        self.catch_spot, self.throw_spot = spots(cfg, frame)
        partner = ArmFrame(
            1 - self.index, frame.position * np.array([1.0, -1.0, 1.0])
        )  # the other arm mirrors this one
        self.partner_catch_spot = spots(cfg, partner)[0]
        self.n = throw_dir(
            cfg, frame
        )  # unit throw direction (the base frames are aligned with the world)
        self.rot = hand_orientation(cfg, frame)
        self.q_throw, self.q_catch = q_throw, q_catch
        self.p_throw = self.kin.fk(q_throw)[0]
        self.q_scoop = self.swing_config(-cfg.runup)
        self.q_follow = self.swing_config(cfg.follow_distance)
        self.v_target = cfg.throw_speed * self.n
        self.v_cmd = self.v_target + np.array(
            [-0.1, 0.0, 0.0]
        )  # commanded release velocity, adapted from the landing errors

    def swing_config(self, offset: float) -> np.ndarray:
        q, res = self.kin.ik(self.p_throw + offset * self.n, self.rot, self.q_throw)
        if res > 1e-3 or self.kin.margin(q) < 0.1:
            raise RuntimeError(
                f"arm {self.index}: swing pose {offset:+.2f} m along the throw is not reachable"
            )
        return q

    def feedforward(self, q, dq, ddq) -> np.ndarray:
        """Inertial torque of the reference plus joint friction (franky adds Coriolis, the simulator
        gravity)."""
        inertial = pin.rnea(self.pin_model, self.pin_data, q, dq, ddq) - pin.nonLinearEffects(
            self.pin_model, self.pin_data, q, dq
        )
        return (
            inertial
            + self.armature * ddq
            + self.joint_damping * dq
            + self.joint_friction * np.tanh(dq / 0.05)
        )

    def predict_landing(self, pos, vel) -> tuple[np.ndarray, float]:
        """Where and when the ball crosses the catch height on its way down."""
        g = self.cfg.gravity
        disc = vel[2] ** 2 - 2.0 * g * (self.catch_spot[2] - pos[2])
        t = max(vel[2] / g, 0.0) if disc < 0.0 else (vel[2] + math.sqrt(disc)) / g
        land = pos + vel * t
        land[2] = self.catch_spot[2]
        return land, t

    def landing_config(self, ball, q_seed, current=None):
        """Landing point of the ball, matching catch configuration and arrival time; None if
        unchanged or unreachable."""
        if ball is None:
            return None
        pos, vel = self.referee.ball_state(ball)
        land, t_land = self.predict_landing(pos, vel)
        land[0] = np.clip(land[0], self.catch_spot[0] - 0.25, self.catch_spot[0] + 0.25)
        land[1] = np.clip(land[1], self.catch_spot[1] - 0.2, self.catch_spot[1] + 0.2)
        if current is not None and np.linalg.norm(land - current) <= 0.004:
            return None
        tcp = self.frame.to_base(land + self.cfg.palm_offset * self.n)
        q, res = self.kin.ik(tcp, self.rot, q_seed)
        if res > 1e-3:
            q, res = self.kin.ik(tcp, self.rot, q_seed, rot_weight=0.05)
        if res > 1e-3 or self.kin.margin(q) < 0.05:
            return None
        return land, q, self.referee.t + t_land

    def next_throw_time(self, now: float) -> float:
        period = 2.0 * self.cfg.beat
        t0 = self.cfg.first_throw_time + self.index * self.cfg.beat
        return t0 + max(math.ceil((now + 0.25 - t0) / period), 0) * period

    def add_runup(self, traj: Trajectory, tau: float) -> None:
        """Straight run-up from the scoop point to the throw pose on the beat, sampled at IK points
        so the hand keeps its orientation while the palm accelerates the ball."""
        v = np.linalg.norm(self.v_cmd)
        u = self.v_cmd / v
        T = max(tau - traj.end_time, 0.03)
        profile = quintic([0.0], [0.3 * v], [0.0], [self.cfg.runup], [v], [0.0], T)
        seed, k = self.q_scoop, 4
        for i in range(1, k + 1):
            s, sd, sdd = (float(x[0]) for x in Trajectory.evaluate(profile, T * i / k))
            q = (
                self.q_throw
                if i == k
                else self.kin.ik(self.p_throw - (self.cfg.runup - s) * u, self.rot, seed)[0]
            )
            dq = self.kin.joint_velocity_for(q, sd * u)
            traj.add(q, dq, T / k, self.kin.joint_acceleration_for(q, dq, sdd * u))
            seed = q

    def add_follow_through(self, traj: Trajectory) -> None:
        v = np.linalg.norm(self.v_cmd)
        u = self.v_cmd / v
        duration = 2.0 * self.cfg.follow_distance / (1.5 * v)
        q_mid = self.kin.ik(
            self.p_throw + 0.5 * self.cfg.follow_distance * u, self.rot, self.q_throw
        )[0]
        traj.add(q_mid, self.kin.joint_velocity_for(q_mid, 0.78 * v * u), 0.44 * duration)
        traj.add(
            self.q_follow, self.kin.joint_velocity_for(self.q_follow, 0.5 * v * u), 0.56 * duration
        )

    def plan_cycle(
        self, t: float, traj: Trajectory, q_land, t_arrive: float, tau: float, follow_through: bool
    ) -> Trajectory:
        """Continue the reference: follow through, meet the ball at its landing configuration when
        it arrives, retreat straight while the fingers close, curve to the scoop, run up and throw
        on the beat."""
        cfg = self.cfg
        new = Trajectory(t, *traj.state_at(t))
        if follow_through:
            self.add_follow_through(new)
        new.add(
            q_land,
            self.kin.joint_velocity_for(q_land, -cfg.retreat_speed * self.n),
            max(t_arrive - new.end_time, 0.03),
        )
        p_retreat = self.kin.fk(q_land)[0] - 0.75 * cfg.retreat_speed * cfg.retreat_time * self.n
        q_retreat, res = self.kin.ik(p_retreat, self.rot, q_land)
        if res < 1e-3 and self.kin.margin(q_retreat) > 0.05:
            new.add(
                q_retreat,
                self.kin.joint_velocity_for(q_retreat, -0.5 * cfg.retreat_speed * self.n),
                cfg.retreat_time,
            )
        d_runup = 2.0 * cfg.runup / (1.3 * np.linalg.norm(self.v_cmd))
        new.add(
            self.q_scoop,
            self.kin.joint_velocity_for(self.q_scoop, 0.3 * self.v_cmd),
            max(tau - d_runup - new.end_time, 0.05),
        )
        self.add_runup(new, tau)
        new.add(self.q_follow, None, 0.12)
        return new

    def update_release_velocity(self) -> None:
        """Feed the landing error of the last throw back into the commanded release velocity."""
        hand, cfg = self.hand, self.cfg
        land, _ = self.predict_landing(hand.last_release_position, hand.last_release_velocity)
        err = self.partner_catch_spot - land
        if (
            hand.last_release_velocity @ self.v_target < 0.3 * cfg.throw_speed**2
            or np.linalg.norm(err[:2]) > 0.5
        ):
            return
        corr = np.array(
            [
                err[0] / cfg.flight_time,
                err[1] / cfg.flight_time,
                self.v_target[2] - hand.last_release_velocity[2],
            ]
        )
        v_cmd = self.v_cmd + 0.25 * corr
        self.v_cmd = np.clip(
            v_cmd, self.v_target - 0.25 * cfg.throw_speed, self.v_target + 0.25 * cfg.throw_speed
        )

    def connect(self) -> None:
        for _ in range(200):
            try:
                self.robot = franky.Robot(
                    self.hostname, realtime_config=franky.RealtimeConfig.Ignore
                )
                break
            except Exception:
                time.sleep(0.05)
        else:
            raise RuntimeError(f"arm {self.index}: could not connect to {self.hostname}")
        self.motion = franky.JointImpedanceTrackingMotion(
            stiffness=[self.cfg.stiffness] * 7, compensate_coriolis=True, max_delta_tau=1e6
        )
        self.motion.set_reference(franky.JointReference(q=self.q_catch))
        self.robot.move(self.motion, asynchronous=True)

    def run(self) -> None:
        try:
            self.connect()
            self.control_loop()
        except Exception as e:
            self.log(f"arm {self.index} failed: {e!r}")
        finally:
            if self.robot is not None:
                self.robot.stop()
                self.robot = self.motion = None  # disconnect while the simulator is still running

    def control_loop(self) -> None:
        cfg, ref, hand = self.cfg, self.referee, self.hand
        t = ref.t
        tau = self.next_throw_time(t)
        traj = Trajectory(t, self.q_catch)
        traj.add(
            self.q_scoop,
            self.kin.joint_velocity_for(self.q_scoop, 0.3 * self.v_cmd),
            max(tau - 2.0 * cfg.runup / (1.3 * np.linalg.norm(self.v_cmd)) - t, 0.05),
        )
        self.add_runup(traj, tau)
        traj.add(self.q_follow, None, 0.12)
        ref.schedule_open(self.index, tau - cfg.release_lead)
        target, q_seed, t_arrive = self.catch_spot, self.q_catch, tau + cfg.empty_time
        last_update = 0.0
        while not self.stop_event.is_set():
            t = ref.t
            q, dq, ddq = traj.state_at(t)
            self.motion.set_reference(
                franky.JointReference(q=q, dq=dq, tau_ff=self.feedforward(q, dq, ddq))
            )

            if hand.released_event.is_set() or t > tau + 0.15:
                thrown = hand.released_event.is_set()
                hand.released_event.clear()
                if thrown:
                    self.update_release_velocity()
                ref.arm_catch(self.index, after=t + 0.03)
                tau += 2.0 * cfg.beat
                target, q_seed, t_arrive = self.catch_spot, self.q_catch, tau - cfg.dwell_time
                planned = self.landing_config(ref.incoming_ball(self.index), q_seed)
                if planned is not None:
                    target, q_seed, t_arrive = planned
                traj = self.plan_cycle(t, traj, q_seed, t_arrive, tau, follow_through=thrown)
                ref.schedule_open(self.index, tau - cfg.release_lead)
                last_update = t
            elif hand.held_ball is None and t < t_arrive - 0.02 and t - last_update > 0.02:
                planned = self.landing_config(ref.incoming_ball(self.index), q_seed, current=target)
                if planned is not None:
                    target, q_seed, t_arrive = planned
                    traj = self.plan_cycle(t, traj, q_seed, t_arrive, tau, follow_through=False)
                    last_update = t
            time.sleep(0.0004)
