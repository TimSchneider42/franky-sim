"""Watches the balls inside the simulation loop: feeds the initial balls, detects catches, opens the
fingers for the throws and counts drops.  The arm controllers talk to it through a few flags."""

import math
import threading
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .config import JuggleConfig


@dataclass
class Hand:
    index: int
    tcp_site: int
    held_ball: int | None = None
    catch_armed: bool = False
    catch_after: float = 0.0
    settle_until: float = 0.0
    open_at: float | None = None
    opened_at: float | None = None
    released_event: threading.Event = field(default_factory=threading.Event)
    last_release_ball: int | None = None
    last_release_time: float = -1.0
    last_release_position: np.ndarray | None = None
    last_release_velocity: np.ndarray | None = None


class Referee:
    def __init__(self, cfg: JuggleConfig, sim, robots, log=print):
        self.cfg = cfg
        self.robots = robots
        self.log = log
        self.model: mujoco.MjModel = sim.model
        self.data: mujoco.MjData = sim.data
        self.t = 0.0
        self.hands = [
            Hand(i, mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"robot{i}_tcp"))
            for i in range(len(robots))
        ]
        joints = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"ball{i}_joint")
            for i in range(cfg.n_balls)
        ]
        self.ball_qpos = [int(self.model.jnt_qposadr[j]) for j in joints]
        self.ball_qvel = [int(self.model.jnt_dofadr[j]) for j in joints]
        self.holder: list[int | None] = [None] * cfg.n_balls
        self.thrown_to: list[int | None] = [None] * cfg.n_balls
        self.feeds: dict[int, tuple] = {}  # ball -> (position, release time, velocity, target arm)
        self.dropped = [False] * cfg.n_balls
        self.throws = self.catches = self.drops = 0
        self._vel6 = np.zeros(6)
        sim.register_pre_step_callback(self._pre_step)
        sim.register_post_step_callback(self._post_step)

    # --- state access
    def tcp_pose(self, hand: Hand) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[hand.tcp_site].copy(),
            self.data.site_xmat[hand.tcp_site].reshape(3, 3).copy(),
        )

    def tcp_velocity(self, hand: Hand) -> np.ndarray:
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, hand.tcp_site, self._vel6, 0
        )
        return self._vel6[3:].copy()

    def palm_point(self, hand: Hand) -> np.ndarray:
        p, R = self.tcp_pose(hand)
        return p - self.cfg.palm_offset * R[:, 2]

    def ball_state(self, ball: int) -> tuple[np.ndarray, np.ndarray]:
        a, v = self.ball_qpos[ball], self.ball_qvel[ball]
        return self.data.qpos[a : a + 3].copy(), self.data.qvel[v : v + 3].copy()

    def place_ball(self, ball: int, pos, vel=(0.0, 0.0, 0.0)) -> None:
        a, v = self.ball_qpos[ball], self.ball_qvel[ball]
        self.data.qpos[a : a + 3] = pos
        self.data.qpos[a + 3 : a + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[v : v + 6] = 0.0
        self.data.qvel[v : v + 3] = vel

    def set_gripper(self, hand: Hand, closed: bool) -> None:
        width = self.cfg.grip_width_hold if closed else self.cfg.grip_width_open
        self.robots[hand.index].set_hand_goal(width, self.cfg.finger_speed, self.cfg.grip_force)

    # --- initial state
    def give_ball(self, hand_index: int, ball: int) -> None:
        """Start with the ball in the hand: it is kept in the palm until the fingers have closed on
        it."""
        hand = self.hands[hand_index]
        hand.held_ball = ball
        hand.settle_until = 0.15
        self.holder[ball] = hand_index
        self.robots[hand_index].set_hand_goal(
            2.0 * self.cfg.ball_radius + 0.002, self.cfg.finger_speed, self.cfg.grip_force
        )

    def feed_ball(self, ball: int, position, release_time: float, velocity, to_hand: int) -> None:
        """Hold the ball in the air and release it at ``release_time`` with ``velocity``."""
        self.feeds[ball] = (
            np.asarray(position, dtype=float),
            release_time,
            np.asarray(velocity, dtype=float),
            to_hand,
        )
        self.place_ball(ball, position)

    # --- requests from the arm controllers
    def arm_catch(self, hand_index: int, after: float) -> None:
        hand = self.hands[hand_index]
        hand.catch_after = after
        hand.catch_armed = True

    def schedule_open(self, hand_index: int, t_open: float) -> None:
        hand = self.hands[hand_index]
        hand.open_at = t_open
        hand.opened_at = None
        hand.released_event.clear()

    def incoming_ball(self, hand_index: int) -> int | None:
        """The free ball heading for this hand that reaches the catch height first."""
        best, best_t = None, math.inf
        for b in range(self.cfg.n_balls):
            if (
                self.holder[b] is None
                and b not in self.feeds
                and not self.dropped[b]
                and self.thrown_to[b] == hand_index
            ):
                pos, vel = self.ball_state(b)
                disc = max(
                    vel[2] ** 2 + 2.0 * self.cfg.gravity * (pos[2] - self.cfg.hand_height), 0.0
                )
                t_land = (vel[2] + math.sqrt(disc)) / self.cfg.gravity
                if t_land < best_t:
                    best, best_t = b, t_land
        return best

    # --- simulation callbacks
    def _pre_step(self, sim) -> None:
        for ball, (pos, _, _, _) in self.feeds.items():
            self.place_ball(ball, pos)
        for hand in self.hands:
            if hand.held_ball is not None and self.t < hand.settle_until:
                self.place_ball(hand.held_ball, self.palm_point(hand), self.tcp_velocity(hand))

    def _post_step(self, sim) -> None:
        self.t += self.model.opt.timestep
        for ball, (pos, t_release, vel, to_hand) in list(self.feeds.items()):
            if self.t >= t_release:
                del self.feeds[ball]
                self.place_ball(ball, pos, vel)
                self.thrown_to[ball] = to_hand
                self.log(f"[{self.t:6.2f}] ball {ball} enters the pattern towards arm {to_hand}")
        for hand in self.hands:
            if 0.0 < hand.settle_until <= self.t:
                hand.settle_until = 0.0
                self.set_gripper(hand, closed=True)
            self._release(hand)
            self._catch(hand)
        for b in range(self.cfg.n_balls):
            if self.holder[b] is None and not self.dropped[b] and self.ball_state(b)[0][2] < 0.15:
                self.dropped[b] = True
                self.drops += 1
                self.log(f"[{self.t:6.2f}] ball {b} dropped")

    def _release(self, hand: Hand) -> None:
        if hand.held_ball is None:
            return
        if hand.open_at is not None and self.t >= hand.open_at:
            self.set_gripper(hand, closed=False)
            hand.opened_at, hand.open_at = self.t, None
        if hand.opened_at is None:
            return
        ball = hand.held_ball
        pos, vel = self.ball_state(ball)
        if np.linalg.norm(pos - self.palm_point(hand)) > self.cfg.pocket_radius + 0.02:
            hand.held_ball = hand.opened_at = None
            self.holder[ball] = None
            hand.last_release_ball, hand.last_release_time = ball, self.t
            hand.last_release_position, hand.last_release_velocity = pos, vel
            self.thrown_to[ball] = 1 - hand.index
            self.throws += 1
            self.log(
                f"[{self.t:6.2f}] arm {hand.index} threw ball {ball} at "
                f"{np.linalg.norm(vel):.2f} m/s"
            )
            hand.released_event.set()

    def _catch(self, hand: Hand) -> None:
        if not hand.catch_armed or hand.held_ball is not None or self.t < hand.catch_after:
            return
        palm = self.palm_point(hand)
        for b in range(self.cfg.n_balls):
            if self.holder[b] is not None or b in self.feeds or self.dropped[b]:
                continue
            if b == hand.last_release_ball and self.t < hand.last_release_time + 0.15:
                continue
            pos, vel = self.ball_state(b)
            if np.linalg.norm(pos - palm) < self.cfg.pocket_radius:
                hand.held_ball, hand.catch_armed = b, False
                self.holder[b] = hand.index
                self.catches += 1
                self.set_gripper(hand, closed=True)
                self.log(f"[{self.t:6.2f}] arm {hand.index} caught ball {b}")
                return
