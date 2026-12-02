import math
from dataclasses import dataclass


@dataclass(frozen=True)
class JuggleConfig:
    # cascade
    n_balls: int = 5
    beat: float = 0.25  # s between consecutive throws (the hands alternate)
    empty_time: float = 0.21  # s the hand needs from its throw spot to its catch spot
    first_throw_time: float = 1.0
    gravity: float = 9.81
    # geometry
    throw_range: float = 1.11  # m from a throw spot to the opposite catch spot
    hand_forward: float = 0.62  # hands work this far in front of the robot bases
    hand_rel_height: float = 0.50  # catch/throw spots above the robot base
    lane_offset: float = 0.10  # catch outside, throw inside of the base by this much
    depth_offset: float = 0.06  # the two lanes are staggered in depth so the balls cannot collide
    pedestal_height: float = 0.45
    ball_radius: float = 0.025
    ball_mass: float = 0.08
    ball_friction: tuple = (1.0, 0.02, 0.005)  # sliding, torsional, rolling
    ball_colors: tuple = (
        (0.95, 0.20, 0.15),
        (0.98, 0.80, 0.10),
        (0.15, 0.75, 0.95),
        (0.30, 0.90, 0.30),
        (0.90, 0.35, 0.90),
    )
    # arm control
    stiffness: float = 5000.0  # joint impedance stiffness, damping is critical
    torque_scale: float = 24.0  # simulator torque limits relative to the FR3's
    runup: float = 0.26  # m of straight acceleration before the release
    follow_distance: float = 0.08  # m of straight deceleration after the release
    retreat_speed: float = 2.4  # m/s the hand moves with the incoming ball when it meets it
    retreat_time: float = 0.05  # s of straight retreat while the fingers close
    release_lead: float = 0.02  # s before the velocity peak the fingers open
    # gripper
    finger_speed: float = 0.5  # m/s per finger (simulator limit, the real hand does 0.05)
    grip_force: float = 30.0  # N per finger
    grip_width_hold: float = 0.03
    grip_width_open: float = 0.08
    palm_offset: float = 0.014  # a held ball rests this far behind the TCP
    pocket_radius: float = 0.03  # a free ball this close to the palm is caught

    @classmethod
    def for_balls(cls, n_balls: int) -> "JuggleConfig":
        beat, empty = {3: (0.35, 0.25), 5: (0.25, 0.21)}[n_balls]
        return cls(n_balls=n_balls, beat=beat, empty_time=empty)

    @property
    def dwell_time(self) -> float:
        return 2.0 * self.beat - self.empty_time

    @property
    def flight_time(self) -> float:
        return self.n_balls * self.beat - self.dwell_time

    @property
    def throw_vz(self) -> float:
        return 0.5 * self.gravity * self.flight_time

    @property
    def throw_vx(self) -> float:
        return self.throw_range / self.flight_time

    @property
    def throw_speed(self) -> float:
        return math.hypot(self.throw_vx, self.throw_vz)

    @property
    def apex_height(self) -> float:
        return self.throw_vz**2 / (2.0 * self.gravity)

    @property
    def hand_height(self) -> float:
        return self.pedestal_height + self.hand_rel_height

    @property
    def base_y(self) -> float:
        return self.throw_range / 2.0

    def describe(self) -> str:
        return (
            f"{self.n_balls} balls, beat {self.beat:.2f} s: throws of {self.throw_speed:.2f} m/s "
            f"at {math.degrees(math.atan2(self.throw_vz, self.throw_vx)):.0f} deg, "
            f"{self.flight_time:.2f} s flights, apex {self.apex_height:.2f} m above the hands"
        )
