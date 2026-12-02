from __future__ import annotations

import dataclasses
import functools
import struct
from dataclasses import dataclass
from typing import Optional

from .franka_robot_protocol import (
    LATEST_ROBOT_PROTOCOL_VERSION,
    ROBOT_PROTOCOL_VERSIONS,
    RobotMode,
    RobotProtocolVersion,
    StateControllerMode,
    StateMotionGeneratorMode,
)


@dataclass(frozen=True)
class FrankaRobotState:
    """Binary-compatible snapshot of franka::RobotState, transmitted over UDP every 1 ms."""

    q: tuple[float, ...] = (0.0,) * 7
    q_d: tuple[float, ...] = (0.0,) * 7
    dq: tuple[float, ...] = (0.0,) * 7
    dq_d: tuple[float, ...] = (0.0,) * 7
    ddq_d: tuple[float, ...] = (0.0,) * 7
    tau_J: tuple[float, ...] = (0.0,) * 7
    dtau_J: tuple[float, ...] = (0.0,) * 7
    tau_J_d: tuple[float, ...] = (0.0,) * 7
    theta: tuple[float, ...] = (0.0,) * 7
    dtheta: tuple[float, ...] = (0.0,) * 7
    robot_mode: RobotMode = RobotMode.kIdle
    control_command_success_rate: float = 0.0

    O_T_EE: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    O_T_EE_d: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    F_T_EE: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    EE_T_K: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    F_T_NE: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    NE_T_EE: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )

    tau_ext_hat_filtered: tuple[float, ...] = (0.0,) * 7
    F_x_Cee: tuple[float, ...] = (0.0,) * 6
    I_ee: tuple[float, ...] = (0.0,) * 9
    m_ee: float = 0.0
    F_x_Ctotal: tuple[float, ...] = (0.0,) * 6
    K_F_ext_hat_K: tuple[float, ...] = (0.0,) * 6
    elbow: tuple[float, ...] = (0.0,) * 2
    elbow_d: tuple[float, ...] = (0.0,) * 2
    joint_contact: tuple[float, ...] = (0.0,) * 7
    cartesian_contact: tuple[float, ...] = (0.0,) * 6
    joint_collision: tuple[float, ...] = (0.0,) * 7
    cartesian_collision: tuple[float, ...] = (0.0,) * 6

    errors: tuple[bool, ...] = (False,) * 41
    current_errors: tuple[bool, ...] = (False,) * 41
    last_motion_errors: tuple[bool, ...] = (False,) * 41
    reflex_reason: tuple[bool, ...] = (False,) * 41

    m_load: float = 0.0
    I_load: tuple[float, ...] = (0.0,) * 9
    F_x_Cload: tuple[float, ...] = (0.0,) * 3
    O_F_ext_hat_K: tuple[float, ...] = (0.0,) * 6
    O_dP_EE_d: tuple[float, ...] = (0.0,) * 6
    O_ddP_O: tuple[float, ...] = (0.0, 0.0, -9.81)
    elbow_c: tuple[float, ...] = (0.0,) * 2
    delbow_c: tuple[float, ...] = (0.0,) * 2
    ddelbow_c: tuple[float, ...] = (0.0,) * 2

    O_T_EE_c: tuple[float, ...] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    O_dP_EE_c: tuple[float, ...] = (0.0,) * 6
    O_ddP_EE_c: tuple[float, ...] = (0.0,) * 6

    accelerometer_top: tuple[float, ...] = (0.0,) * 18
    accelerometer_bottom: tuple[float, ...] = (0.0,) * 18

    motion_generator_mode: StateMotionGeneratorMode = StateMotionGeneratorMode.kIdle
    controller_mode: StateControllerMode = StateControllerMode.kOther

    def replace(self, **kwargs):
        """Returns a new instance with the specified fields replaced."""
        return dataclasses.replace(self, **kwargs)

    def pack_state(self, protocol: Optional[RobotProtocolVersion] = None) -> bytes:
        """
        Pack robot state into binary format for UDP transmission (without the message ID).

        Args:
            protocol: Protocol version determining the layout. Defaults to the latest version.
        """
        if protocol is None:
            protocol = ROBOT_PROTOCOL_VERSIONS[LATEST_ROBOT_PROTOCOL_VERSION]
        fields = _state_fields(protocol)
        values = []
        for name, size in fields:
            value = getattr(self, name)
            values.extend(value[:size] if isinstance(value, tuple) else (value,))
        tail = [
            int(self.motion_generator_mode),
            int(self.controller_mode),
            *(bool(e) for e in self.errors[: protocol.num_errors]),
            *(bool(r) for r in self.reflex_reason[: protocol.num_errors]),
            int(self.robot_mode),
            self.control_command_success_rate,
        ]
        return _state_struct(protocol).pack(*values, *tail)


@functools.lru_cache(maxsize=None)
def _state_fields(protocol: RobotProtocolVersion) -> tuple[tuple[str, int], ...]:
    fields = [("O_T_EE", 16), ("O_T_EE_d", 16), ("F_T_EE", 16), ("EE_T_K", 16)]
    if protocol.has_ne_frames:
        fields += [("F_T_NE", 16), ("NE_T_EE", 16)]
    fields += [
        ("m_ee", 1),
        ("I_ee", 9),
        ("F_x_Cee", 3),
        ("m_load", 1),
        ("I_load", 9),
        ("F_x_Cload", 3),
        ("elbow", 2),
        ("elbow_d", 2),
        ("tau_J", 7),
        ("tau_J_d", 7),
        ("dtau_J", 7),
        ("q", 7),
        ("q_d", 7),
        ("dq", 7),
        ("dq_d", 7),
        ("ddq_d", 7),
        ("joint_contact", 7),
        ("cartesian_contact", 6),
        ("joint_collision", 7),
        ("cartesian_collision", 6),
        ("tau_ext_hat_filtered", 7),
        ("O_F_ext_hat_K", 6),
        ("K_F_ext_hat_K", 6),
        ("O_dP_EE_d", 6),
    ]
    if protocol.has_O_ddP_O:
        fields.append(("O_ddP_O", 3))
    fields += [
        ("elbow_c", 2),
        ("delbow_c", 2),
        ("ddelbow_c", 2),
        ("O_T_EE_c", 16),
        ("O_dP_EE_c", 6),
        ("O_ddP_EE_c", 6),
        ("theta", 7),
        ("dtheta", 7),
    ]
    if protocol.has_accelerometers:
        fields += [("accelerometer_top", 18), ("accelerometer_bottom", 18)]
    return tuple(fields)


@functools.lru_cache(maxsize=None)
def _state_struct(protocol: RobotProtocolVersion) -> struct.Struct:
    """Struct of research_interface::robot::RobotState without the leading message ID."""
    real = "f" if protocol.float_state else "d"
    num_reals = sum(size for _, size in _state_fields(protocol))
    n_err = protocol.num_errors
    return struct.Struct(f"<{num_reals}{real} B B {n_err}? {n_err}? B {real}")
