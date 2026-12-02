from __future__ import annotations

import enum
import logging
import struct
import typing
from typing import Iterable, Optional

import numpy as np
import pinocchio as pin

from .base_simulator import BaseRobot
from .franka_gripper_server import FrankaGripperServer
from .franka_robot_protocol import (
    LATEST_ROBOT_PROTOCOL_VERSION,
    ROBOT_PROTOCOL_VERSIONS,
    AutomaticErrorRecoveryCommand,
    GetCartesianLimitCommand,
    GetRobotModelCommand,
    LoadModelLibraryCommand,
    MoveCommand,
    MoveCommandControllerMode,
    MoveCommandMotionGeneratorMode,
    MoveStatus,
    RobotCommand,
    RobotMode,
    RobotProtocolVersion,
    SetCartesianImpedanceCommand,
    SetCollisionBehaviorCommand,
    SetEEToKCommand,
    SetFiltersCommand,
    SetFToEECommand,
    SetGuidingModeCommand,
    SetJointImpedanceCommand,
    SetLoadCommand,
    SetNEToEECommand,
    StateControllerMode,
    StateMotionGeneratorMode,
    StopMoveCommand,
    UDPCommand,
)
from .franka_robot_state import FrankaRobotState
from .franka_server import FrankaServer

logger = logging.getLogger(__name__)


class ControlMode(enum.Enum):
    """Active motion-generator mode for the current Move session."""

    POSITION = "position"
    VELOCITY = "velocity"
    TORQUE = "torque"
    CARTESIAN_POSITION = "cartesian_position"
    CARTESIAN_VELOCITY = "cartesian_velocity"
    IDLE = "idle"


class ImpedanceControlMode(enum.IntEnum):
    """Impedance controller mode reported in the robot state."""

    JOINT_IMPEDANCE = 0
    CARTESIAN_IMPEDANCE = 1
    NONE = 2


class FrankaRobotServer(FrankaServer):
    """
    TCP/UDP server that exposes a single Franka robot on port 1337.

    Args:
        robot: The simulated robot to expose.
        hostname_candidates: Hostnames to try binding to, in order.
        robot_server_version: Robot server (protocol) version to emulate. If None, the server
            speaks whichever supported version the connecting client uses. Otherwise, clients using
            a different version are rejected, as a real robot with that version would do.
    """

    SUPPORTED_VERSIONS = tuple(sorted(ROBOT_PROTOCOL_VERSIONS))

    def __init__(
        self,
        robot: BaseRobot,
        hostname_candidates: Iterable[str],
        robot_server_version: Optional[int] = None,
    ):
        if robot_server_version is not None and robot_server_version not in ROBOT_PROTOCOL_VERSIONS:
            raise ValueError(
                f"Unsupported robot server version {robot_server_version}. Supported versions: "
                f"{', '.join(map(str, self.SUPPORTED_VERSIONS))}."
            )
        command_class_map = {
            RobotCommand.kMove: MoveCommand,
            RobotCommand.kStopMove: StopMoveCommand,
            RobotCommand.kSetCollisionBehavior: SetCollisionBehaviorCommand,
            RobotCommand.kSetJointImpedance: SetJointImpedanceCommand,
            RobotCommand.kSetCartesianImpedance: SetCartesianImpedanceCommand,
            RobotCommand.kGetRobotModel: GetRobotModelCommand,
            RobotCommand.kAutomaticErrorRecovery: AutomaticErrorRecoveryCommand,
            RobotCommand.kSetLoad: SetLoadCommand,
            RobotCommand.kSetNEToEE: SetNEToEECommand,
            RobotCommand.kSetEEToK: SetEEToKCommand,
            RobotCommand.kSetFToEE: SetFToEECommand,
            RobotCommand.kSetGuidingMode: SetGuidingModeCommand,
            RobotCommand.kSetFilters: SetFiltersCommand,
            RobotCommand.kGetCartesianLimit: GetCartesianLimitCommand,
            RobotCommand.kLoadModelLibrary: LoadModelLibraryCommand,
        }

        self.__robot = robot
        self.__pinned_version = robot_server_version
        self.__default_protocol = ROBOT_PROTOCOL_VERSIONS[
            (
                robot_server_version
                if robot_server_version is not None
                else LATEST_ROBOT_PROTOCOL_VERSION
            )
        ]
        self.__protocol: RobotProtocolVersion = self.__default_protocol
        self.__current_motion_id: int = 0
        self.__control_mode: ControlMode = ControlMode.IDLE
        self.__motion_generator_mode = StateMotionGeneratorMode.kIdle
        self.__impedance_control_mode: ImpedanceControlMode = ImpedanceControlMode.NONE
        self.__current_control_command: UDPCommand = UDPCommand()
        self.__holding_q: Optional[tuple[float, ...]] = None
        self.__has_new_command = False
        self.__gripper_server: FrankaGripperServer | None = None
        super().__init__(
            hostname_candidates, 1337, command_class_map, self.__default_protocol.version
        )
        robot._set_server(self)

    def _bind_children(self, hostname: str):
        if self.__robot.has_gripper:
            self.__gripper_server = FrankaGripperServer(self.__robot, hostname)
            self.__gripper_server.init()

    def _select_version(self, client_version: int) -> Optional[int]:
        if self.__pinned_version is not None:
            return client_version if client_version == self.__pinned_version else None
        return client_version if client_version in ROBOT_PROTOCOL_VERSIONS else None

    def _on_connect(self, version: int) -> None:
        self.__protocol = ROBOT_PROTOCOL_VERSIONS[version]
        logger.info(
            f"Client connected with robot server version {version} "
            f"(libfranka {self.__protocol.libfranka_versions})"
        )

    def _decode_command(self, wire_command: int):
        return self.__protocol.decode_command(wire_command)

    def _encode_command(self, command: enum.IntEnum) -> int:
        return self.__protocol.encode_command(command)

    def _encode_status(self, status: typing.Union[enum.IntEnum, int]) -> int:
        return self.__protocol.encode_status(status)

    def _udp_command_size(self) -> int:
        return self.__protocol.udp_command_struct.size

    def _reset_state(self):
        self.__protocol = self.__default_protocol
        self._set_library_version(self.__default_protocol.version)
        self.__current_motion_id = 0
        self.__control_mode = ControlMode.IDLE
        self.__motion_generator_mode = StateMotionGeneratorMode.kIdle
        self.__current_control_command = UDPCommand()
        self.__holding_q = tuple(self.__robot.inner_state.q)

    def start_motion(
        self,
        controller_mode: MoveCommandControllerMode,
        motion_generator_mode: MoveCommandMotionGeneratorMode,
        motion_id: int,
    ):
        """Activate the requested control/motion mode and record the motion ID."""
        self.__current_motion_id = motion_id
        # The robot state reports the requested motion generator mode. Note that clients using
        # protocol versions < 7 request a (velocity) motion generator for pure torque control.
        self.__motion_generator_mode = {
            MoveCommandMotionGeneratorMode.kJointPosition: StateMotionGeneratorMode.kJointPosition,
            MoveCommandMotionGeneratorMode.kJointVelocity: StateMotionGeneratorMode.kJointVelocity,
            MoveCommandMotionGeneratorMode.kCartesianPosition: (
                StateMotionGeneratorMode.kCartesianPosition
            ),
            MoveCommandMotionGeneratorMode.kCartesianVelocity: (
                StateMotionGeneratorMode.kCartesianVelocity
            ),
            MoveCommandMotionGeneratorMode.kNone: StateMotionGeneratorMode.kNone,
        }[motion_generator_mode]

        self.__current_control_command = UDPCommand()
        if controller_mode == MoveCommandControllerMode.kExternalController:
            self.__control_mode = ControlMode.TORQUE
            self.__impedance_control_mode = ImpedanceControlMode.NONE
        else:
            self.__control_mode = {
                MoveCommandMotionGeneratorMode.kJointPosition: ControlMode.POSITION,
                MoveCommandMotionGeneratorMode.kJointVelocity: ControlMode.VELOCITY,
                MoveCommandMotionGeneratorMode.kCartesianPosition: ControlMode.CARTESIAN_POSITION,
                MoveCommandMotionGeneratorMode.kCartesianVelocity: ControlMode.CARTESIAN_VELOCITY,
            }[motion_generator_mode]
            if self.__control_mode == ControlMode.POSITION:
                self.__current_control_command = UDPCommand(q_c=tuple(self.__robot.state.q))
            elif self.__control_mode == ControlMode.CARTESIAN_POSITION:
                self.__current_control_command = UDPCommand(O_T_EE_c=tuple(self.robot_state.O_T_EE))
            if controller_mode == MoveCommandControllerMode.kJointImpedance:
                self.__impedance_control_mode = ImpedanceControlMode.JOINT_IMPEDANCE
            elif controller_mode == MoveCommandControllerMode.kCartesianImpedance:
                self.__impedance_control_mode = ImpedanceControlMode.CARTESIAN_IMPEDANCE
            else:
                raise ValueError(
                    f"Invalid controller mode: {controller_mode.name} for motion generator mode "
                    f"{motion_generator_mode.name}."
                )

    def stop_motion(self, send_preemption_signal: bool = True):
        """Transition to IDLE mode and hold the current joint configuration."""
        self.__control_mode = ControlMode.IDLE
        self.__motion_generator_mode = StateMotionGeneratorMode.kIdle
        self.__holding_q = tuple(self.__robot.state.q_d)
        self.__current_control_command = UDPCommand()
        self.__impedance_control_mode = ImpedanceControlMode.NONE
        if self.__current_motion_id and send_preemption_signal:
            self.send_response(RobotCommand.kMove, self.__current_motion_id, MoveStatus.kPreempted)
            self.__current_motion_id = 0

    def process_commands(self):
        super().process_commands()
        if self.__gripper_server is not None:
            self.__gripper_server.process_commands()

    def send_state(self):
        super().send_state()
        if self.__gripper_server is not None:
            self.__gripper_server.send_state()

    def cleanup(self):
        if self.__gripper_server is not None:
            self.__gripper_server.cleanup()
        super().cleanup()

    def _pre_process_commands(self):
        self.__has_new_command = False

    def _post_process_commands(self):
        if self.__control_mode == ControlMode.POSITION:
            self.__robot.joint_position_control(
                np.array(self.__current_control_command.q_c),
                has_new_command=self.__has_new_command,
            )
        elif self.__control_mode == ControlMode.VELOCITY:
            self.__robot.joint_velocity_control(
                np.array(self.__current_control_command.dq_c),
                has_new_command=self.__has_new_command,
            )
        elif self.__control_mode == ControlMode.CARTESIAN_POSITION:
            mat = np.array(self.__current_control_command.O_T_EE_c).reshape((4, 4), order="F")
            translation = mat[:3, 3]
            rotation = mat[:3, :3]
            quat = pin.Quaternion(rotation)
            target_pose = np.array(
                [
                    translation[0],
                    translation[1],
                    translation[2],
                    quat.x,
                    quat.y,
                    quat.z,
                    quat.w,
                ]
            )
            self.__robot.cartesian_position_control(
                target_pose,
                (
                    np.array(self.__current_control_command.elbow_c)
                    if self.__current_control_command.valid_elbow
                    else None
                ),
                has_new_command=self.__has_new_command,
            )
        elif self.__control_mode == ControlMode.CARTESIAN_VELOCITY:
            self.__robot.cartesian_velocity_control(
                np.array(self.__current_control_command.O_dP_EE_c),
                (
                    np.array(self.__current_control_command.elbow_c)
                    if self.__current_control_command.valid_elbow
                    else None
                ),
                has_new_command=self.__has_new_command,
            )
        elif self.__control_mode == ControlMode.TORQUE:
            self.__robot.torque_control(
                np.array(self.__current_control_command.tau_J_d),
                has_new_command=self.__has_new_command,
            )
        elif self.__control_mode == ControlMode.IDLE:
            self.__robot.joint_position_control(np.array(self.__holding_q))

    def _handle_udp_command(self, command_data: bytes):
        self.__has_new_command = True
        cmd = UDPCommand.from_bytes(command_data, self.__protocol)

        if cmd.message_id > 0:
            if cmd.motion_generation_finished or cmd.torque_command_finished:
                self.stop_motion(send_preemption_signal=False)

                if self.__current_motion_id:
                    self.send_response(
                        RobotCommand.kMove, self.__current_motion_id, MoveStatus.kSuccess
                    )
                    self.__current_motion_id = 0

            else:
                self.__current_control_command = cmd

    def _get_state_bytes(self):
        return self.robot_state.pack_state(self.__protocol)

    @property
    def robot_state(self) -> FrankaRobotState:
        """
        Return the robot state augmented with the current controller and motion generator modes.
        """
        robot_mode = RobotMode.kMove if self.__current_motion_id > 0 else RobotMode.kIdle

        if self.__control_mode == ControlMode.TORQUE:
            controller_mode = StateControllerMode.kExternalController
            motion_generator_mode = self.__motion_generator_mode
        else:
            if self.__impedance_control_mode == ImpedanceControlMode.JOINT_IMPEDANCE:
                controller_mode = StateControllerMode.kJointImpedance
            elif self.__impedance_control_mode == ImpedanceControlMode.CARTESIAN_IMPEDANCE:
                controller_mode = StateControllerMode.kCartesianImpedance
            else:
                controller_mode = StateControllerMode.kOther
            motion_generator_mode = {
                ControlMode.POSITION: StateMotionGeneratorMode.kJointPosition,
                ControlMode.VELOCITY: StateMotionGeneratorMode.kJointVelocity,
                ControlMode.CARTESIAN_POSITION: StateMotionGeneratorMode.kCartesianPosition,
                ControlMode.CARTESIAN_VELOCITY: StateMotionGeneratorMode.kCartesianVelocity,
                ControlMode.IDLE: StateMotionGeneratorMode.kIdle,
            }[self.__control_mode]

        return self.__robot.state.replace(
            robot_mode=robot_mode,
            controller_mode=controller_mode,
            motion_generator_mode=motion_generator_mode,
        )

    def reset_current_motion_id(self):
        self.__current_motion_id = 0

    @property
    def robot(self):
        return self.__robot

    @property
    def current_motion_id(self):
        return self.__current_motion_id

    @property
    def gripper_server(self):
        return self.__gripper_server

    @property
    def protocol(self) -> RobotProtocolVersion:
        """Protocol version of the current client connection (or the default version)."""
        return self.__protocol

    @property
    def robot_server_version(self) -> Optional[int]:
        """The emulated robot server version, or None if it is selected by the client."""
        return self.__pinned_version
