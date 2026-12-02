"""
Tests for the support of multiple robot server (protocol) versions.

The unit tests check the wire format of every protocol version against the sizes of the
corresponding libfranka structs and the model library served to libfranka < 0.18 against
pinocchio. The integration tests use whichever franky (and hence libfranka) version is installed;
CI runs them once for every libfranka version franky provides wheels for. If the environment
variable FRANKY_SIM_EXPECTED_SERVER_VERSION is set, the tests additionally check that the client
negotiated this version.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import time
from contextlib import contextmanager

import numpy as np
import pinocchio as pin
import pytest

from franky_sim import FrankaRobotServer, SimulationServer
from franky_sim.franka_robot_protocol import ROBOT_PROTOCOL_VERSIONS
from franky_sim.franka_robot_state import FrankaRobotState
from franky_sim.model_library import build_model_library
from franky_sim.mujoco_simulator import MujocoSimulator
from franky_sim.urdf import URDF_PATH

# sizeof(research_interface::robot::RobotState) and sizeof(research_interface::robot::RobotCommand)
# of the libfranka-common headers of the respective versions.
EXPECTED_SIZES = {
    3: (2085, 370),
    4: (2341, 370),
    5: (2373, 370),
    6: (2373, 370),
    7: (2373, 371),
    8: (2373, 371),
    9: (2373, 371),
    10: (1377, 371),
}

# Commands IDs that differ between versions
EXPECTED_COMMAND_IDS = {
    3: {"kSetFToEE": 9, "kAutomaticErrorRecovery": 12, "kLoadModelLibrary": 13},
    5: {"kSetNEToEE": 9, "kAutomaticErrorRecovery": 12, "kLoadModelLibrary": 13},
    6: {"kSetNEToEE": 8, "kAutomaticErrorRecovery": 10, "kLoadModelLibrary": 11},
    9: {"kAutomaticErrorRecovery": 10, "kLoadModelLibrary": 11, "kGetRobotModel": 12},
    10: {"kAutomaticErrorRecovery": 10, "kGetRobotModel": 11},
}


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------


def test_supported_versions():
    assert FrankaRobotServer.SUPPORTED_VERSIONS == tuple(range(3, 11))


@pytest.mark.parametrize("version", sorted(EXPECTED_SIZES))
def test_message_sizes(version):
    protocol = ROBOT_PROTOCOL_VERSIONS[version]
    state_size, command_size = EXPECTED_SIZES[version]
    assert 8 + len(FrankaRobotState().pack_state(protocol)) == state_size
    assert protocol.udp_command_struct.size == command_size


@pytest.mark.parametrize("version", sorted(EXPECTED_COMMAND_IDS))
def test_command_ids(version):
    protocol = ROBOT_PROTOCOL_VERSIONS[version]
    for name, wire_id in EXPECTED_COMMAND_IDS[version].items():
        command = protocol.decode_command(wire_id)
        assert command is not None and command.name == name
        assert protocol.encode_command(command) == wire_id


# ---------------------------------------------------------------------------
# Model library
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_library(tmp_path_factory):
    if shutil.which(os.environ.get("CC", "cc")) is None:
        pytest.skip("No C compiler available")
    path = build_model_library(tmp_path_factory.mktemp("model_library") / "libfcimodels.so")
    return ctypes.CDLL(str(path))


def _c_array(values):
    values = np.asarray(values, dtype=np.float64).flatten(order="F")
    return (ctypes.c_double * len(values))(*values)


def _call(fn, n_out, *args):
    out = (ctypes.c_double * n_out)()
    fn(*args, out)
    return np.array(out)


def test_model_library(model_library):
    """Compare all functions of the model library against pinocchio."""
    lib = model_library
    model = pin.buildModelFromUrdf(str(URDF_PATH))
    data = model.createData()
    flange_id = model.getFrameId("link8")
    flange = model.frames[flange_id]
    rng = np.random.default_rng(0)

    for _ in range(10):
        q = rng.uniform(-2.0, 2.0, 7)
        dq = rng.uniform(-1.0, 1.0, 7)
        F_T_EE = pin.SE3.Random()
        m_load = rng.uniform(0.0, 2.0)
        F_x_Cload = rng.uniform(-0.1, 0.1, 3)
        I_load = np.diag(rng.uniform(0.001, 0.01, 3))

        model_ee = pin.Model(model)
        ee_id = model_ee.addFrame(
            pin.Frame("ee", flange.parentJoint, flange_id, flange.placement * F_T_EE, pin.OP_FRAME)
        )
        data_ee = model_ee.createData()
        pin.framesForwardKinematics(model_ee, data_ee, q)

        for i in range(1, 10):
            frame_id = ee_id if i == 9 else model_ee.getFrameId(f"link{i}")
            args = [_c_array(q)] if i > 1 else []
            pose_args = [_c_array(q)] + ([_c_array(F_T_EE.homogeneous)] if i == 9 else [])
            if i == 9:
                args.append(_c_array(F_T_EE.homogeneous))
            pose = _call(getattr(lib, f"O_T_J{i}"), 16, *pose_args).reshape((4, 4), order="F")
            np.testing.assert_allclose(pose, data_ee.oMf[frame_id].homogeneous, atol=1e-9)
            for name, ref_frame in (("O_J", pin.LOCAL_WORLD_ALIGNED), ("Ji_J", pin.LOCAL)):
                jac = _call(getattr(lib, f"{name}_J{i}"), 42, *args).reshape((6, 7), order="F")
                expected = pin.computeFrameJacobian(model_ee, data_ee, q, frame_id, ref_frame)
                np.testing.assert_allclose(jac, expected, atol=1e-9, err_msg=f"{name}_J{i}")

        model_load = pin.Model(model)
        model_load.inertias[flange.parentJoint] += flange.placement.act(
            pin.Inertia(m_load, F_x_Cload, I_load)
        )
        data_load = model_load.createData()
        load_args = (_c_array(I_load), ctypes.c_double(m_load), _c_array(F_x_Cload))

        mass = _call(lib.M_NE, 49, _c_array(q), *load_args).reshape((7, 7), order="F")
        expected_mass = pin.crba(model_load, data_load, q)
        expected_mass = np.triu(expected_mass) + np.triu(expected_mass, 1).T
        np.testing.assert_allclose(mass, expected_mass, atol=1e-9)

        coriolis = _call(lib.c_NE, 7, _c_array(q), _c_array(dq), *load_args)
        expected_coriolis = pin.nonLinearEffects(
            model_load, data_load, q, dq
        ) - pin.computeGeneralizedGravity(model_load, data_load, q)
        np.testing.assert_allclose(coriolis, expected_coriolis, atol=1e-9)

        gravity = _call(
            lib.g_NE,
            7,
            _c_array(q),
            _c_array([0.0, 0.0, -9.81]),
            ctypes.c_double(m_load),
            _c_array(F_x_Cload),
        )
        expected_gravity = pin.computeGeneralizedGravity(model_load, data_load, q)
        np.testing.assert_allclose(gravity, expected_gravity, atol=1e-9)


# ---------------------------------------------------------------------------
# Integration tests with franky
# ---------------------------------------------------------------------------

franky = pytest.importorskip("franky")

EXPECTED_SERVER_VERSION = (
    int(os.environ["FRANKY_SIM_EXPECTED_SERVER_VERSION"])
    if os.environ.get("FRANKY_SIM_EXPECTED_SERVER_VERSION")
    else None
)


@contextmanager
def sim_server_context(**kwargs):
    with MujocoSimulator() as sim:
        sim.add_robot()
        with SimulationServer(sim, **kwargs) as server:
            server.run_async()
            yield server


def make_robot(server: SimulationServer) -> "franky.Robot":
    robot = franky.Robot(
        server.robot_servers[0].hostname,
        realtime_config=franky.RealtimeConfig.Ignore,
        relative_dynamics_factor=0.2,
    )
    version = server.robot_servers[0].library_version
    assert version in FrankaRobotServer.SUPPORTED_VERSIONS
    if EXPECTED_SERVER_VERSION is not None:
        assert version == EXPECTED_SERVER_VERSION
    return robot


def test_version_mismatch_is_rejected():
    """A server pinned to a different version rejects the client, like a real robot."""
    with sim_server_context() as server:
        make_robot(server)
        client_version = server.robot_servers[0].library_version
    other_version = 10 if client_version != 10 else 9
    with sim_server_context(robot_server_version=other_version) as server:
        with pytest.raises(franky.IncompatibleVersionException):
            franky.Robot(
                server.robot_servers[0].hostname, realtime_config=franky.RealtimeConfig.Ignore
            )
    with sim_server_context(robot_server_version=client_version) as server:
        make_robot(server)


def test_model():
    """The model the client uses must match the kinematics and dynamics of the simulation."""
    with sim_server_context() as server:
        robot = make_robot(server)
        robot.move(
            franky.JointWaypointMotion(
                [franky.JointWaypoint([0.3, -0.2, 0.1, -2.0, 0.2, 1.8, 0.5])]
            )
        )
        time.sleep(0.2)  # Let the robot settle
        state = robot.state
        model = robot.model

        # The poses in the robot state are computed by the simulation
        O_T_EE = np.array(state.O_T_EE.matrix)
        expected_flange = O_T_EE @ np.linalg.inv(state.F_T_EE.matrix)
        np.testing.assert_allclose(
            model.pose(franky.Frame.Flange, state).matrix, expected_flange, atol=1e-4
        )
        np.testing.assert_allclose(
            model.pose(franky.Frame.EndEffector, state).matrix, O_T_EE, atol=1e-4
        )

        pin_model = pin.buildModelFromUrdf(str(URDF_PATH))
        q = np.array(state.q)
        flange_id = pin_model.getFrameId("link8")
        flange = pin_model.frames[flange_id]
        F_T_EE = pin.SE3(np.array(state.F_T_EE.matrix))
        ee_id = pin_model.addFrame(
            pin.Frame("ee", flange.parentJoint, flange_id, flange.placement * F_T_EE, pin.OP_FRAME)
        )
        pin_data = pin_model.createData()
        for frame, frame_id in (
            (franky.Frame.Flange, flange_id),
            (franky.Frame.EndEffector, ee_id),
        ):
            for ref_frame, fn in (
                (pin.LOCAL_WORLD_ALIGNED, model.zero_jacobian),
                (pin.LOCAL, model.body_jacobian),
            ):
                np.testing.assert_allclose(
                    fn(frame, state),
                    pin.computeFrameJacobian(pin_model, pin_data, q, frame_id, ref_frame),
                    atol=1e-4,
                    err_msg=f"{fn.__name__}({frame})",
                )

        # Dynamics including the end effector (reported as part of the total load)
        pin_model.inertias[flange.parentJoint] += flange.placement.act(
            pin.Inertia(state.m_total, np.array(state.F_x_Ctotal), np.array(state.I_total))
        )
        pin_data = pin_model.createData()
        expected_gravity = pin.computeGeneralizedGravity(pin_model, pin_data, q)
        np.testing.assert_allclose(
            model.gravity(q, state.m_total, state.F_x_Ctotal), expected_gravity, atol=1e-3
        )
        if hasattr(state, "O_ddP_O"):  # libfranka >= 0.9 takes the gravity vector from the state
            np.testing.assert_allclose(model.gravity(state), expected_gravity, atol=1e-3)
        expected_mass = pin.crba(pin_model, pin_data, q)
        expected_mass = np.triu(expected_mass) + np.triu(expected_mass, 1).T
        np.testing.assert_allclose(model.mass(state), expected_mass, atol=1e-3)


def test_set_ee():
    """Setting the end effector frame must be reflected in the robot state."""
    with sim_server_context() as server:
        robot = make_robot(server)
        NE_T_EE = np.eye(4)
        NE_T_EE[:3, 3] = [0.01, -0.02, 0.05]
        robot.set_ee(NE_T_EE.flatten(order="F").tolist())
        state = robot.state
        if hasattr(state, "F_T_NE"):
            expected_F_T_EE = np.array(state.F_T_NE.matrix) @ NE_T_EE
        else:
            # libfranka < 0.8 has no nominal end effector frame and sets F_T_EE directly
            expected_F_T_EE = NE_T_EE
        # Wait for the next state update
        time.sleep(0.05)
        state = robot.state
        np.testing.assert_allclose(state.F_T_EE.matrix, expected_F_T_EE, atol=1e-5)


def test_torque_control():
    """Joint impedance control (torque control) must hold and move the robot."""
    with sim_server_context() as server:
        robot = make_robot(server)
        q_start = np.array(robot.current_joint_state.position)
        target = q_start + np.array([0.1, -0.1, 0.1, 0.1, -0.1, 0.1, 0.1])
        robot.move(franky.JointImpedanceMotion(target), asynchronous=True)
        time.sleep(2.0)
        assert robot.is_in_control
        q = np.array(robot.current_joint_state.position)
        assert np.all(np.abs(q - target) < np.abs(q_start - target)), (q, target)
        robot.stop()
        with pytest.raises(franky.ControlException):
            robot.join_motion()
        # Position control must work again afterwards
        robot.move(franky.JointWaypointMotion([franky.JointWaypoint(q_start)]))
        np.testing.assert_allclose(robot.current_joint_state.position, q_start, atol=0.03)
