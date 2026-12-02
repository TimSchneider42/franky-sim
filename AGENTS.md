# AGENTS.md

Instructions for AI coding agents. The first part covers **using** franky-sim to test robot code, the second part
covers working **on** this repository. For writing the robot code itself (motions, trackers, gripper, units, frames),
see franky's [AGENTS.md](https://github.com/TimSchneider42/franky/blob/master/AGENTS.md).

## Using franky-sim

franky-sim simulates Franka FR3 robots with gripper in MuJoCo (Genesis optionally) behind a server that speaks the real
robot's network protocol. franky or any other libfranka client connects to it like to a real robot.

### Setup

```bash
pip install franky-sim[franky]   # with franky (import name: franky); Python >= 3.10
pip install franky-sim[genesis]  # optional Genesis backend
```

### Running

In most cases, start the simulation in the same script as the client:

```python
from franky_sim import SimulationServer
from franky_sim.mujoco_simulator import MujocoSimulator

with MujocoSimulator(enable_visualization=True) as sim:
    robot = sim.add_robot()
    with SimulationServer(sim) as server:
        server.run_async()
        print(f"Server ready at {robot.hostname}")
        # connect your client here ...
```

- Connect with `franky.Robot(robot.hostname, realtime_config=franky.RealtimeConfig.Ignore)` and
  `franky.Gripper(robot.hostname)`. Use `enable_visualization=False` for headless runs such as tests and CI; it needs
  no display.
- Only if the client must run in another process, start `franky-sim` instead; it prints the hostname to connect to.
  Options: `--render` (MuJoCo viewer), `--simulator {auto,mujoco,genesis}`, `--hostname` (bind address; default: the
  first free `127.x.y.z` loopback address), `--robot-server-version N`, `--verbose`.
- Each `sim.add_robot(position=..., initial_q=..., initial_hand_width=...)` adds one robot with its own hostname, so
  several robots can share one scene. Call it before the server starts.
- The server steps the simulation by 1 ms per tick. `server.run_async()` runs it in real time in a background thread;
  `run_async(realtime=False)` runs as fast as possible. The simulation does not wait for the client: if the client
  falls behind, ticks reuse its last command, so only use `realtime=False` when the client keeps up.
- Each server binds its own loopback address, so several simulations, e.g. parallel tests, can run side by side.

### Scenes and state

- Add objects before the server starts by appending MuJoCo XML elements to `sim.worldbody` (bodies) or `sim.scene`
  (assets, options). Every element of robot `i` is prefixed `robot{i}_`, e.g. `robot0_hand`, `robot0_fr3_joint1`.
- After the server has started, `sim.model` and `sim.data` are the live `MjModel` and `MjData`. Look up addresses with
  `mujoco.mj_name2id` once, then read `sim.data.qpos`, `sim.data.xpos` and so on.
- To change the state while the simulation runs (place objects, apply forces), register
  `sim.register_pre_step_callback(fn)` or `sim.register_post_step_callback(fn)`; `fn(sim)` runs in the simulation
  thread between steps. Do not write to `sim.data` from other threads.

### Robot server versions

- Robot server versions 3 to 10 (libfranka 0.5 to 0.21, i.e. every franky wheel) and gripper server version 3 are
  supported. By default, the server speaks the version of the connecting client.
- To emulate a robot with a fixed version, pass `robot_server_version=N` to `SimulationServer` (or
  `--robot-server-version N`). Clients with another version then fail with `IncompatibleVersionException`, as on a
  real robot. `server.robot_servers[i].robot_server_version` tells which version a client used.
- franky wheels per server version: `https://timschneider42.github.io/franky/whl/by-robot-server-version/N/`
  (releases) and `https://timschneider42.github.io/franky/branches/dev/whl/by-robot-server-version/N/` (dev builds).
- Clients older than libfranka 0.18 (server version < 10) download a compiled model library from the robot. franky-sim
  ships it for Linux x86_64 and ARM64 clients; Windows and macOS clients of these versions are not supported. From a
  source checkout it is compiled on first use into `~/.cache/franky-sim/model_library`, which needs a C compiler for
  the client's platform (e.g. `gcc`, or `aarch64-linux-gnu-gcc` for ARM64 clients of an x86_64 server).

### Accuracy compared with the real robot

- Use the simulation to check logic, frames, sequencing and gripper handling, not exact tracking or contact forces.
- There are no reflexes, safety limits or control errors. Code that collides, exceeds joint limits or commands
  discontinuous motions runs fine here but aborts on the real robot.
- Joint torques are clipped to the FR3's limits, and the gripper to 0.05 m/s and 70 N, like the hardware.
- Motion generators (joint/Cartesian position and velocity) are tracked by a PD controller with fixed gains (`kp`,
  `kv` of `add_robot`); Cartesian targets go through iterative IK. Franka's internal impedance controllers are not
  replicated, so tracking errors of about 1 cm are normal. External torque control (`SimpleTorqueMotion`,
  impedance motions computed in franky) is simulated directly, with gravity compensated as on the robot.
- `O_T_EE`, Jacobians, mass matrix, Coriolis and gravity come from the same URDF as the simulated robot, so franky's
  `robot.model` matches the simulation.

## Working on franky-sim

### Layout

- `franky_sim/franka_server.py`: TCP/UDP server shared by robot and gripper (connection handshake, message framing,
  command dispatch).
- `franky_sim/franka_robot_protocol.py`: robot commands and the per-version wire format (`RobotProtocolVersion`,
  `ROBOT_PROTOCOL_VERSIONS`: command IDs, status codes, state layout and UDP command size of each server version).
- `franky_sim/franka_robot_server.py`: robot server; maps motion and controller modes onto the simulator's control
  functions. `franka_robot_state.py`: robot state and its packing per version. `franka_gripper_*.py`: gripper.
- `franky_sim/base_simulator.py`: `BaseRobot` (control laws, state tracking, kinematics via pinocchio) and
  `BaseSimulator`. `mujoco_simulator.py`, `genesis_simulator.py`: the backends. `simulation_server.py`: the 1 kHz loop
  (process commands → step → send state).
- `franky_sim/model_library/`: the model library for libfranka < 0.18 clients (`fcimodels.c`, generated from the URDF,
  plus the build and lookup logic).
- `franky_sim/assets/`: FR3 URDF and MJCF with meshes. `franky_sim/urdf.py`: URDF variants served to clients.
- `tests/`: pytest suites against real franky clients. `examples/`: runnable examples (not linted).

### How a command reaches MuJoCo

The client's TCP commands (`Move`, `SetCollisionBehavior`, ...) are decoded with the client's protocol version and
handled by `franka_robot_server.py`. During a motion, each UDP command updates the target, and `_post_process_commands`
calls `BaseRobot.joint_position_control`, `cartesian_position_control`, `torque_control` and so on once per tick.
These compute joint torques that the backend applies (`qfrc_applied` in MuJoCo) before the step. Afterwards
`BaseRobot.state` assembles the robot state, which is packed in the client's layout and sent over UDP.

### Building and testing

- `pip install -e ".[dev]"` and `pip install franky-control`; `install_hooks.sh` additionally sets up pre-commit.
- `pytest tests/`; `addopts` needs `pytest-cov`, or pass `-o addopts=""`. Every test starts its own simulation on a
  free loopback address.
- To test another server version, install the matching franky wheel from the per-version index without letting
  PyPI shadow it:
  `pip install --pre --no-deps franky-control --index-url "<index>/N/"`, then `pip install franky-control` for its
  dependencies. Use pip: uv prefers `--extra-index-url` over the index and ignores the per-version wheel. With
  `FRANKY_SIM_EXPECTED_SERVER_VERSION=N`, the tests also check that the client spoke version N. CI runs this for every
  version in franky's dev index and Python 3.10 to 3.14 (`.github/workflows/test.yml`).
- To test unreleased franky or libfranka changes, build them into a private prefix instead of installing system-wide:
  build ruckig and libfranka with `-DCMAKE_INSTALL_PREFIX=<prefix>`, then franky with
  `CMAKE_PREFIX_PATH=<prefix>:<pybind11 cmake dir> CMAKE_ARGS=-DBUILD_PYTHON_STUBS=OFF pip install <franky>` and run
  with `LD_LIBRARY_PATH=<prefix>/lib`. The environment variable `CMAKE_PREFIX_PATH` separates paths with `:`. Old
  libfranka releases need missing includes added for current gcc (`<stdexcept>` in `src/control_types.cpp` and
  `<string>` in `include/franka/control_tools.h` for 0.7.1).
- `python -m franky_sim.model_library [--arch x64|arm64|...]` builds the model library into
  `franky_sim/model_library/prebuilt/` (gitignored). The publish workflow builds the x64 and arm64 libraries into the
  wheel. Its file name contains a hash of `fcimodels.c` and the robot parameters, so changing either one rebuilds it.

### Changing the protocol

- Take wire formats from libfranka's `research_interface` headers of the matching release (`libfranka-common`
  submodule), never from memory. Command IDs, status enums, the robot state layout and the UDP command size all
  differ between versions.
- A new server version needs a `RobotProtocolVersion` entry in `ROBOT_PROTOCOL_VERSIONS` and a matching update of
  `tests/test_protocol_versions.py` (message sizes, command IDs). CI picks up the new version from franky's index on
  its own.
- After protocol changes, run the tests against at least the oldest (3), a middle and the newest server version.

### Conventions

- Run `pre-commit run --files <files>` before committing: black and isort (line length 100) and flake8 with
  docstring checks, for `franky_sim/` and `tests/`.
- Commit messages are in the past tense, e.g. "Added support for ...", "Fixed ...".
- Keep comments short and limited to non-obvious constraints.
