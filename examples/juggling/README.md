# Two-arm juggling

Two Franka FR3 arms keep three or five balls in a cascade under real gravity, in real time.  Everything
runs in MuJoCo through franky-sim and is controlled through the normal [franky](https://github.com/TimSchneider42/franky)
client API: the demo talks to the simulated robots exactly like it would talk to real ones, using franky's
torque interface.  The balls are caught, held and thrown physically by the grippers.

```bash
pip install franky-sim[franky]
cd examples
python -m juggling --balls 5
```

opens the MuJoCo viewer and juggles for 60 s.  Options: `--balls 3|5` (default 5), `--duration` (simulated
seconds), `--headless` (no viewer, simulation runs as fast as it can).  Every throw, catch and drop is
logged; a 30 s run gives about 84 throws / 83 catches / 0 drops with three balls and 117 / 116 / 0 with
five.

## How it works

* **Pattern** (`config.py`).  For an `n`-ball cascade every ball's period (flight + dwell) is `n` beats.
  With five balls, a 0.25 s beat, 0.21 s of hand travel and 1.11 m between the hands this gives 0.96 s
  flights: throws of 4.85 m/s at 76°, apex 1.13 m above the hands.  With three balls (0.35 s beat) the
  throws are 3.5 m/s at 58°.
* **Geometry** (`scene.py`).  The robots stand on pedestals side by side and juggle in the frontal plane.
  Each hand catches on the outside of its lane and throws from the inside, so the balls cross in the
  middle like in the classic cascade; the two lanes are staggered a few centimetres in depth so the
  balls cannot collide.  The hand's axis points along the throw direction: the incoming ball arrives
  from exactly the opposite direction and flies straight into the pocket between the fingers.  The key
  poses are solved by IK from a fixed posture; the second arm is the mirror image of the first.
* **Arm control** (`arm.py`, `kinematics.py`).  A real FR3 cannot throw at 4.85 m/s, so the arms are
  driven through franky's `JointImpedanceTrackingMotion`: each arm streams a joint reference (position,
  velocity and an inverse-dynamics feed-forward torque computed with pinocchio) at 1 kHz and franky's
  impedance controller turns it into torques.  The hand never stops.  At every release the arm plans one
  continuous cycle of quintic joint polynomials: follow-through → meet the incoming ball at its
  predicted landing point when it arrives, moving with it → short straight retreat while the fingers
  close → scoop → straight run-up along the throw direction → throw pose on the beat, with the joint
  velocities that give the throw velocity.  The hand keeps its orientation throughout, so the palm
  pushes the ball along the throw direction.  Landing errors are fed back into the commanded release
  velocity.
* **Grasp** (`referee.py`, `scene.py`).  The referee runs inside the simulation loop: it closes the
  fingers when a free ball is within 3 cm of the palm, opens them 20 ms before the hand's velocity peak
  and counts a throw once the ball has left the palm.  Holding a ball needs custom fingertips (30×30 mm
  pads that clamp the ball at its equator), torsional and rolling friction on the ball (`condim=6`) and
  MuJoCo's no-slip solver; otherwise the ball spins on the pinch axis or creeps down the tilted palm.
* **Liberties taken in the simulator** (`scene.py`, `raise_simulator_limits`).  franky-sim clips
  torques to the FR3's limits and the finger speed and force to the Franka Hand's (0.05 m/s, 70 N).
  The demo raises the torque limits 24×, lets the fingers move at 0.5 m/s (with 0.05 m/s they would
  need 0.3 s to close, longer than the dwell) and squeeze with 30 N each.  Everything else — gravity,
  contacts, timing — is real.  To do so, it replaces methods of franky-sim's simulated robot, so it
  relies on franky-sim internals that may change between versions.

Layout: `__main__.py` (CLI and initial state), `config.py` (all parameters), `scene.py` (robots,
fingertips, balls, pedestals, hand orientation, key poses), `kinematics.py` (FK, Jacobians, IK),
`referee.py` (catch/release bookkeeping), `arm.py` (trajectories and the control thread of one arm).
