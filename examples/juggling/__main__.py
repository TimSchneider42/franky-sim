"""Two Franka FR3 arms juggling: ``python -m juggling --balls 5``."""

import argparse
import math
import time

import numpy as np

from franky_sim import SimulationServer

from .arm import ArmController
from .config import JuggleConfig
from .kinematics import ArmKinematics
from .referee import Referee
from .scene import arm_frames, build_scene, key_configs, spots


def main() -> None:
    parser = argparse.ArgumentParser(description="Two Franka FR3 arms juggling in franky-sim")
    parser.add_argument("--balls", type=int, default=5, choices=[3, 5])
    parser.add_argument("--duration", type=float, default=60.0, help="simulated seconds")
    parser.add_argument(
        "--headless", action="store_true", help="run without the MuJoCo viewer, as fast as possible"
    )
    args = parser.parse_args()

    cfg = JuggleConfig.for_balls(args.balls)
    t_start = time.time()

    def log(msg: str) -> None:
        print(f"{time.time() - t_start:6.2f}s  {msg}", flush=True)

    log(cfg.describe())
    frames = arm_frames(cfg)
    configs = key_configs(cfg, frames, ArmKinematics())
    sim, robots = build_scene(
        cfg, frames, [q_catch for _, q_catch in configs], headless=args.headless
    )
    with sim, SimulationServer(sim) as server:
        referee = Referee(cfg, sim, robots, log=log)
        # arms 0 and 1 start with a ball in hand; the other balls are fed from above their lane,
        # timed like the throws that would have preceded the start
        referee.give_ball(0, 0)
        referee.give_ball(1, 1)
        for ball in range(2, cfg.n_balls):
            to_arm = ball % 2
            catch = spots(cfg, frames[to_arm])[0]
            throw = spots(cfg, frames[1 - to_arm])[1]
            height = cfg.apex_height + 0.35 * ((ball - 2) // 2)
            t_fall = math.sqrt(2.0 * height / cfg.gravity)
            horizontal = (catch - throw) / np.linalg.norm(catch - throw)
            start = catch - 0.5 * cfg.throw_range * horizontal + np.array([0.0, 0.0, height])
            t_arrive = cfg.first_throw_time + (ball - 2) * cfg.beat + cfg.empty_time + 0.02
            referee.feed_ball(
                ball, start, t_arrive - t_fall, 0.5 * cfg.throw_range / t_fall * horizontal, to_arm
            )

        arms = [
            ArmController(cfg, frames[i], robots[i].hostname, referee, *configs[i], log=log)
            for i in range(2)
        ]
        for arm in arms:
            arm.start()

        server.run_async(realtime=not args.headless)
        try:
            while referee.t < args.duration:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        for arm in arms:
            arm.stop_event.set()
            arm.join()
    log(f"done: {referee.throws} throws, {referee.catches} catches, {referee.drops} drops")


if __name__ == "__main__":
    main()
