"""Does a shorter fixed green already beat 30 s? Validation seeds only (200-202)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.traffic_env import TrafficEnv  # noqa: E402
from evaluation.fixed_time import FixedTimePolicy, run_episode  # noqa: E402

env = TrafficEnv(overrides={"episode_seconds": 1800})
print("mean wait (s) per scenario, fixed-time with different green lengths")
print(f"{'green':>6} {'low':>7} {'medium':>7} {'high':>7} {'uneven':>7}")
for g in [10, 15, 20, 30, 40]:
    row = []
    for sc in ["low", "medium", "high", "uneven"]:
        w = np.mean([run_episode(FixedTimePolicy(g), sc, s, env=env, episode_seconds=1800)["mean_wait"]
                     for s in [200, 201, 202]])
        row.append(w)
    print(f"{g:>6} " + " ".join(f"{x:7.1f}" for x in row))