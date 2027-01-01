"""Run controllers on the same seeds and summarise the results."""
import pandas as pd

from environment.traffic_env import TrafficEnv
from evaluation.dqn_policy import DQNPolicy
from evaluation.fixed_time import FixedTimePolicy
from evaluation.metrics import compute_metrics, percent_improvement, read_tripinfo

import os
import tempfile

BEST_GREEN = {"low": 10, "medium": 10, "high": 10, "uneven": 40}   # from validation seeds


class FixedBestPolicy(FixedTimePolicy):
    """Fixed-time plan whose green length depends on the scenario (tuned on validation seeds)."""

    def __init__(self, scenario):
        super().__init__(BEST_GREEN[scenario])


def run_one(policy, scenario, seed, env):
    with tempfile.TemporaryDirectory() as tmp:
        trip_path = os.path.join(tmp, "tripinfo.xml")
        state = env.reset(scenario, seed, tripinfo_path=trip_path)
        info = {"green_elapsed": 0}
        queue_samples, done = [], False
        while not done:
            state, _, done, info = env.step(policy.act(state, info))
            queue_samples.append(info["mean_queue"])
        left = env.vehicles_in_network()
        violations = info["safety_violations"]
        ns, ew = info["ns_green_seconds"], info["ew_green_seconds"]
        env.close()
        waits, durs = read_tripinfo(trip_path)
    m = compute_metrics(waits, durs, queue_samples, left)
    m["safety_violations"] = violations
    m["ns_green_share"] = ns / (ns + ew) if (ns + ew) else 0.0
    return m


def evaluate_all(checkpoint, scenarios, seeds, episode_seconds=3600):
    env = TrafficEnv(overrides={"episode_seconds": episode_seconds})
    dqn = DQNPolicy(checkpoint)
    rows = []
    for sc in scenarios:
        controllers = {
            "dqn_best": dqn,
            "fixed_30": FixedTimePolicy(30),
            "fixed_best": FixedBestPolicy(sc),
        }
        for seed in seeds:
            for name, policy in controllers.items():
                m = run_one(policy, sc, seed, env)
                m.update(controller=name, scenario=sc, seed=seed, episode_seconds=episode_seconds)
                rows.append(m)
                print(f"{sc:<6} seed{seed} {name:<10} wait={m['mean_wait']:6.1f} "
                      f"queue={m['mean_queue']:5.1f} thru={m['throughput']} "
                      f"left={m['vehicles_left']} nsShare={m['ns_green_share']:.2f}")
    return pd.DataFrame(rows)


def summarise(df, baseline="fixed_best", candidate="dqn_best"):
    """Per-scenario mean and std of each controller, plus percent improvement vs a baseline."""
    cols = ["mean_wait", "mean_queue", "mean_travel_time", "throughput", "vehicles_left", "ns_green_share"]
    agg = df.groupby(["scenario", "controller"])[cols].agg(["mean", "std"]).round(2)
    means = df.groupby(["scenario", "controller"])[cols].mean()
    rows = []
    for sc in df["scenario"].unique():
        b, c = means.loc[(sc, baseline)], means.loc[(sc, candidate)]
        rows.append({
            "scenario": sc,
            "wait_improvement_%": round(percent_improvement(b["mean_wait"], c["mean_wait"]), 1),
            "queue_improvement_%": round(percent_improvement(b["mean_queue"], c["mean_queue"]), 1),
            "travel_improvement_%": round(percent_improvement(b["mean_travel_time"], c["mean_travel_time"]), 1),
            "throughput_change_%": round(-percent_improvement(b["throughput"], c["throughput"]), 1),
        })
    return agg, pd.DataFrame(rows)