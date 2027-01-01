"""Train the DQN on SUMO with periodic validation and best-model saving."""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.dqn_agent import DQNAgent, load_dqn_config  # noqa: E402
from environment.traffic_env import TrafficEnv  # noqa: E402
from evaluation.fixed_time import FixedTimePolicy, run_episode  # noqa: E402

SCENARIOS = ["low", "medium", "high", "uneven"]
TRAIN_SEED_BASE = 100   # training seeds 100-149; validation 200-202; final evaluation 0-4
VAL_SEEDS = [200, 201, 202]
# Mean wait on validation seeds for the best fixed green per scenario
# (10 s, 10 s, 10 s, 40 s), from scripts/check_green_times.py.
BEST_FIXED_WAITS = {"low": 5.7, "medium": 6.4, "high": 8.5, "uneven": 56.8}

class GreedyAgentPolicy:
    """Wrap a live agent so run_episode can evaluate it greedily."""

    def __init__(self, agent):
        self.agent = agent

    def act(self, state, info):
        return self.agent.select_action(state, greedy=True)


def validate(policy, env, baseline=None, episode_seconds=1800):
    """Mean wait per scenario (averaged over validation seeds). Returns (waits, score)."""
    waits = {}
    for sc in SCENARIOS:
        waits[sc] = float(np.mean([
            run_episode(policy, sc, s, env=env, episode_seconds=episode_seconds)["mean_wait"]
            for s in VAL_SEEDS]))
    score = float(np.mean([waits[sc] / baseline[sc] for sc in SCENARIOS])) if baseline else None
    return waits, score


def train(episodes, episode_seconds, out_path, log_path, seed=0, dqn_overrides=None,
          val_every=10, best_path=None, validate_enabled=True):
    env = TrafficEnv(overrides={"episode_seconds": episode_seconds})
    agent = DQNAgent(env.state_dim, env.n_actions,
                     load_dqn_config(overrides=dqn_overrides), seed=seed)
    rng = np.random.default_rng(seed)
    best_path = best_path or out_path.replace(".pt", "_best.pt")

    baseline, best_score = None, float("inf")
    if validate_enabled:
               baseline = BEST_FIXED_WAITS   # best fixed green per scenario, found on validation seeds
               print("best-fixed validation waits:", baseline)
    rows = []
    for ep in range(1, episodes + 1):
        scenario = SCENARIOS[(ep - 1) % len(SCENARIOS)]
        route_seed = TRAIN_SEED_BASE + int(rng.integers(0, 50))
        state = env.reset(scenario, route_seed)
        done, ep_return, losses, steps, switches = False, 0.0, [], 0, 0
        t0 = time.time()
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.store(state, action, reward, next_state, False)   # time limit, not terminal
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
            state, ep_return = next_state, ep_return + reward
            steps += 1
            switches += info["switched"]
        agent.decay_epsilon()
        row = {"episode": ep, "scenario": scenario, "route_seed": route_seed,
               "return": ep_return, "epsilon": agent.epsilon,
               "loss": float(np.mean(losses)) if losses else float("nan"),
               "steps": steps, "switches": switches,
               "switch_fraction": switches / steps,
               "arrived": info["arrived_total"], "safety_violations": info["safety_violations"],
               "val_score": float("nan"), "seconds": round(time.time() - t0, 1)}

        if validate_enabled and (ep % val_every == 0 or ep == episodes):
            waits, score = validate(GreedyAgentPolicy(agent), env, baseline, episode_seconds)
            row["val_score"] = score
            tag = ""
            if score < best_score:
                best_score = score
                agent.save(best_path)
                tag = "  <-- new best"
            print(f"   validation: score={score:.3f} (1.0 = fixed-time) "
                  f"waits={ {k: round(v, 1) for k, v in waits.items()} }{tag}")

        rows.append(row)
        print(f"ep {ep:3d} {scenario:<6} return={ep_return:8.2f} eps={agent.epsilon:.3f} "
              f"loss={row['loss']:.4f} switch%={100 * row['switch_fraction']:.0f} "
              f"arrived={row['arrived']} ({row['seconds']}s)")
        agent.save(out_path)
        pd.DataFrame(rows).to_csv(log_path, index=False)
    env.close()
    return agent


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--episode-seconds", type=int, default=1800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--epsilon-decay", type=float, default=None)
    p.add_argument("--out", default="models/dqn_sumo.pt")
    p.add_argument("--log", default="results/csv/training_log.csv")
    a = p.parse_args()
    os.makedirs("results/csv", exist_ok=True)
    overrides = {"epsilon_decay": a.epsilon_decay} if a.epsilon_decay is not None else None
    train(a.episodes, a.episode_seconds, a.out, a.log, a.seed,
          dqn_overrides=overrides, val_every=a.val_every)
    print(f"\nSaved {a.out}, best model, and {a.log}")