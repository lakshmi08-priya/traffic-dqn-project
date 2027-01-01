"""Evaluate the best DQN checkpoint against fixed-time plans on unseen seeds 0-4."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.evaluate import evaluate_all, summarise  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="models/dqn_sumo_best.pt")
p.add_argument("--scenarios", nargs="+", default=["low", "medium", "high", "uneven"])
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
p.add_argument("--episode-seconds", type=int, default=3600)
p.add_argument("--out", default="results/csv/evaluation.csv")
a = p.parse_args()

df = evaluate_all(a.checkpoint, a.scenarios, a.seeds, a.episode_seconds)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
df.to_csv(a.out, index=False)

agg, imp = summarise(df)
print("\n=== mean / std over seeds ===")
print(agg.to_string())
print("\n=== DQN vs best fixed-time (positive = DQN better, except throughput) ===")
print(imp.to_string(index=False))
print("\nmax safety violations:", int(df["safety_violations"].max()))
print("Saved", a.out)