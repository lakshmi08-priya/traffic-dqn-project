"""Comparison graphs and summary tables from the evaluation CSVs (runs A and B)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = {"run_A": "results/csv/evaluation_run_A.csv", "run_B": "results/csv/evaluation_run_B.csv"}
SCEN = ["low", "medium", "high", "uneven"]
os.makedirs("results/graphs", exist_ok=True)

frames = []
for run, path in RUNS.items():
    d = pd.read_csv(path)
    d["controller"] = d["controller"].replace({"dqn_best": f"dqn_{run}"})
    frames.append(d)
df = pd.concat(frames)
# fixed plans appear in both files with identical results (deterministic), keep one copy
df = df.drop_duplicates(subset=["controller", "scenario", "seed"])
ctrls = ["fixed_30", "fixed_best", "dqn_run_A", "dqn_run_B"]

# 1) grouped bar chart per metric
for metric, label in [("mean_wait", "mean wait per vehicle (s)"), ("mean_queue", "mean queue length (vehicles)"),
                      ("mean_travel_time", "mean travel time (s)")]:
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    for i, c in enumerate(ctrls):
        g = df[df.controller == c].groupby("scenario")[metric]
        m = g.mean().reindex(SCEN)
        s = g.std().reindex(SCEN)
        ax.bar(np.arange(4) + i * w, m, w, yerr=s, capsize=2, label=c)
    ax.set_xticks(np.arange(4) + 1.5 * w)
    ax.set_xticklabels(SCEN)
    ax.set_ylabel(label)
    ax.set_title(f"{label}: error bars = std over 5 seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"results/graphs/compare_{metric}.png", dpi=130)
    plt.close(fig)
    print("saved compare_", metric)

# 2) per-seed uneven waits (shows the variability)
fig, ax = plt.subplots(figsize=(7, 4))
u = df[df.scenario == "uneven"].pivot(index="seed", columns="controller", values="mean_wait")[ctrls]
u.plot(kind="bar", ax=ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, title=None)
ax.set_ylabel("mean wait (s)")
ax.set_title("Uneven traffic: wait per test seed")
fig.tight_layout()
fig.savefig("results/graphs/uneven_per_seed.png", dpi=130)
plt.close(fig)
print("saved uneven_per_seed")

# 3) summary table with percent improvement vs fixed_best and fixed_30
means = df.groupby(["scenario", "controller"])[["mean_wait", "mean_queue", "mean_travel_time", "throughput"]].mean()
rows = []
for sc in SCEN:
    for run in ["dqn_run_A", "dqn_run_B"]:
        r = {"scenario": sc, "controller": run}
        for base in ["fixed_best", "fixed_30"]:
            for m in ["mean_wait", "mean_queue", "mean_travel_time"]:
                b, c = means.loc[(sc, base), m], means.loc[(sc, run), m]
                r[f"{m}_vs_{base}_%"] = round((b - c) / b * 100, 1)
        rows.append(r)
tbl = pd.DataFrame(rows)
tbl.to_csv("results/csv/summary_improvements.csv", index=False)
df.groupby(["scenario", "controller"])[["mean_wait", "mean_queue", "mean_travel_time", "throughput",
                                        "vehicles_left"]].agg(["mean", "std"]).round(2).to_csv(
    "results/csv/summary_means.csv")
print(tbl.to_string(index=False))
print("saved summary_improvements.csv and summary_means.csv")