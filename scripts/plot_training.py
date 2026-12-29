"""Plot training curves from results/csv/training_log.csv."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results/csv/training_log.csv")
os.makedirs("results/graphs", exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"results/graphs/{name}", dpi=130)
    plt.close(fig)
    print("saved", name)


# Return per scenario (scenarios have different scales, so plot them separately)
fig, ax = plt.subplots(figsize=(8, 4))
for sc, g in df.groupby("scenario"):
    ax.plot(g["episode"], g["return"], marker=".", label=sc, alpha=0.7)
ax.set(xlabel="episode", ylabel="episode return", title="Training return by scenario")
ax.legend()
save(fig, "training_return.png")

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(df["episode"], df["epsilon"])
ax.set(xlabel="episode", ylabel="epsilon", title="Epsilon decay")
save(fig, "training_epsilon.png")

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(df["episode"], df["loss"])
ax.set(xlabel="episode", ylabel="mean loss", title="Training loss")
save(fig, "training_loss.png")

v = df.dropna(subset=["val_score"])
if len(v):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(v["episode"], v["val_score"], marker="o")
    ax.axhline(1.0, color="gray", linestyle="--", label="fixed-time = 1.0")
    ax.set(xlabel="episode", ylabel="validation score (lower is better)",
           title="Validation: mean wait ratio vs fixed-time")
    ax.legend()
    save(fig, "validation_score.png")

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(df["episode"], 100 * df["switch_fraction"])
ax.set(xlabel="episode", ylabel="% of steps that SWITCH", title="Switch fraction (behaviour check)")
save(fig, "switch_fraction.png")