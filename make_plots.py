"""Draw the figures for the README from the saved results.

    python make_plots.py

Reads results/summary.csv, results/evaluation.csv and the training log, and writes:

    results/tradeoff.png          ambulance travel time against the delay of other traffic
    results/travel_time.png       both measures for five named methods at each demand
    results/training.png          learning curve
    results/policy_behaviour.png  when the learned policy asks for green
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evc.controllers import N_ACTIONS, OBS_DIM
from evc.policy import ActorCritic, log_softmax

INK, MUTED, GRID = "#28282a", "#6e6e6e", "#e6e6e2"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#d9622b", "#00b894", "#f2a600", "#8a8a86"
OUT = "results"


def style(ax, title=None, xlabel=None, ylabel=None, grid="y"):
    if title:
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9.5)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c4")


def load_summary():
    rows = list(csv.DictReader(open(os.path.join(OUT, "summary.csv"))))
    for r in rows:
        for k, v in r.items():
            if k.endswith("_mean") or k.endswith("_sd"):
                r[k] = float(v)
        r["demand"] = int(r["demand"])
    return rows


def plot_tradeoff(rows):
    demands = sorted({r["demand"] for r in rows})
    fig, axes = plt.subplots(1, len(demands), figsize=(4.4 * len(demands), 4.3), squeeze=False)
    families = [("distance", "Distance rule", BLUE, "o"), ("queue", "Queue rule", AQUA, "D"),
                ("distance_own", "Distance rule, own approach", YELLOW, "^"),
                ("queue_own", "Queue rule, own approach", GREY, "v")]
    for ax, demand in zip(axes[0], demands):
        sub = [r for r in rows if r["demand"] == demand]
        for fam, label, color, marker in families:
            pts = sorted([r for r in sub if r["family"] == fam], key=lambda r: r["amb_travel_time_mean"])
            if pts:
                ax.plot([p["amb_travel_time_mean"] for p in pts], [p["others_delay_mean"] for p in pts],
                        color=color, linewidth=1.5, marker=marker, markersize=6, markeredgecolor="white",
                        markeredgewidth=1.2, label=label)
        none = [r for r in sub if r["method"] == "Adaptive, no priority"]
        if none:
            ax.scatter([none[0]["amb_travel_time_mean"]], [none[0]["others_delay_mean"]], marker="s", s=55,
                       color=INK, zorder=4, label="No priority")
        learned = [r for r in sub if r["family"] == "learned"]
        if learned:
            ax.scatter([learned[0]["amb_travel_time_mean"]], [learned[0]["others_delay_mean"]], marker="*",
                       s=330, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=5, label="Learned policy")
        style(ax, f"{demand:,} vehicles per hour", "Ambulance travel time (s)",
              "Average delay of other vehicles (s)" if demand == demands[0] else None, grid="both")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=len(labels), loc="upper left",
               bbox_to_anchor=(0.005, 0.93), labelcolor=INK, handlelength=1.6, columnspacing=1.3)
    fig.suptitle("Priority for the ambulance against delay for everyone else (lower left is better)",
                 x=0.012, ha="left", fontsize=12, color=INK)
    fig.text(0.012, 0.012, "Each point on a line is one setting of that rule. All methods use adaptive signals "
             "as the base plan. Means over the evaluation seeds.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(os.path.join(OUT, "tradeoff.png"), dpi=160)
    plt.close(fig)


SHOWN = [("Fixed-time, no priority", "Fixed-time,\nno priority", GREY),
         ("Adaptive, no priority", "Adaptive,\nno priority", INK),
         ("Distance rule 250 m", "Distance rule\n250 m", BLUE),
         ("Queue rule 20 s", "Queue rule\n20 s", AQUA),
         ("Learned policy", "Learned\npolicy", ORANGE)]


def plot_travel_time(rows):
    """Both measures for five named methods at each demand level."""
    demands = sorted({r["demand"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    width = 0.16
    for ax, key, title in zip(axes, ("amb_travel_time", "others_delay"),
                              ("Ambulance travel time (s)", "Average delay of other vehicles (s)")):
        for j, (method, label, color) in enumerate(SHOWN):
            vals, errs = [], []
            for demand in demands:
                r = [x for x in rows if x["demand"] == demand and x["method"] == method][0]
                vals.append(r[key + "_mean"]); errs.append(r[key + "_sd"])
            x = np.arange(len(demands)) + (j - 2) * (width + 0.015)
            ax.bar(x, vals, width=width, color=color, label=label.replace("\n", " "))
            ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor="#555555", elinewidth=0.9, capsize=2)
            for xi, v, e in zip(x, vals, errs):
                ax.text(xi, v + e + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(np.arange(len(demands)), [f"{d:,} vehicles per hour" for d in demands])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        style(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, ncol=5, loc="upper left",
               bbox_to_anchor=(0.005, 0.99))
    fig.text(0.012, 0.012, "Whiskers: one standard deviation over seeds. The two rules shown are single "
             "settings; the trade-off figure shows all settings.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(os.path.join(OUT, "travel_time.png"), dpi=160)
    plt.close(fig)


def plot_training(log_path="models/priority_policy_log.json"):
    log = json.load(open(log_path))
    it = np.array([e["iter"] for e in log])
    k = 8
    smooth = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, key, title, mult in zip(axes, ("amb_travel_time", "others_time_loss", "priority_share"),
                                    ("Ambulance travel time (s)", "Average delay of other vehicles (s)",
                                     "Decisions that ask for green (%)"), (1, 1, 100)):
        y = np.array([e[key] for e in log]) * mult
        ax.plot(it, y, color=ORANGE, linewidth=1, alpha=0.3)
        ax.plot(it[k - 1:], smooth(y), color=ORANGE, linewidth=2)
        ax.set_ylim(bottom=0)
        style(ax, title, "Training iteration")
    fig.text(0.012, 0.012, f"Thick lines: moving average over {k} iterations. Training mixes three demand levels "
             "and uses more frequent ambulances than the evaluation.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "training.png"), dpi=160)
    plt.close(fig)


def plot_behaviour(model_path="models/priority_policy.npz"):
    """Probability that the policy asks for green, as the ambulance approaches."""
    model = ActorCritic.load(model_path, OBS_DIM, N_ACTIONS)
    free_speed = 13.89 * 1.5
    dist = np.linspace(0, 600, 121)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    shades = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]
    for ax, cross, title in zip(axes, (2, 20), ("Cross street nearly empty (2 vehicles waiting)",
                                                "Cross street busy (20 vehicles waiting)")):
        for queue, color in zip((0, 6, 12, 20), shades):
            obs = np.zeros((len(dist), OBS_DIM), np.float32)
            obs[:, 0] = np.minimum(dist, 800) / 800
            obs[:, 1] = np.minimum(dist / free_speed, 40) / 40
            obs[:, 2] = np.floor(dist / 200) / 4
            obs[:, 3] = queue / 30
            obs[:, 4] = min(queue + 4, 50) / 50
            obs[:, 5] = cross / 40
            obs[:, 6] = 0.1
            obs[:, 8] = 10 / 60
            obs[:, 10] = 8 / 50
            obs[:, 11] = 0.7 if queue == 0 else 0.4
            p = np.exp(log_softmax(model.actor.forward(obs)))
            ax.plot(dist, 100 * (1 - p[:, 0]), color=color, linewidth=2, label=f"{queue} vehicles queued ahead")
        ax.set_ylim(0, 100)
        ax.set_xlim(600, 0)
        style(ax, title, "Distance from the ambulance to the signal (m)",
              "Chance of asking for green (%)" if cross == 2 else None)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right",
                   title="Queue in front of the ambulance", title_fontsize=9)
    fig.suptitle("When the learned policy asks for green (signal currently red for the ambulance)",
                 x=0.012, ha="left", fontsize=12, color=INK)
    fig.text(0.012, 0.012, "The network is probed with typical values for the other inputs. The steps at 400 m and 200 m "
             "are where the ambulance passes a signal and this one becomes one signal closer.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(os.path.join(OUT, "policy_behaviour.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    rows = load_summary()
    plot_tradeoff(rows)
    plot_travel_time(rows)
    if os.path.exists("models/priority_policy_log.json"):
        plot_training()
    if os.path.exists("models/priority_policy.npz"):
        plot_behaviour()
    print("wrote results/tradeoff.png, travel_time.png, training.png, policy_behaviour.png")


if __name__ == "__main__":
    main()
