"""Compare every control method on identical traffic.

    python evaluate.py
    python evaluate.py --seeds 20 --demand 5000 7000 8000

Each seed fixes the traffic and the ambulance trips, so all methods face the
same situation. Writes results/evaluation.csv (one row per run) and
results/summary.csv (mean and standard deviation per method and demand).
"""
import argparse
import csv
import os
import statistics as st
from multiprocessing import Pool

import numpy as np

from evc.controllers import N_ACTIONS, OBS_DIM, Controller, DistanceRule, LearnedPriority, QueueRule, run
from evc.policy import ActorCritic

DISTANCES = [50, 100, 150, 250, 400]
MARGINS = [5, 10, 20]


def methods(model_path):
    out = [("fixed", "none", "Fixed-time, no priority", lambda s: Controller("fixed")),
           ("adaptive", "none", "Adaptive, no priority", lambda s: Controller("adaptive"))]
    for d in DISTANCES:
        out.append(("adaptive", "distance", f"Distance rule {d} m", lambda s, d=d: DistanceRule("adaptive", d)))
    for m in MARGINS:
        out.append(("adaptive", "queue", f"Queue rule {m} s", lambda s, m=m: QueueRule("adaptive", margin=m)))
    for d in (150, 250, 400):
        out.append(("adaptive", "distance_own", f"Distance rule {d} m, own approach",
                    lambda s, d=d: DistanceRule("adaptive", d, own_phase=True)))
    for m in (10, 20):
        out.append(("adaptive", "queue_own", f"Queue rule {m} s, own approach",
                    lambda s, m=m: QueueRule("adaptive", margin=m, own_phase=True)))
    if os.path.exists(model_path):
        def learned(seed):
            model = ActorCritic.load(model_path, OBS_DIM, N_ACTIONS)
            return LearnedPriority(model, rng=np.random.default_rng(seed), greedy=True)
        out.append(("adaptive", "learned", "Learned policy", learned))
    return out


def job(args):
    index, seed, demand, model_path = args
    base, family, label, make = methods(model_path)[index]
    r = run(make(seed), seed=seed, vehicles_per_hour=demand)
    return {"method": label, "family": family, "base": base, "demand": demand, "seed": seed,
            "amb_travel_time": round(r["amb_travel_time"], 2),
            "amb_waiting_time": round(r["amb_waiting_time"], 2),
            "others_delay": round(r["others_time_loss"], 2),
            "others_waiting_time": round(r["others_waiting_time"], 2),
            "ambulances": r["ambulances"], "ambulances_unfinished": r["ambulances_unfinished"],
            "vehicles": r["vehicles"], "teleports": r["teleports"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--demand", type=int, nargs="+", default=[5000, 7000, 8000], help="vehicles per hour")
    ap.add_argument("--model", type=str, default="models/priority_policy.npz")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    listing = methods(args.model)
    jobs = [(i, seed, demand, args.model) for demand in args.demand
            for i in range(len(listing)) for seed in range(args.seeds)]
    with Pool(args.workers) as pool:
        rows = pool.map(job, jobs)

    with open(os.path.join(args.out, "evaluation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for demand in args.demand:
        print(f"\nDemand {demand} vehicles per hour, {args.seeds} seeds")
        for base, family, label, _ in listing:
            r = [x for x in rows if x["method"] == label and x["demand"] == demand]
            s = {"method": label, "family": family, "demand": demand, "seeds": args.seeds}
            for key in ("amb_travel_time", "amb_waiting_time", "others_delay", "others_waiting_time"):
                vals = [x[key] for x in r]
                s[key + "_mean"] = round(st.mean(vals), 2)
                s[key + "_sd"] = round(st.stdev(vals), 2) if len(vals) > 1 else 0.0
            s["ambulances_unfinished"] = sum(x["ambulances_unfinished"] for x in r)
            s["teleports"] = sum(x["teleports"] for x in r)
            summary.append(s)
            print(f"  {label:34s} ambulance {s['amb_travel_time_mean']:6.1f} s (sd {s['amb_travel_time_sd']:4.1f})   "
                  f"others' delay {s['others_delay_mean']:6.1f} s (sd {s['others_delay_sd']:4.1f})")
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {args.out}/evaluation.csv and {args.out}/summary.csv")


if __name__ == "__main__":
    main()
