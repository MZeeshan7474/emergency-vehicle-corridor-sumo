"""Watch one control method live in the SUMO window.

    python run_demo.py --method learned
    python run_demo.py --method none --demand 7000 --seed 3
    python run_demo.py --method distance --distance 250

Methods: fixed, none (adaptive signals without priority), distance, queue, learned.
The ambulance is the red vehicle with the red ring around it.
"""
import argparse

import numpy as np

from evc.controllers import (N_ACTIONS, OBS_DIM, Controller, DistanceRule, LearnedPriority,
                             QueueRule, run)
from evc.policy import ActorCritic


def make(method: str, args):
    if method == "fixed":
        return Controller("fixed")
    if method == "none":
        return Controller("adaptive")
    if method == "distance":
        return DistanceRule("adaptive", args.distance)
    if method == "queue":
        return QueueRule("adaptive", margin=args.margin)
    model = ActorCritic.load(args.model, OBS_DIM, N_ACTIONS)
    return LearnedPriority(model, rng=np.random.default_rng(args.seed), greedy=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["fixed", "none", "distance", "queue", "learned"], default="learned")
    ap.add_argument("--demand", type=int, default=7000, help="vehicles per hour")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=int, default=1500, help="simulated seconds to show")
    ap.add_argument("--distance", type=float, default=250.0)
    ap.add_argument("--margin", type=float, default=20.0)
    ap.add_argument("--model", type=str, default="models/priority_policy.npz")
    ap.add_argument("--no-gui", action="store_true", help="run without the window and print the result")
    args = ap.parse_args()

    marked = set()

    def mark(sim):                       # draw a ring around each ambulance
        for vid in sim.active:
            if vid not in marked:
                marked.add(vid)
                try:
                    sim.t.vehicle.highlight(vid, (255, 0, 0, 255), 30, -1, -1, 0)
                except Exception:
                    pass

    ctrl = make(args.method, args)
    res = run(ctrl, seed=args.seed, vehicles_per_hour=args.demand, stop_at=args.duration,
              gui=not args.no_gui, on_step=None if args.no_gui else mark)
    print(f"{ctrl.name}: ambulance travel time {res['amb_travel_time']:.1f} s over {res['ambulances']} trips, "
          f"delay of other vehicles {res['others_time_loss']:.1f} s")


if __name__ == "__main__":
    main()
