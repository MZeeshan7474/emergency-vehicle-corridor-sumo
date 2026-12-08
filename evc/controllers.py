"""Signal controllers: two base plans, two preemption rules and the learned policy.

Copyright (c) 2026 Muhammad Zeeshan Younas

Base plans (what a signal does when no ambulance is near):
    fixed      30 s of green for each direction, in turn
    adaptive   serve the direction with the longer queue (longest queue first)

Priority for the ambulance, added on top of a base plan:
    none             no priority
    distance rule    give green when the ambulance is within D metres
    queue rule       give green early enough to discharge the queue ahead of it
    learned          a neural network decides, signal by signal, every 5 s

A rule can give the green to the ambulance's whole direction (north-south or
east-west) or to its own approach only. The learned policy chooses between
the two, or leaves the signal to its base plan.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .sim import EW, NS, CorridorSim, Signal

MAX_GREEN = 60
HORIZON = 4            # the learned policy controls the next 4 signals on the route
TAIL = 8               # decisions (40 s) a signal is still observed after the ambulance passed
OBS_DIM = 14
N_ACTIONS = 3          # leave to the base plan, green for the direction, green for the approach only


# ------------------------------------------------------------------ base plans
def fixed_plan(sim: CorridorSim) -> Dict[str, int]:
    phase = NS if (sim.time % 66) < 33 else EW
    return {sid: phase for sid in sim.signals}


def adaptive_plan(sim: CorridorSim) -> Dict[str, int]:
    out = {}
    for sid, s in sim.signals.items():
        if s.phase >= 2:                      # coming back from an ambulance phase
            out[sid] = NS if sim.phase_queue(s, NS) >= sim.phase_queue(s, EW) else EW
            continue
        mine, other = sim.phase_queue(s, s.phase), sim.phase_queue(s, 1 - s.phase)
        switch = other > mine or (other > 0 and s.since >= MAX_GREEN) or (mine == 0 and other > 0)
        out[sid] = 1 - s.phase if switch else s.phase
    return out


BASE = {"fixed": fixed_plan, "adaptive": adaptive_plan}


# ----------------------------------------------------------------- controllers
class Controller:
    """Base plan with no priority for the ambulance."""

    name = "no priority"

    def __init__(self, base: str = "adaptive"):
        self.base = BASE[base]

    def decide(self, sim: CorridorSim) -> Dict[str, int]:
        desired = self.base(sim)
        for amb in sim.active.values():
            for stop in sim.upcoming(amb):
                if self.wants_green(sim, amb, stop):
                    desired[stop["tls"]] = stop["own_phase"] if self.own_phase else stop["phase"]
        return desired

    own_phase = False       # True: green for the ambulance's approach only

    def wants_green(self, sim, amb, stop) -> bool:
        return False


class DistanceRule(Controller):
    """Standard preemption: green for the ambulance once it is within D metres."""

    def __init__(self, base: str = "adaptive", distance: float = 150.0, own_phase: bool = False):
        super().__init__(base)
        self.distance, self.own_phase = distance, own_phase
        self.name = f"distance rule ({distance:.0f} m)"

    def wants_green(self, sim, amb, stop) -> bool:
        return stop["dist"] <= self.distance


class QueueRule(Controller):
    """Engineered rule: start early enough to clear the queue on the ambulance's approach.

    The green is requested when the time the ambulance needs to arrive is no
    longer than the time the standing queue needs to drive off, plus a margin.
    """

    def __init__(self, base: str = "adaptive", headway: float = 2.0, margin: float = 6.0,
                 own_phase: bool = False):
        super().__init__(base)
        self.headway, self.margin, self.own_phase = headway, margin, own_phase
        self.name = f"queue rule (margin {margin:.0f} s)"

    def wants_green(self, sim, amb, stop) -> bool:
        eta = stop["dist"] / sim.free_speed
        lanes = 2
        clear = sim.queue(stop["edge"]) / lanes * self.headway + self.margin
        return eta <= clear


class LearnedPriority(Controller):
    """A shared neural network decides for each signal ahead of the ambulance."""

    name = "learned policy"

    def __init__(self, model, base: str = "adaptive", rng: Optional[np.random.Generator] = None,
                 greedy: bool = False, record: bool = False):
        super().__init__(base)
        self.model, self.greedy, self.record = model, greedy, record
        self.rng = rng or np.random.default_rng(0)
        self.traj: Dict[tuple, dict] = {}        # (ambulance, signal) -> experience
        self.finished: List[dict] = []
        self.last_choice: Dict[tuple, int] = {}
        self.tails: Dict[tuple, dict] = {}

    # ---- observation of one signal on the ambulance's route
    def observe(self, sim: CorridorSim, amb, stop) -> np.ndarray:
        s: Signal = sim.signals[stop["tls"]]
        phase = stop["phase"]
        cross = sim.phase_queue(s, 1 - phase)
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0] = min(stop["dist"], 800) / 800
        o[1] = min(stop["dist"] / sim.free_speed, 40) / 40          # arrival time on an empty road
        o[2] = stop["hops"] / HORIZON
        o[3] = min(sim.queue(stop["edge"]), 30) / 30                # queue in front of the ambulance
        o[4] = min(sim.count(stop["edge"]), 50) / 50
        o[5] = min(cross, 40) / 40                                  # queue on the cross street
        o[6] = min(sim.phase_queue(s, phase) - sim.queue(stop["edge"]), 30) / 30
        o[7] = s.phase in (phase, stop["own_phase"]) and s.yellow_left == 0   # ambulance has green
        o[8] = min(s.since, 60) / 60
        o[9] = s.yellow_left > 0
        o[10] = min(sim.count(stop["next_edge"]), 50) / 50          # room after the junction
        o[11] = min(amb.speed / sim.free_speed, 1.0)
        o[12] = self.last_choice.get((amb.id, stop["tls"]), 0) / 2
        o[13] = s.phase == stop["own_phase"]
        return o

    def decide(self, sim: CorridorSim) -> Dict[str, int]:
        desired = self.base(sim)
        keys, obs, stops = [], [], []
        for amb in sim.active.values():
            for stop in sim.upcoming(amb)[:HORIZON]:
                keys.append((amb.id, stop["tls"]))
                obs.append(self.observe(sim, amb, stop))
                stops.append(stop)
        self._close_passed(sim, set(keys))
        if keys:
            obs = np.stack(obs)
            act, logp = self.model.act(obs, self.rng, greedy=self.greedy)
            val = self.model.value(obs) if self.record else np.zeros(len(keys))
            for k, key in enumerate(keys):
                if act[k] == 1:      # green for the ambulance's direction (both ways)
                    desired[stops[k]["tls"]] = stops[k]["phase"]
                elif act[k] == 2:    # green for the ambulance's approach only
                    desired[stops[k]["tls"]] = stops[k]["own_phase"]
                self.last_choice[key] = int(act[k])
                if self.record:
                    tr = self.traj.setdefault(key, {"obs": [], "act": [], "logp": [], "val": [],
                                                    "rew": [], "mask": [], "tls": stops[k]["tls"]})
                    tr["obs"].append(obs[k]); tr["act"].append(int(act[k]))
                    tr["logp"].append(float(logp[k])); tr["val"].append(float(val[k])); tr["mask"].append(True)
        return desired

    # ---- experience bookkeeping for training
    def _close_passed(self, sim, live_keys) -> None:
        if not self.record:
            return
        for key in list(self.traj):
            if key not in live_keys and key not in self.tails:
                self.tails[key] = {"left": TAIL}

    def add_rewards(self, sim: CorridorSim, alpha: float, beta: float) -> None:
        """Called once per decision, after the 5 s that followed it have been simulated."""
        if not self.record:
            return
        slow = {a.id: 1.0 - min(a.speed / sim.free_speed, 1.0) for a in sim.active.values()}
        for key, tr in list(self.traj.items()):
            s = sim.signals[tr["tls"]]
            local = (sim.phase_queue(s, NS) + sim.phase_queue(s, EW)) / 20.0
            r = -alpha * slow.get(key[0], 0.0) - beta * local
            if key in self.tails:                 # the ambulance has passed: only watch the recovery
                tail = self.tails[key]
                tr["obs"].append(np.zeros(OBS_DIM, np.float32)); tr["act"].append(0)
                tr["logp"].append(0.0); tr["val"].append(0.0); tr["mask"].append(False)
                tr["rew"].append(-beta * local)
                tail["left"] -= 1
                if tail["left"] <= 0:
                    self.finished.append(self.traj.pop(key))
                    del self.tails[key]
            elif len(tr["rew"]) < len(tr["act"]):
                tr["rew"].append(r)

    def flush(self) -> List[dict]:
        out = self.finished + [t for t in self.traj.values() if len(t["rew"]) == len(t["act"]) and t["act"]]
        self.finished, self.traj, self.tails = [], {}, {}
        return out


def run(controller: Controller, seed: int, vehicles_per_hour: int = 2400, duration: int = 3600,
        gui: bool = False, alpha: float = 1.0, beta: float = 0.3, on_step=None,
        ambulance_gap: int = 200, stop_at: Optional[int] = None, **sim_options) -> dict:
    """Run one simulation with the given controller and return the results.

    ``duration`` fixes the traffic that is generated. ``stop_at`` ends the run
    earlier without changing that traffic (used by the demo and the video).
    """
    sim = CorridorSim(seed=seed, vehicles_per_hour=vehicles_per_hour, duration=duration, gui=gui,
                      ambulance_gap=ambulance_gap, **sim_options)
    desired = None
    learned = isinstance(controller, LearnedPriority)
    while not sim.finished() and (stop_at is None or sim.time < stop_at):
        if sim.decision_time():
            if learned and sim.time > 0:
                controller.add_rewards(sim, alpha, beta)
            desired = controller.decide(sim)
        sim.step(desired)
        if on_step:
            on_step(sim)
    res = sim.close()
    res["controller"] = controller.name
    return res
