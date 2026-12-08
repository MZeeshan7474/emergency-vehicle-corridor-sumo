"""Runs one SUMO simulation with signal control and ambulance tracking.

Copyright (c) 2026 Muhammad Zeeshan Younas

Every intersection has two normal green phases, north-south and east-west,
and one extra phase per approach in which only that approach has green. A phase
change always passes through 3 s of yellow, and a green lasts at least 5 s.
A controller is asked every 5 s which phase each signal should show.
"""
from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import sumolib

from . import scenario

try:                                  # libsumo is much faster, traci works everywhere
    import libsumo as _fast
except ImportError:                   # pragma: no cover
    _fast = None
import traci as _traci

NS, EW = 0, 1
YELLOW, MIN_GREEN, DECISION = 3, 5, 5


class Signal:
    """Static description and current state of one traffic light."""

    def __init__(self, tls_id: str):
        self.id = tls_id
        self.in_edges = {NS: [], EW: []}        # incoming edges served by each phase
        self.approaches: List[str] = []          # all incoming edges
        self.green: Dict[int, str] = {}          # phase -> signal state
        self.yellow: Dict[int, str] = {}
        self.phase = NS
        self.since = 0                           # seconds in the current green
        self.yellow_left = 0
        self.target = NS


class Ambulance:
    def __init__(self, vid: str, depart: float, route: List[str]):
        self.id = vid
        self.depart = depart
        self.route = route
        self.index = 0                           # position in the route (edge number)
        self.pos = 0.0
        self.speed = 0.0
        self.stops: List[dict] = []              # signals on the route, in order
        self.arrival: Optional[float] = None


class CorridorSim:
    def __init__(self, seed: int = 0, vehicles_per_hour: int = 2400, duration: int = 3600,
                 gui: bool = False, net_file: str = scenario.NET_FILE, workdir: Optional[str] = None,
                 delay_ms: int = 60, ambulance_gap: int = 200, view_file: Optional[str] = None,
                 window: Optional[str] = None):
        if not os.path.exists(net_file):
            scenario.build_network(net_file)
        self.seed, self.duration, self.gui = seed, duration, gui
        self.tmp = workdir or tempfile.mkdtemp(prefix="evc_")
        os.makedirs(self.tmp, exist_ok=True)
        self.route_file = os.path.join(self.tmp, f"demand_{seed}.rou.xml")
        self.trip_file = os.path.join(self.tmp, f"tripinfo_{seed}.xml")
        self.amb_ids = scenario.write_demand(self.route_file, seed, vehicles_per_hour, duration,
                                              ambulance_gap=ambulance_gap)
        self.net = sumolib.net.readNet(net_file)
        self.length = {e.getID(): e.getLength() for e in self.net.getEdges()}
        self.free_speed = 13.89 * 1.5            # ambulance speed on an empty road
        self._describe_signals()

        self.t = traci_mod = _traci if (gui or _fast is None) else _fast
        cmd = [scenario.sumo_binary("sumo-gui" if gui else "sumo"), "-n", net_file, "-r", self.route_file,
               "--step-length", "1", "--no-step-log", "true", "--no-warnings", "true",
               "--seed", str(seed), "--end", str(duration), "--time-to-teleport", "300",
               "--tripinfo-output", self.trip_file, "--tripinfo-output.write-unfinished", "true"]
        if gui:
            cmd += ["--start", "true", "--quit-on-end", "true", "--delay", str(delay_ms)]
            settings = view_file or os.path.join(scenario.ROOT, "net", "view.xml")
            if os.path.exists(settings):
                cmd += ["--gui-settings-file", settings]
            if window:
                cmd += ["--window-size", window]
        traci_mod.start(cmd)
        self.time = 0
        self.active: Dict[str, Ambulance] = {}
        self.done: List[Ambulance] = []
        self.teleports = 0
        for s in self.signals.values():
            self.t.trafficlight.setRedYellowGreenState(s.id, s.green[s.phase])

    # ----------------------------------------------------------------- set-up
    def _describe_signals(self) -> None:
        self.signals: Dict[str, Signal] = {}
        self.axis: Dict[str, int] = {}           # edge -> NS or EW
        for edge in self.net.getEdges():
            a, b = edge.getFromNode().getCoord(), edge.getToNode().getCoord()
            self.axis[edge.getID()] = NS if abs(b[1] - a[1]) > abs(b[0] - a[0]) else EW
        for tls in self.net.getTrafficLights():
            s = Signal(tls.getID())
            links = {}
            for in_lane, out_lane, index in tls.getConnections():
                edge = in_lane.getEdge().getID()
                conn = [c for c in in_lane.getOutgoing() if c.getToLane().getID() == out_lane.getID()][0]
                links[index] = (self.axis[edge], conn.getDirection(), edge)
                if edge not in s.in_edges[self.axis[edge]]:
                    s.in_edges[self.axis[edge]].append(edge)
                    s.approaches.append(edge)
            n = max(links) + 1
            for phase in (NS, EW):
                green, yellow = [], []
                for i in range(n):
                    axis, direction, _ = links.get(i, (None, "s", None))
                    if axis == phase:
                        green.append("g" if direction in ("l", "L") else "G")   # left turns give way
                        yellow.append("y")
                    else:
                        green.append("r")
                        yellow.append("r")
                s.green[phase], s.yellow[phase] = "".join(green), "".join(yellow)
            # one extra phase per approach: only that approach has green, so its
            # left turns are protected and nothing blocks the lanes
            for k, approach in enumerate(s.approaches):
                mine = [links.get(i, (None, "s", None))[2] == approach for i in range(n)]
                s.green[2 + k] = "".join("G" if m else "r" for m in mine)
                s.yellow[2 + k] = "".join("y" if m else "r" for m in mine)
            self.signals[s.id] = s

    # ---------------------------------------------------------------- queries
    def queue(self, edge: str) -> int:
        """Vehicles standing still on an edge."""
        return self.t.edge.getLastStepHaltingNumber(edge)

    def count(self, edge: str) -> int:
        return self.t.edge.getLastStepVehicleNumber(edge)

    def phase_queue(self, signal: Signal, phase: int) -> int:
        return sum(self.queue(e) for e in signal.in_edges[phase])

    def upcoming(self, amb: Ambulance) -> List[dict]:
        """Signals the ambulance has not passed yet, nearest first, with distances."""
        out = []
        travelled = sum(self.length[e] for e in amb.route[:amb.index]) + amb.pos
        for hops, stop in enumerate(s for s in amb.stops if s["edge_index"] >= amb.index):
            d = dict(stop)
            d["dist"] = max(stop["stopline"] - travelled, 0.0)
            d["hops"] = hops
            out.append(d)
        return out

    # ----------------------------------------------------------------- stepping
    def decision_time(self) -> bool:
        return self.time % DECISION == 0

    def step(self, desired: Optional[Dict[str, int]] = None) -> None:
        """Advance one second. ``desired`` maps signal id to the wanted phase."""
        if desired:
            for sid, phase in desired.items():
                s = self.signals[sid]
                if s.yellow_left == 0 and phase != s.phase and s.since >= MIN_GREEN:
                    s.target, s.yellow_left = phase, YELLOW
                    self.t.trafficlight.setRedYellowGreenState(sid, s.yellow[s.phase])
        self.t.simulationStep()
        self.time += 1
        for s in self.signals.values():
            if s.yellow_left > 0:
                s.yellow_left -= 1
                if s.yellow_left == 0:
                    s.phase, s.since = s.target, 0
                    self.t.trafficlight.setRedYellowGreenState(s.id, s.green[s.phase])
            else:
                s.since += 1
        self._track()

    def _track(self) -> None:
        t = self.t
        self.teleports += t.simulation.getStartingTeleportNumber()
        for vid in t.simulation.getDepartedIDList():
            if vid.startswith("amb"):
                amb = Ambulance(vid, self.time, list(t.vehicle.getRoute(vid)))
                dist = 0.0
                for i, edge in enumerate(amb.route):
                    dist += self.length[edge]
                    node = self.net.getEdge(edge).getToNode().getID()
                    if node in self.signals and i + 1 < len(amb.route):
                        amb.stops.append({"tls": node, "edge": edge, "edge_index": i, "stopline": dist,
                                          "phase": self.axis[edge], "next_edge": amb.route[i + 1],
                                          "own_phase": 2 + self.signals[node].approaches.index(edge)})
                self.active[vid] = amb
        arrived = set(t.simulation.getArrivedIDList())
        for vid in list(self.active):
            amb = self.active[vid]
            if vid in arrived:
                amb.arrival = self.time
                self.done.append(self.active.pop(vid))
                continue
            road = t.vehicle.getRoadID(vid)
            if road in self.length and road in amb.route:
                amb.index = amb.route.index(road)
                amb.pos = t.vehicle.getLanePosition(vid)
            elif road.startswith(":"):                 # inside a junction: the approach is behind it
                amb.pos = self.length[amb.route[amb.index]]
            amb.speed = t.vehicle.getSpeed(vid)

    def finished(self) -> bool:
        return self.time >= self.duration

    def close(self) -> dict:
        self.t.close()
        return self.results()

    # ------------------------------------------------------------------ results
    def results(self) -> dict:
        amb_time, amb_wait, loss, wait, n = [], [], 0.0, 0.0, 0
        unfinished = 0
        for trip in ET.parse(self.trip_file).getroot():
            if trip.tag != "tripinfo":
                continue
            done = float(trip.get("arrival", "-1")) >= 0
            if trip.get("id").startswith("amb"):
                if done:
                    amb_time.append(float(trip.get("duration")) + float(trip.get("departDelay")))
                    amb_wait.append(float(trip.get("waitingTime")))
                else:
                    unfinished += 1
            else:
                loss += float(trip.get("timeLoss")) + float(trip.get("departDelay"))
                wait += float(trip.get("waitingTime"))
                n += 1
        k = max(len(amb_time), 1)
        trips = {a.id: (a.depart, a.arrival) for a in self.done}
        trips.update({a.id: (a.depart, None) for a in self.active.values()})
        return {
            "trips": trips,
            "ambulances": len(amb_time), "ambulances_unfinished": unfinished,
            "amb_travel_time": sum(amb_time) / k, "amb_waiting_time": sum(amb_wait) / k,
            "amb_times": amb_time,
            "others_time_loss": loss / max(n, 1), "others_waiting_time": wait / max(n, 1),
            "vehicles": n, "teleports": self.teleports,
        }
