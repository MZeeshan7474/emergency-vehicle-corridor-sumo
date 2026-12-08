"""Builds the SUMO scenario: the grid network and the traffic demand.

Copyright (c) 2026 Muhammad Zeeshan Younas

Network: a 4 by 4 grid of signalised intersections, 200 m blocks, two lanes in
each direction, speed limit 50 km/h.

Traffic: passenger cars, buses and trucks enter at the city edges at random
times. Ambulances (SUMO vehicle class "emergency") enter at fixed intervals and
cross the city on the fastest route.
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
from typing import List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NET_FILE = os.path.join(ROOT, "net", "grid4x4.net.xml")

GRID = 4
COLS = "ABCD"

VTYPES = """    <vType id="car" vClass="passenger" length="4.8" maxSpeed="16.7" accel="2.6" decel="4.5" sigma="0.5" color="200,200,200"/>
    <vType id="bus" vClass="bus" length="12" maxSpeed="13.9" accel="1.2" decel="4.0" sigma="0.5" color="70,130,220" guiShape="bus"/>
    <vType id="truck" vClass="truck" length="9" maxSpeed="13.9" accel="1.0" decel="4.0" sigma="0.5" color="150,110,70" guiShape="truck"/>
    <vType id="ambulance" vClass="emergency" length="6.5" maxSpeed="22.2" speedFactor="1.5" speedDev="0" accel="3.0" decel="5.0" sigma="0" color="255,40,40" guiShape="emergency"/>
"""
# share of each ordinary vehicle type
MIX = [("car", 0.85), ("truck", 0.10), ("bus", 0.05)]


def sumo_binary(name: str = "sumo") -> str:
    """Find a SUMO program: the pip package first, then SUMO_HOME, then the PATH."""
    exe = name + (".exe" if os.name == "nt" else "")
    try:
        import sumo
        path = os.path.join(sumo.SUMO_HOME, "bin", exe)
        if os.path.exists(path):
            return path
    except ImportError:
        pass
    home = os.environ.get("SUMO_HOME")
    if home and os.path.exists(os.path.join(home, "bin", exe)):
        return os.path.join(home, "bin", exe)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"{name} was not found. Install it with: pip install eclipse-sumo")


def build_network(path: str = NET_FILE) -> str:
    """Create the grid network with SUMO's netgenerate (only needed once)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run([
        sumo_binary("netgenerate"), "--grid", "--grid.number", str(GRID),
        "--grid.length", "200", "--grid.attach-length", "200",
        "--default.lanenumber", "2", "--default.speed", "13.89",
        "--default-junction-type", "traffic_light", "--no-turnarounds", "true",
        "--tls.default-type", "static", "-o", path,
    ], check=True, capture_output=True)
    return path


def entries() -> List[tuple]:
    """(side, index, in-edge, out-edge) for the 16 roads that connect to the city edge."""
    out = []
    for i in range(GRID):
        out.append(("bottom", i, f"bottom{i}{COLS[i]}0", f"{COLS[i]}0bottom{i}"))
        out.append(("top", i, f"top{i}{COLS[i]}{GRID - 1}", f"{COLS[i]}{GRID - 1}top{i}"))
        out.append(("left", i, f"left{i}A{i}", f"A{i}left{i}"))
        out.append(("right", i, f"right{i}D{i}", f"D{i}right{i}"))
    return out


OPPOSITE = {"bottom": "top", "top": "bottom", "left": "right", "right": "left"}


def write_demand(path: str, seed: int, vehicles_per_hour: int = 2400, duration: int = 3600,
                 first_ambulance: int = 300, ambulance_gap: int = 200) -> List[str]:
    """Write a route file for one run and return the ambulance ids.

    The same seed always gives the same traffic and the same ambulance trips,
    so every control method is tested on identical demand.
    """
    rng = random.Random(seed)
    ent = entries()
    n = int(vehicles_per_hour * duration / 3600)
    trips = []
    for k in range(n):
        t = rng.uniform(0, duration)
        a = rng.choice(ent)
        b = rng.choice([e for e in ent if not (e[0] == a[0] and e[1] == a[1])])
        u, kind = rng.random(), MIX[0][0]
        acc = 0.0
        for name, share in MIX:
            acc += share
            if u <= acc:
                kind = name
                break
        trips.append((t, f'    <trip id="v{k}" type="{kind}" depart="{t:.1f}" from="{a[2]}" to="{b[3]}" '
                         f'departLane="best" departSpeed="max"/>'))
    amb_ids = []
    t, k = first_ambulance, 0
    while t <= duration - 500:
        a = rng.choice(ent)
        # the ambulance crosses the city: it leaves on the opposite side
        b = rng.choice([e for e in ent if e[0] == OPPOSITE[a[0]]])
        amb_ids.append(f"amb{k}")
        trips.append((t, f'    <trip id="amb{k}" type="ambulance" depart="{t}" from="{a[2]}" to="{b[3]}" '
                         f'departLane="best" departSpeed="max"/>'))
        t += ambulance_gap
        k += 1
    trips.sort(key=lambda x: x[0])
    with open(path, "w") as f:
        f.write("<routes>\n" + VTYPES + "\n".join(line for _, line in trips) + "\n</routes>\n")
    return amb_ids
