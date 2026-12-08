"""Basic checks of the scenario and the signal logic. Run with: python -m pytest tests"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evc import scenario
from evc.controllers import Controller, DistanceRule, run
from evc.sim import EW, NS, CorridorSim


def test_demand_is_repeatable(tmp_path):
    a, b = str(tmp_path / "a.rou.xml"), str(tmp_path / "b.rou.xml")
    ids_a = scenario.write_demand(a, seed=3, vehicles_per_hour=3000)
    ids_b = scenario.write_demand(b, seed=3, vehicles_per_hour=3000)
    assert ids_a == ids_b and len(ids_a) == 15
    assert open(a).read() == open(b).read()
    for vclass in ("passenger", "bus", "truck", "emergency"):
        assert f'vClass="{vclass}"' in open(a).read()


def test_signal_phases_never_conflict():
    sim = CorridorSim(seed=0, vehicles_per_hour=500, duration=10)
    assert len(sim.signals) == 16
    for s in sim.signals.values():
        n = len(s.green[NS])
        assert len(s.approaches) == 4 and len(s.green) == 6
        for i in range(n):                      # no link is green in both normal phases
            assert not (s.green[NS][i] in "Gg" and s.green[EW][i] in "Gg")
        own = [s.green[2 + k] for k in range(4)]
        for i in range(n):                      # every link belongs to exactly one approach
            assert sum(state[i] == "G" for state in own) == 1
    sim.t.close()


def test_priority_shortens_the_ambulance_trip():
    kwargs = dict(seed=1, vehicles_per_hour=6000, stop_at=1200)
    plain = run(Controller("adaptive"), **kwargs)
    rule = run(DistanceRule("adaptive", 250), **kwargs)
    assert plain["ambulances"] >= 3 and rule["ambulances"] >= 3
    assert rule["amb_travel_time"] < plain["amb_travel_time"]
