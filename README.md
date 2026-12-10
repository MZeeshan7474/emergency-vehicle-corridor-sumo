# Emergency Vehicle Corridor: Rule-Based Preemption versus a Learned Priority Policy

A SUMO [1] simulation of ambulances crossing a signalised city grid. The traffic signals give the ambulance priority, and the project measures two things that pull against each other: how fast the ambulance gets through, and how much delay that causes for everyone else.

![Adaptive signals without priority (top) and the learned priority policy (bottom)](media/ambulance_top_bottom.gif)

The camera follows the ambulance (red ring). Both panels show the same traffic and the same two ambulance trips. A full-size video is in `media/ambulance_top_bottom.mp4`.

## Main result

Ten seeds per demand level, one hour of traffic per run, 15 ambulance trips per run. Every method sees identical traffic.

| Method | Ambulance travel time (s) at 5,000 / 7,000 / 8,000 vehicles per hour | Delay of other vehicles (s) at 5,000 / 7,000 / 8,000 |
|---|---|---|
| Fixed-time, no priority | 148 / 193 / 253 | 61 / 87 / 135 |
| Adaptive, no priority | 119 / 161 / 212 | 40 / 64 / 106 |
| Distance rule 250 m | 81 / 95 / 112 | 40 / 66 / 108 |
| Distance rule 400 m | 76 / 89 / 105 | 41 / 68 / 113 |
| Queue rule 20 s | 77 / 90 / 100 | 41 / 68 / 110 |
| Distance rule 250 m, own approach | 77 / 85 / 97 | 41 / 69 / 114 |
| Queue rule 10 s, own approach | 78 / 90 / 103 | 42 / 68 / 115 |
| **Learned policy** | 77 / 87 / 92 | 41 / 68 / 113 |

![Trade-off between ambulance travel time and the delay of other traffic](results/tradeoff.png)

Three findings:

1. **Priority matters a great deal.** Against adaptive signals without priority, the learned policy cuts the ambulance travel time by 36, 46 and 56 percent at the three demand levels. The delay of other vehicles rises by 2, 6 and 7 percent.
2. **The learned policy matches the best hand-tuned rules.** In the trade-off figure it sits on the frontier formed by the rules, or slightly ahead of it. It does not clearly beat them.
3. **Its small edge appears under the heaviest traffic.** At 8,000 vehicles per hour it is 5 to 13 s faster than the rule settings with a similar delay for other traffic, and it won on 7 to 10 of the 10 seeds against each of them. At 5,000 and 7,000 the differences are within the noise.

The practical point is that one trained policy held the frontier at all three demand levels, while each rule has a threshold that has to be chosen by hand, and the best choice changes with the traffic.

![Both measures for five named methods](results/travel_time.png)

## The scenario

- **Network:** a 4 by 4 grid of signalised intersections built with SUMO's `netgenerate`. Blocks are 200 m long, with two lanes in each direction and a 50 km/h speed limit.
- **Traffic:** 85 percent passenger cars, 10 percent trucks and 5 percent buses (SUMO vehicle classes `passenger`, `truck` and `bus`). Vehicles enter at the 16 roads on the city edge at random times.
- **Ambulances:** SUMO vehicle class `emergency`. One enters every 200 s and crosses to the opposite side of the city. It may drive up to 75 km/h and change lanes, but it obeys the signals and cannot pass through a standing queue. That makes the signals the only lever.
- **Signals:** every intersection has a north-south phase and an east-west phase, with 3 s of yellow between them and a minimum green of 5 s. There is also one extra phase per approach in which only that approach has green.

## Methods

**Base plans** (what a signal does when no ambulance is near)

- *Fixed-time:* 30 s of green for each direction in turn.
- *Adaptive:* the direction with the longer queue gets the green. All priority methods use this plan.

**Priority for the ambulance**

- *No priority.*
- *Distance rule:* the signal turns green for the ambulance once it is within D metres. Emergency vehicle preemption gives an approaching emergency vehicle a green light [2], and this rule is the simplest form of it tested here. Tested with D from 50 to 400 m.
- *Queue rule:* the signal turns green early enough for the queue in front of the ambulance to drive off, plus a safety margin. Tested with margins of 5, 10 and 20 s.
- *Own approach variants:* the same two rules, but the green goes only to the ambulance's approach, so left-turning vehicles do not block its lane.
- *Learned policy:* a neural network shared by all signals. Every 5 s, for each of the next four signals on the ambulance's route, it chooses between leaving the signal to the adaptive plan, giving green to the ambulance's direction, and giving green to its approach only.

### The learned policy

Each decision uses 14 numbers about one signal: the distance and arrival time of the ambulance, how many signals lie between them, the queue in front of the ambulance, the queue on the cross street, the current phase, the room after the junction, and the ambulance's speed.

It is trained with PPO [3] (`train.py`). The reward penalises the time during which the ambulance is slower than on an empty road, and the queues at the signal, including the 40 s after the ambulance has passed. Training mixes the three demand levels and takes about 20 minutes on a two-core CPU with libsumo. The network, backpropagation and the Adam optimiser [4] are written in plain NumPy (`evc/policy.py`).

![Training curve](results/training.png)

### What the policy learned

![When the learned policy asks for green](results/policy_behaviour.png)

The policy asks for green earlier when the queue in front of the ambulance is longer. With an empty road it waits until the ambulance is about 300 m away. With 20 vehicles queued it asks almost as soon as the signal comes into range. This is the same logic as the hand-written queue rule, and the policy found it from the reward alone.

## Notes on the comparison

- The policy was trained on seeds that are different from the evaluation seeds.
- The video shows two trips from one seed (275 s and 151 s without priority, 88 s and 90 s with the learned policy). The first of these is a larger difference than average. The table gives the averages.
- Training and evaluation use the same network. Other networks have not been tested.
- At 8,000 vehicles per hour the network is close to saturation. SUMO moved 9 stuck vehicles forward ("teleports") across the 160 runs at that level, against 1 at the two lower levels, and one ambulance trip under fixed-time signals did not finish within the hour.
- The simulation leaves out things that matter in practice, such as drivers pulling aside for a siren, pedestrians, and the safety checks a real preemption system needs.

## How to run

On Windows, double-click `setup_env.bat` once. It creates a private environment in the `.venv` folder and installs the packages there, including SUMO itself, so your main Python setup is not changed. Then double-click `run_demo.bat` to watch the learned policy in the SUMO window.

To run the other scripts, open a terminal in the project folder and activate the environment first:

```
.venv\Scripts\activate

python run_demo.py --method learned              # live SUMO window
python run_demo.py --method none                 # the same traffic without priority
python evaluate.py --seeds 10                    # all methods, writes results/
python make_plots.py                             # figures for this README
python train.py --iters 70                       # retrain the policy
python record_video.py                           # top and bottom video, camera follows the ambulance
python -m pytest tests                           # basic checks
```

The scripts use `libsumo` when it is installed and fall back to `traci` when it is not. With `traci` everything works but the evaluation and the training are several times slower. The SUMO window always uses `traci`.

## Project layout

```
evc/scenario.py       network and traffic demand (vehicle classes, ambulance trips)
evc/sim.py            SUMO run, signal phases, ambulance tracking, results
evc/controllers.py    base plans, preemption rules and the learned controller
evc/policy.py         NumPy actor-critic network and Adam
train.py              PPO training
evaluate.py           comparison of all methods
make_plots.py         figures
run_demo.py           live SUMO window
record_video.py       top and bottom video from SUMO screenshots
net/                  network file and SUMO view settings (overview and follow camera)
models/               trained policy and training log
results/              CSV files and figures
media/                demo GIF and video
tests/                basic checks
```

## References

[1] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flotterod, R. Hilbrich, L. Lucken, J. Rummel, P. Wagner and E. Wiessner, "Microscopic Traffic Simulation using SUMO," IEEE International Conference on Intelligent Transportation Systems (ITSC), pp. 2575-2582, 2018. https://doi.org/10.1109/ITSC.2018.8569938

[2] Federal Highway Administration, "Traffic Signal Preemption for Emergency Vehicles: A Cross-Cutting Study," U.S. Department of Transportation, January 2006. https://rosap.ntl.bts.gov/view/dot/3655

[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347

[4] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," International Conference on Learning Representations (ICLR), 2015. https://arxiv.org/abs/1412.6980

## How to cite

If you use this code or build on this work, in a paper or anywhere else, please cite it:

```bibtex
@software{younas2026emergencycorridor,
  author  = {Younas, Muhammad Zeeshan},
  title   = {Emergency Vehicle Corridor: Rule-Based Preemption versus a Learned Priority Policy},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/MZeeshan7474/emergency-vehicle-corridor-sumo}
}
```

GitHub also shows a "Cite this repository" button on this page, generated from `CITATION.cff`.

## License

Copyright (c) 2026 Muhammad Zeeshan Younas. Released under the [MIT License](LICENSE). You may use, modify, and redistribute this code provided the copyright notice is kept. If you use this work, please cite it.

## Author

Muhammad Zeeshan Younas, Southern Methodist University

Copyright (c) 2026 Muhammad Zeeshan Younas
