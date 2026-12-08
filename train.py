"""Train the learned priority policy with PPO.

    python train.py                     # default run
    python train.py --iters 80 --beta 0.5

One network is shared by all signals. It decides, for each of the next four
signals on the ambulance's route, whether to give the ambulance green now or to
leave the signal to its normal adaptive plan.

The reward has two parts: a penalty while the ambulance is slower than on an
empty road, and a penalty for vehicles queueing at the signal (weight --beta),
which continues for 40 s after the ambulance has passed.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from evc.controllers import N_ACTIONS, OBS_DIM, LearnedPriority, run
from evc.policy import ActorCritic, Adam, log_softmax

GAMMA, LAM, CLIP, ENT, EPOCHS, BATCH = 0.98, 0.95, 0.2, 0.01, 6, 2048


def rollout(args):
    weights, seed, vph, alpha, beta, gap = args
    model = ActorCritic(OBS_DIM, N_ACTIONS)
    model.set_weights(weights)
    ctrl = LearnedPriority(model, rng=np.random.default_rng(seed), record=True)
    res = run(ctrl, seed=seed, vehicles_per_hour=vph, alpha=alpha, beta=beta, ambulance_gap=gap)
    O, A, LP, ADV, RET, M = [], [], [], [], [], []
    for tr in ctrl.flush():
        rew, val = np.array(tr["rew"], np.float32), np.array(tr["val"] + [0.0], np.float32)
        adv, last = np.zeros_like(rew), 0.0
        for t in reversed(range(len(rew))):
            delta = rew[t] + GAMMA * val[t + 1] - val[t]
            last = delta + GAMMA * LAM * last
            adv[t] = last
        O.append(np.stack(tr["obs"])); A.append(np.array(tr["act"])); LP.append(np.array(tr["logp"], np.float32))
        ADV.append(adv); RET.append(adv + val[:-1]); M.append(np.array(tr["mask"]))
    cat = np.concatenate
    return cat(O), cat(A), cat(LP), cat(ADV), cat(RET), cat(M), res


def update(model, opt_a, opt_c, O, A, LP, ADV, RET, M, seed):
    adv = (ADV - ADV[M].mean()) / (ADV[M].std() + 1e-8)
    order = np.arange(len(O))
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            o, a, m = O[idx], A[idx], M[idx].astype(np.float32)
            k = max(m.sum(), 1.0)
            logits, hs = model.actor.forward(o, cache=True)
            logp_all = log_softmax(logits)
            p = np.exp(logp_all)
            logp = logp_all[np.arange(len(a)), a]
            ratio = np.exp(logp - LP[idx])
            ad = adv[idx]
            clipped = ((ratio > 1 + CLIP) & (ad > 0)) | ((ratio < 1 - CLIP) & (ad < 0))
            coef = -(ad * ratio) * (~clipped) * m / k
            onehot = np.zeros_like(p)
            onehot[np.arange(len(a)), a] = 1.0
            entropy = -(p * logp_all).sum(1, keepdims=True)
            g = coef[:, None] * (onehot - p) + ENT * p * (logp_all + entropy) * (m / k)[:, None]
            opt_a.step(model.actor.backward(hs, g.astype(np.float32)))
            v, hs = model.critic.forward(o[M[idx]], cache=True)
            gv = ((v[:, 0] - RET[idx][M[idx]]) / max(len(v), 1))[:, None]
            opt_c.step(model.critic.backward(hs, gv.astype(np.float32)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=8, help="simulations per iteration")
    ap.add_argument("--demand", type=int, nargs="+", default=[5000, 7000, 8000], help="vehicles per hour")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the ambulance delay")
    ap.add_argument("--beta", type=float, default=0.3, help="weight of the queues of other traffic")
    ap.add_argument("--gap", type=int, default=150, help="seconds between ambulances in training")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="models/priority_policy.npz")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    log_path = os.path.splitext(args.out)[0] + "_log.json"

    model = ActorCritic(OBS_DIM, N_ACTIONS, seed=args.seed)
    opt_a, opt_c = Adam(model.actor.params(), args.lr), Adam(model.critic.params(), args.lr)
    log, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for it in range(args.iters):
            w = model.get_weights()
            jobs = [(w, 1_000_000 + args.seed * 100_000 + it * 100 + e,
                     args.demand[(it + e) % len(args.demand)], args.alpha, args.beta, args.gap)
                    for e in range(args.episodes)]
            data = pool.map(rollout, jobs)
            O, A, LP, ADV, RET, M = (np.concatenate([d[k] for d in data]) for k in range(6))
            update(model, opt_a, opt_c, O, A, LP, ADV, RET, M, it)
            amb = float(np.mean([d[6]["amb_travel_time"] for d in data]))
            oth = float(np.mean([d[6]["others_time_loss"] for d in data]))
            share = float((A[M] > 0).mean())
            log.append({"iter": it, "amb_travel_time": round(amb, 2), "others_time_loss": round(oth, 2),
                        "priority_share": round(share, 4), "samples": int(M.sum())})
            print(f"iter {it:3d}  ambulance {amb:6.1f} s  others' delay {oth:6.1f} s  "
                  f"priority chosen {100 * share:4.1f}%  samples {int(M.sum())}  {time.time() - t0:5.0f}s", flush=True)
            model.save(args.out)
            json.dump(log, open(log_path, "w"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
