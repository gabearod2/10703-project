"""Peer-augmented NashConv: a tighter lower bound on exploitability from policies we already trained (no training).

    python peer_bound.py --out_dir runs/peer_bound --jobs 12

Any trained policy is a candidate best response, so for each checkpoint i and each role, the best *other* checkpoint's
gain against i (over i's own self-play value) is a lower bound on i's best-response gain in that role, just like the
learned BR's gain. Peer-augmented NashConv = max(learned, peer) chaser gain + max(learned, peer) runner gain.

1. Cross-play every checkpoint against every other (200 episodes, seed 300000, the tournament's settings). Pairs already
   in an earlier <out_dir>/union.json are reused (matches are seeded, so replaying gives the same numbers).
2. Pick the best peer per role on that cross-play data, then re-measure its gain on fresh episodes (1000, seed 500000)
   as paired differences against i's self-play, so picking the luckiest of ~70 peers does not inflate the bound.

Checkpoints: the cross-method tournament (runs/tournament_tanh) plus every FSP tuning setting (runs/fsp_tune_tanh, final
policy) and its extra seeds (runs/fsp_tune_extra_seeds_tanh). Learned gaps come from each trial's metrics.json.
Writes <out_dir>/union.json (cross-play), peer_check.json (per checkpoint, grouped by method) and peer_check.txt.
"""
import argparse, collections, glob, json, os
from multiprocessing import Pool

import numpy as np
import torch

from exploit import load_cfg, env_options
from opponents import PolicyOpponent, load_policy
from utils.evaluate import play_match

HERE = os.path.dirname(os.path.abspath(__file__))
XP_EPISODES, XP_SEED = 200, 300000          # selection data (same as the tournament)
EPISODES, SEED = 1000, 500000               # fresh episodes for the reported gains
TUNE_SWEEPS = ("fsp_tune_tanh", "fsp_tune_extra_seeds_tanh")


def checkpoints(runs):
    t = json.load(open(os.path.join(runs, "tournament_tanh", "crossplay.json")))
    ckpts, labels = list(t["ckpts"]), list(t["labels"])
    for sweep in TUNE_SWEEPS:
        for path in sorted(glob.glob(os.path.join(runs, sweep, "config_*", "seed_*", "candidate", "final.pt"))):
            c = load_cfg(path)
            seed = int(path.split("seed_")[1].split(os.sep)[0])
            ckpts.append(os.path.abspath(path))
            labels.append(f"FSP tuned clip {c['clip_coef']:g} ent {c['ent_coef']:g} | seed {seed}")
    assert len(set(labels)) == len(labels), "duplicate checkpoint labels"
    return ckpts, labels


_CTRL = {}
def _ctrl(path):
    if path not in _CTRL:
        _CTRL[path] = PolicyOpponent(load_policy(path), False, "cpu")
    return _CTRL[path]


def _init():
    torch.set_num_threads(1)


def _xp(args):
    chaser, runner, env_kw = args
    m = play_match(_ctrl(chaser), _ctrl(runner), XP_EPISODES, 25, XP_SEED, True, **env_kw)
    return m["adv"], m["good"]


def _peer(args):
    i, jc, jr, env_kw = args             # checkpoint, best other chaser vs its runner, best other runner vs its chaser
    run = lambda a, b: np.array(play_match(_ctrl(a), _ctrl(b), EPISODES, 25, SEED, True, return_episodes=True,
                                           **env_kw)["returns"])
    b, c, r = run(i, i), run(jc, i), run(i, jr)
    gc, gr = c[:, 0] - b[:, 0], r[:, 1] - b[:, 1]
    return dict(peer_c=gc.mean(), peer_r=gr.mean(), se_c=gc.std(ddof=1) / np.sqrt(EPISODES),
                se_r=gr.std(ddof=1) / np.sqrt(EPISODES), self_value=b[:, 0].mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=os.path.join(HERE, "runs", "peer_bound"))
    p.add_argument("--runs", default=os.path.join(HERE, "runs"))
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ckpts, labels = checkpoints(a.runs)
    env_kw = env_options(load_cfg(ckpts[0]))
    assert all(env_options(load_cfg(c)) == env_kw for c in ckpts), "checkpoints use different env settings"
    k = len(ckpts)

    # 1. cross-play, reusing pairs from an earlier run
    M = np.full((k, k, 2), np.nan)
    union = os.path.join(a.out_dir, "union.json")
    if os.path.exists(union):
        old = json.load(open(union))
        assert old["episodes"] == XP_EPISODES and not old["deterministic"]
        pos = {c: n for n, c in enumerate(old["ckpts"])}
        for i, ci in enumerate(ckpts):
            for j, cj in enumerate(ckpts):
                if ci in pos and cj in pos:
                    M[i, j] = old["chaser_return"][pos[ci]][pos[cj]], old["runner_return"][pos[ci]][pos[cj]]
    todo = [(i, j) for i in range(k) for j in range(k) if np.isnan(M[i, j, 0])]
    print(f"{k} checkpoints, {len(todo)} new cross-play matches", flush=True)
    with Pool(a.jobs, initializer=_init) as pool:
        for (i, j), v in zip(todo, pool.map(_xp, [(ckpts[i], ckpts[j], env_kw) for i, j in todo], chunksize=4)):
            M[i, j] = v
        with open(union, "w") as f:
            json.dump(dict(ckpts=ckpts, episodes=XP_EPISODES, deterministic=False, seed=XP_SEED,
                           chaser_return=M[:, :, 0].tolist(), runner_return=M[:, :, 1].tolist(), labels=labels), f)

        # 2. best peer per role on the cross-play data, re-measured on fresh episodes
        pick = []
        for i in range(k):
            others = [j for j in range(k) if j != i]
            pick.append((max(others, key=lambda j: M[j, i, 0]), min(others, key=lambda j: M[i, j, 0])))
        peers = pool.map(_peer, [(ckpts[i], ckpts[jc], ckpts[jr], env_kw) for i, (jc, jr) in enumerate(pick)])

    res = collections.defaultdict(list)
    for i, ((jc, jr), pr) in enumerate(zip(pick, peers)):
        m = json.load(open(ckpts[i].replace(os.sep + os.path.join("candidate", "final.pt"), os.sep + "metrics.json")))
        res[labels[i].split(" | ")[0]].append(dict(learned_c=m["adv"]["gap"], learned_r=m["good"]["gap"], **pr,
                                                   peer_c_from=labels[jc], peer_r_from=labels[jr], label=labels[i]))
    lines = []
    for meth, v in res.items():
        f = lambda key: np.mean([x[key] for x in v])
        aug = [max(x["learned_c"], x["peer_c"]) + max(x["learned_r"], x["peer_r"]) for x in v]
        lines.append(f"{meth:28s} n={len(v)} learned {f('learned_c') + f('learned_r'):5.1f} | peer-augmented "
                     f"{np.mean(aug):5.1f} ± {np.std(aug, ddof=1):4.1f} | chaser gain: learned {f('learned_c'):5.1f} "
                     f"peer {f('peer_c'):5.1f} (se~{f('se_c'):.1f}) | runner gain: learned {f('learned_r'):5.1f} "
                     f"peer {f('peer_r'):5.1f} (se~{f('se_r'):.1f})")
    print("\n".join(lines))
    open(os.path.join(a.out_dir, "peer_check.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(a.out_dir, "peer_check.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
