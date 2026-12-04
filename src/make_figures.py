# make_figures.py
"""
Poster figures, result tables and behavior grids from the tanh-policy sweeps.

    python make_figures.py                      # figures + tables + behavior (needs runs/ with checkpoints)
    python make_figures.py --skip_behavior      # figures + tables only
    python make_figures.py --from_data          # rebuild figures/tables from results/data/*.csv (no runs/ needed)

Reads   runs/{entropy_clip_tanh, fsp_tanh, fsp_delta_tanh, fsp_tune_tanh, penalty_screen_tanh, penalty_followup_tanh}
        (trials, training logs, and each sweep's head-to-head cross-play: crossplay_configs.json)
        runs/penalty_extra_seeds_tanh (seeds 3-4, pooled into penalty_screen_tanh's matching configurations)
        runs/tournament_tanh (cross-method head to head -> head_to_head_tournament_tanh.*)
Writes  ../results/figures/*.{png,pdf}, ../results/data/*.csv, ../results/summary.md, ../results/behavior/*
        ../results/figures/head_to_head_<sweep>.*, ../results/data/head_to_head_<sweep>.csv
"""
import argparse, csv, glob, json, os, shutil, statistics as st
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "..", "results")
SWEEPS = ["entropy_clip_tanh", "fsp_tanh", "penalty_screen_tanh", "penalty_followup_tanh", "fsp_delta_tanh", "fsp_tune_tanh"]
# Extra training seeds for some configurations of another sweep: their rows are folded into that sweep under the
# matching configuration index (settings must be identical apart from seed/out_dir), so every table and figure pools them.
EXTRA_SEEDS = {"penalty_extra_seeds_tanh": "penalty_screen_tanh", "fsp_tune_extra_seeds_tanh": "fsp_tune_tanh"}
TOURNAMENT = "tournament_tanh"   # cross-method head to head (tournament.py); configuration = method index

# Colors follow the entity across every figure. First three categorical slots of the reference palette
# (validated all-pairs incl. colorblind), neutrals for baselines, one blue ramp for ordered clip values.
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"kl": "#2a78d6", "tanh-action": "#eb6834", "tanh-movement": "#1baf7a",
     "clip": "#52514e", "fsp": "#a3a29c"}
CLIP_RAMP = {0.1: "#9ec5f0", 0.2: "#2a78d6", 0.3: "#123f7a"}
LABEL = {"kl": "KL", "tanh-action": "W2 action (tanh)", "tanh-movement": "W2 movement (tanh)"}

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight", "lines.linewidth": 2,
})


# ----------------------------------------------------------------------------------------------- data
def late_median(log, key):
    """Median over the second half of training (steady-state behaviour of the adaptive penalty)."""
    v = log.get(key) or []
    v = [x for x in v[len(v) // 2:] if x is not None]
    return float(np.median(v)) if v else float("nan")


def _same_settings(a, b):
    # keys present in only one (options added to the code after a sweep ran, e.g. pool_delta) are ignored
    skip = {"seed", "out_dir"} | (set(a) ^ set(b))
    return {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}


def collect():
    """One row per trained policy, with its settings, scores and training diagnostics."""
    rows = []
    sources = [(s, s) for s in SWEEPS] + [(e, t) for e, t in EXTRA_SEEDS.items() if os.path.isdir(os.path.join(RUNS, e))]
    for src, sweep in sources:
        root = os.path.join(RUNS, src)
        cfgs = json.load(open(os.path.join(root, "configurations.json")))
        target = json.load(open(os.path.join(RUNS, sweep, "configurations.json")))
        for t in csv.DictReader(open(os.path.join(root, "trials.csv"))):
            if t["status"] != "complete":
                continue
            i, seed = int(t["configuration"]), int(t["seed"])
            c = cfgs[i]
            if src != sweep:   # map onto the target sweep's configuration with identical settings
                i = next(k for k, tc in enumerate(target) if _same_settings(tc, c))
            run = os.path.join(root, f"config_{int(t['configuration']):03d}", f"seed_{seed}", "candidate")
            log = json.load(open(os.path.join(run, "training_log.json")))
            rows.append(dict(
                sweep=sweep, config=i, seed=seed, algo=c["algo"], pool_delta=c.get("pool_delta", 0.0),
                clip_policy=c["clip_policy"],
                clip_coef=c["clip_coef"], ent_coef=c["ent_coef"], penalty=c["penalty"],
                penalty_target=c["penalty_target"] if c["penalty"] != "none" else "",
                nashconv=float(t["nashconv"]), adv_gap=float(t["adv_gap"]), good_gap=float(t["good_gap"]),
                nashconv_avg=float(t["nashconv_avg"]) if t.get("nashconv_avg") else "",
                kl_per_update=late_median(log, "kl_exact_final"),
                penalty_distance=late_median(log, "penalty_distance_final") if c["penalty"] != "none" else "",
                penalty_coef=late_median(log, "penalty_coef_used") if c["penalty"] != "none" else "",
                final_std=float(log["std"][-1]),
                run_dir=os.path.relpath(run, HERE)))
    return rows


def write_data(rows):
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    for sweep in SWEEPS:
        sub = [r for r in rows if r["sweep"] == sweep]
        with open(os.path.join(OUT, "data", f"{sweep}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sub[0]))
            w.writeheader(); w.writerows(sub)


def read_data():
    rows = []
    for sweep in SWEEPS:
        for r in csv.DictReader(open(os.path.join(OUT, "data", f"{sweep}.csv"))):
            for k in ("nashconv", "adv_gap", "good_gap", "kl_per_update", "final_std", "clip_coef", "ent_coef", "pool_delta"):
                r[k] = float(r[k])
            for k in ("nashconv_avg", "penalty_distance", "penalty_coef", "penalty_target"):
                r[k] = float(r[k]) if r[k] != "" else ""
            r["config"], r["seed"] = int(r["config"]), int(r["seed"])
            r["clip_policy"] = r["clip_policy"] == "True"
            rows.append(r)
    return rows


def groups(rows, sweep):
    g = defaultdict(list)
    for r in rows:
        if r["sweep"] == sweep:
            g[r["config"]].append(r)
    return g


def ms(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def methods(rows):
    """Headline comparison: (label, family, rows, value key)."""
    def pick(sweep, **kw):
        return [r for r in rows if r["sweep"] == sweep and all(r[k] == v for k, v in kw.items())]
    return [
        ("Clip 0.2", "clip", pick("entropy_clip_tanh", clip_coef=0.2, ent_coef=0.0), "nashconv"),
        ("KL", "kl", pick("penalty_screen_tanh", penalty="kl", penalty_target=0.01), "nashconv"),
        ("KL + clip", "kl", pick("penalty_followup_tanh", penalty="kl", clip_policy=True), "nashconv"),
        ("W2\naction", "tanh-action", pick("penalty_screen_tanh", penalty="tanh-action", penalty_target=0.0002), "nashconv"),
        ("W2 action\n+ clip", "tanh-action", pick("penalty_followup_tanh", penalty="tanh-action", clip_policy=True), "nashconv"),
        ("W2\nmovement", "tanh-movement", pick("penalty_screen_tanh", penalty="tanh-movement", penalty_target=0.00005), "nashconv"),
        ("W2 movement\n+ clip", "tanh-movement", pick("penalty_followup_tanh", penalty="tanh-movement", clip_policy=True), "nashconv"),
        ("FSP\nuniform", "fsp", pick("fsp_tanh"), "nashconv"),
        ("FSP\nδ=0.5", "fsp", pick("fsp_delta_tanh", pool_delta=0.5), "nashconv"),
        ("FSP\nδ=0.9", "fsp", pick("fsp_delta_tanh", pool_delta=0.9), "nashconv"),
    ]


def fsp_rows(rows):
    """Every FSP variant, final and average policy: (label, rows, key)."""
    def pick(sweep, **kw):
        return [r for r in rows if r["sweep"] == sweep and all(r[k] == v for k, v in kw.items())]
    out = []
    for lab, rs in (("uniform (δ=0)", pick("fsp_tanh")), ("δ=0.5", pick("fsp_delta_tanh", pool_delta=0.5)),
                    ("δ=0.9", pick("fsp_delta_tanh", pool_delta=0.9))):
        out += [(f"FSP {lab}, final policy", rs, "nashconv"), (f"FSP {lab}, average policy", rs, "nashconv_avg")]
    return out


def fsp_tune_rows(rows):
    """FSP PPO-settings tuning at delta 0.9: (clip, ent, rows). clip 0.2 / ent 0 comes from fsp_delta_tanh (5 seeds)."""
    out = [(0.2, 0.0, [r for r in rows if r["sweep"] == "fsp_delta_tanh" and r["pool_delta"] == 0.9])]
    for v in groups(rows, "fsp_tune_tanh").values():
        out.append((v[0]["clip_coef"], v[0]["ent_coef"], v))
    return sorted(out, key=lambda t: (t[1], t[0]))


def save(fig, name):
    d = os.path.join(OUT, "figures"); os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("saved figures/" + name)


# -------------------------------------------------------------------------------------------- figures
def fig_entropy(rows):
    g = groups(rows, "entropy_clip_tanh")
    ents = sorted({r["ent_coef"] for r in rows if r["sweep"] == "entropy_clip_tanh"})
    x = np.arange(len(ents))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    rng = np.random.default_rng(0)
    for k, clip in enumerate(sorted(CLIP_RAMP)):
        cells = [[r for v in g.values() for r in v if r["clip_coef"] == clip and r["ent_coef"] == e] for e in ents]
        m = np.array([ms([r["nashconv"] for r in c])[0] for c in cells])
        s = np.array([ms([r["nashconv"] for r in c])[1] for c in cells])
        dx = (k - 1) * 0.12
        ax.fill_between(x + dx, m - s, m + s, color=CLIP_RAMP[clip], alpha=0.15, lw=0)
        for xi, c in zip(x, cells):
            ax.scatter(xi + dx + rng.uniform(-.03, .03, len(c)), [r["nashconv"] for r in c], s=10,
                       color=CLIP_RAMP[clip], alpha=0.45, lw=0)
        ax.plot(x + dx, m, "-o", color=CLIP_RAMP[clip], ms=6, mec="white", mew=1.5, label=f"clip {clip}")
    best = min(((ms([r["nashconv"] for r in v])[0], v[0]) for v in g.values()), key=lambda t: t[0])
    ax.annotate(f"best: clip {best[1]['clip_coef']}, ent 0\nNashConv {best[0]:.1f}",
                xy=(0.12 * ([0.1, 0.2, 0.3].index(best[1]["clip_coef"]) - 1), best[0]),
                xytext=(0.35, 17), color=INK, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xticks(x, [f"{e:g}" for e in ents])
    ax.set_xlabel("entropy coefficient"); ax.set_ylabel("NashConv (lower is better)")
    ax.set_ylim(bottom=0)
    ax.set_title("More entropy, more exploitable", loc="left", color=INK)
    ax.legend(loc="upper left", title="PPO ratio clip", title_fontsize=10)
    save(fig, "entropy_sweep")


def fig_penalty_matched_kl(rows):
    """Clip-off penalty runs: NashConv against the step size each target actually produced."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    pts = defaultdict(list)
    for sweep in ("penalty_screen_tanh", "penalty_followup_tanh"):
        for v in groups(rows, sweep).values():
            if v[0]["clip_policy"]:
                continue
            pts[v[0]["penalty"]].append(v)
    for pen, cells in pts.items():
        cells.sort(key=lambda v: st.mean(r["kl_per_update"] for r in v))
        kx = [st.median(r["kl_per_update"] for r in v) for v in cells]
        m, s = zip(*[ms([r["nashconv"] for r in v]) for v in cells])
        for v in cells:
            ax.scatter([r["kl_per_update"] for r in v], [r["nashconv"] for r in v], s=12, color=C[pen], alpha=0.35, lw=0)
        ax.errorbar(kx, m, yerr=s, fmt="-o", color=C[pen], ms=7, mec="white", mew=1.5, capsize=0, elinewidth=1.2,
                    label=LABEL[pen])
    base = [r for r in rows if r["sweep"] == "entropy_clip_tanh" and r["clip_coef"] == 0.2 and r["ent_coef"] == 0.0]
    bm, bs = ms([r["nashconv"] for r in base])
    ax.axhspan(bm - bs, bm + bs, color=C["clip"], alpha=0.10, lw=0)
    ax.axhline(bm, color=C["clip"], lw=1.2, ls="--", label="clip 0.2 only (no penalty)")
    ax.set_xscale("log")
    ax.set_xlabel("KL between consecutive policies (per update, log scale)")
    ax.set_ylabel("NashConv (lower is better)"); ax.set_ylim(bottom=0)
    ax.set_title("KL penalty beats Wasserstein at matched step size", loc="left", color=INK)
    ax.set_ylim(0, 44)
    ax.legend(loc="upper right", fontsize=10)
    save(fig, "penalty_matched_kl")


PEER_SRC = os.path.join(RUNS, "peer_bound", "peer_check.json")
PEER_DATA = os.path.join(OUT, "data", "peer_bound.json")
# (plot label, family, key in peer_bound.json). Self-play methods first, then FSP (final policy).
PEER_METHODS = [
    ("Clip 0.2", "clip", "Clip 0.2"), ("KL", "kl", "KL"), ("KL + clip", "kl", "KL + clip"),
    ("W2\naction", "tanh-action", "W2 action"), ("W2 action\n+ clip", "tanh-action", "W2 action + clip"),
    ("W2\nmovement", "tanh-movement", "W2 movement"), ("W2 movement\n+ clip", "tanh-movement", "W2 movement + clip"),
    ("FSP\nuniform", "fsp", "FSP uniform"), ("FSP\nδ=0.5", "fsp", "FSP δ=0.5"), ("FSP\nδ=0.9", "fsp", "FSP δ=0.9"),
    ("FSP δ=0.9\ntuned*", "fsp", "FSP tuned clip 0.1 ent 0"),
]


def peer_read():
    """Peer-augmented NashConv check (peer_bound.py -> runs/peer_bound/peer_check.json), copied to results/data when present.
    Per checkpoint: learned and best-peer gains per role. Returns {method: [(learned, peer_augmented), ...]}."""
    if os.path.exists(PEER_SRC):
        os.makedirs(os.path.dirname(PEER_DATA), exist_ok=True)
        shutil.copyfile(PEER_SRC, PEER_DATA)
    if not os.path.exists(PEER_DATA):
        return None
    return {k: [(x["learned_c"] + x["learned_r"], max(x["learned_c"], x["peer_c"]) + max(x["learned_r"], x["peer_r"]))
                for x in v] for k, v in json.load(open(PEER_DATA)).items()}


def fig_methods(rows, peer=None):
    """Headline comparison. With peer data: learned NashConv (pale) next to peer-augmented NashConv (solid)."""
    if peer is None:
        ms_ = methods(rows)
        fig, ax = plt.subplots(figsize=(12.5, 5))
        rng = np.random.default_rng(1)
        for i, (lab, fam, rs, key) in enumerate(ms_):
            v = [r[key] for r in rs]
            m, s = ms(v)
            ax.bar(i, m, width=0.7, color=C[fam], alpha=0.85 if fam != "fsp" else 1.0, lw=0)
            ax.errorbar(i, m, yerr=s, color=INK, lw=1.2, capsize=0)
            ax.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=16, color="white", edgecolor=INK, lw=0.8, zorder=3)
            ax.text(i, max(m + s, max(v)) + 1.2, f"{m:.1f}\n(n={len(v)})", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(ms_)), [m[0] for m in ms_], fontsize=10)
        ax.set_ylabel("NashConv (lower is better)"); ax.set_ylim(0, max(max(r[m[3]] for r in m[2]) for m in ms_) * 1.18)
        ax.grid(axis="x", visible=False)
        ax.set_title("Trust region comparison (tanh policy, entropy 0; FSP bars = final policy)", loc="left", color=INK)
        save(fig, "method_comparison")
        return
    fig, ax = plt.subplots(figsize=(13, 5.4))
    rng = np.random.default_rng(1)
    w = 0.36
    n_self = sum(fam != "fsp" for _, fam, _ in PEER_METHODS)
    top = 0
    for i, (lab, fam, key) in enumerate(PEER_METHODS):
        learned, aug = zip(*peer[key])
        for dx, v, alpha in ((-w / 2, learned, 0.3), (w / 2, aug, 1.0)):
            m, s = ms(v)
            ax.bar(i + dx, m, width=w, color=C[fam], alpha=alpha, lw=0)
            ax.errorbar(i + dx, m, yerr=s, color=INK, lw=1.1, capsize=0)
            ax.scatter(i + dx + rng.uniform(-.08, .08, len(v)), v, s=11, color="white", edgecolor=INK, lw=0.7, zorder=3)
            top = max(top, max(v), m + s)
        m, _ = ms(aug)
        ax.text(i + w / 2, max(max(aug), m + ms(aug)[1]) + 1.5, f"{m:.1f}", ha="center", va="bottom",
                fontsize=9.5, color=INK, fontweight="bold")
    ax.axvline(n_self - 0.5, color=INK2, lw=0.8, ls=":")
    ax.text(n_self / 2 - 0.5, top * 1.12, "naive self-play", ha="center", fontsize=11, color=INK2)
    ax.text(n_self + (len(PEER_METHODS) - n_self) / 2 - 0.5, top * 1.12, "fictitious self-play", ha="center",
            fontsize=11, color=INK2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=INK2, alpha=0.3, label="learned best response only"),
                       Patch(color=INK2, label="with peer bound (max of learned BR and best other trained policy)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=10)
    ax.set_xticks(range(len(PEER_METHODS)), [m[0] for m in PEER_METHODS], fontsize=10)
    ax.set_ylabel("NashConv lower bound (lower is better)"); ax.set_ylim(0, top * 1.2)
    ax.grid(axis="x", visible=False)
    aug = lambda key: [a for _, a in peer[key]]
    sp = [ms(aug(key))[0] for _, fam, key in PEER_METHODS if fam != "fsp"]
    tuned = aug(PEER_METHODS[-1][2])
    ax.set_title(f"Peer bound narrows the gap: self-play {min(sp):.0f}–{max(sp):.0f}, tuned FSP {ms(tuned)[0]:.1f}",
                 loc="left", color=INK, pad=30)
    seeds = {len(peer[key]) for _, _, key in PEER_METHODS[:-1]}
    fig.text(0.01, -0.02, f"Entropy 0, tanh policy, final policies; {'/'.join(map(str, sorted(seeds)))} seeds per method. "
             f"*Tuned FSP: clip 0.1, ent 0, best of 5 FSP settings (picked on seeds 0-2), {len(tuned)} seeds. "
             "Bold = peer-augmented mean.", fontsize=9, color=INK2)
    save(fig, "method_comparison")


def fig_saturation(rows):
    """Why loose W2 targets fail: std collapses and per-update KL explodes while W2 stays at target."""
    if not os.path.isdir(RUNS):
        return
    g = groups(rows, "penalty_screen_tanh")
    pick = [("kl", 0.01, "KL 0.01"), ("tanh-action", 0.0002, "W2 action 0.0002 (tight)"),
            ("tanh-action", 0.002, "W2 action 0.002 (loose)")]
    styles = {"KL 0.01": (C["kl"], "-"), "W2 action 0.0002 (tight)": (C["tanh-action"], "-"),
              "W2 action 0.002 (loose)": (C["tanh-action"], ":")}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    for pen, tgt, lab in pick:
        v = next(v for v in g.values() if v[0]["penalty"] == pen and v[0]["penalty_target"] == tgt)
        logs = [json.load(open(os.path.join(HERE, r["run_dir"], "training_log.json"))) for r in v]
        steps = np.array(logs[0]["env_steps"]) / 1e6
        col, ls = styles[lab]
        for ax, key, f in ((axs[0], "std", lambda a: a), (axs[1], "kl_exact_final", lambda a: a),
                           (axs[2], "penalty_coef_used", lambda a: np.maximum(a, 1e-4))):
            y = np.median(np.array([lg[key] for lg in logs], dtype=float), axis=0)
            k = 25
            y = np.convolve(y, np.ones(k) / k, mode="valid")
            ax.plot(steps[k // 2: k // 2 + len(y)], f(y), color=col, ls=ls, label=lab)
    axs[0].set_title("policy std", loc="left"); axs[0].set_ylim(bottom=0)
    axs[1].set_title("KL per update", loc="left"); axs[1].set_yscale("log")
    axs[2].set_title("penalty coefficient", loc="left"); axs[2].set_yscale("log"); axs[2].set_ylim(5e-5, 1e3)
    axs[2].text(4.0, 1.3e-4, "→ 0 (floored at 1e-4)", ha="right", va="bottom", fontsize=9, color=INK2)
    for ax in axs:
        ax.set_xlabel("training steps (M)")
    axs[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("A loose W2 target lets the policy saturate tanh: std collapses, KL explodes, penalty switches off",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    save(fig, "w2_saturation")


# --------------------------------------------------------------------------------------- head to head
PEN_SHORT = {"kl": "KL", "tanh-action": "W2 action", "tanh-movement": "W2 movement"}


def config_label(sweep, c):
    if c["algo"] == "fsp":
        return f"FSP δ={c.get('pool_delta', 0.0):g}" + (f", clip {c['clip_coef']:g}, ent {c['ent_coef']:g}" if sweep == "fsp_tune_tanh" else "")
    if c["penalty"] != "none":
        return f"{PEN_SHORT[c['penalty']]} {c['penalty_target']:g}" + (" + clip" if c["clip_policy"] else "")
    return f"clip {c['clip_coef']:g}, ent {c['ent_coef']:g}"


def head_to_head_collect():
    """Each sweep's cross-play (every chaser seed vs every runner seed, 200 episodes per pair), averaged per
    configuration by the sweep itself (runs/<sweep>/crossplay_configs.json). Written as a long CSV per sweep."""
    out = {}
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    for sweep in SWEEPS:
        path = os.path.join(RUNS, sweep, "crossplay_configs.json")
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        cfgs = json.load(open(os.path.join(RUNS, sweep, "configurations.json")))
        labels = [config_label(sweep, cfgs[i]) for i in d["configuration_ids"]]
        out[sweep] = _write_h2h(sweep, d, labels)
    path = os.path.join(RUNS, TOURNAMENT, "crossplay_configs.json")
    if os.path.exists(path):
        d = json.load(open(path))
        names = {m["index"]: m["label"] for m in json.load(open(os.path.join(RUNS, TOURNAMENT, "methods.json")))["methods"]}
        out[TOURNAMENT] = _write_h2h(TOURNAMENT, d, [names[i] for i in d["configuration_ids"]])
    return out


def _write_h2h(sweep, d, labels):
    M, counts = np.array(d["chaser_return"]), np.array(d["seed_pair_counts"])
    with open(os.path.join(OUT, "data", f"head_to_head_{sweep}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chaser_config", "runner_config", "chaser_label", "runner_label", "chaser_return", "seed_pairs"])
        for i, ci in enumerate(d["configuration_ids"]):
            for j, cj in enumerate(d["configuration_ids"]):
                w.writerow([ci, cj, labels[i], labels[j], M[i, j], counts[i, j]])
    return labels, M, counts


def head_to_head_read():
    out = {}
    for sweep in SWEEPS + [TOURNAMENT]:
        path = os.path.join(OUT, "data", f"head_to_head_{sweep}.csv")
        if not os.path.exists(path):
            continue
        rs = list(csv.DictReader(open(path)))
        ids = sorted({int(r["chaser_config"]) for r in rs})
        pos = {c: k for k, c in enumerate(ids)}
        labels, M, counts = [""] * len(ids), np.zeros((len(ids), len(ids))), np.zeros((len(ids), len(ids)), int)
        for r in rs:
            i, j = pos[int(r["chaser_config"])], pos[int(r["runner_config"])]
            labels[i] = r["chaser_label"]; M[i, j] = float(r["chaser_return"]); counts[i, j] = int(r["seed_pairs"])
        out[sweep] = (labels, M, counts)
    return out


def strength(M):
    """Per configuration: mean chaser return it earns as chaser (vs every runner config, higher = better chaser),
    mean chaser return it concedes as runner (vs every chaser config, lower = better runner), and attack - conceded."""
    attack, conceded = M.mean(axis=1), M.mean(axis=0)
    return attack, conceded, attack - conceded


H2H_TITLE = {"entropy_clip_tanh": "Entropy × clipping", "penalty_screen_tanh": "Penalty screen (clipping off)",
             "penalty_followup_tanh": "Penalty follow-up", "fsp_delta_tanh": "FSP with δ-uniform opponents",
             "fsp_tanh": "FSP (uniform)", "fsp_tune_tanh": "FSP tuning (δ = 0.9)", TOURNAMENT: "Across methods (5 seeds each)"}


def fig_head_to_head(h2h):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#9ec5f0", "#2a78d6", "#123f7a"])
    for sweep, (labels, M, counts) in h2h.items():
        k = len(labels)
        if k < 2:
            continue
        size = max(4.5, 0.42 * k + 2.5)
        fig, ax = plt.subplots(figsize=(size + 1.6, size))
        im = ax.imshow(M, cmap=cmap, vmin=M.min(), vmax=M.max())
        ax.grid(False)
        fs = 10 if k <= 6 else 8 if k <= 10 else 5.5
        mid = (M.min() + M.max()) / 2
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=fs,
                        color="white" if M[i, j] > mid else INK)
        ax.set_xticks(range(k), labels, rotation=45, ha="right", fontsize=fs + 1)
        ax.set_yticks(range(k), labels, fontsize=fs + 1)
        ax.set_xlabel("runner policy (column)"); ax.set_ylabel("chaser policy (row)")
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("chaser return (runner gets the negative)")
        cb.outline.set_visible(False)
        import textwrap
        n = int(counts.min())
        note = textwrap.fill(f"Mean over all {n} chaser-seed × runner-seed pairs per cell, 200 episodes each, stochastic "
                             "policies. Higher = chaser wins more; a strong runner's column is light.", int(11 * size))
        ax.set_title(f"Head to head: {H2H_TITLE.get(sweep, sweep)}", loc="left", color=INK, pad=12 + 11 * note.count("\n") + 14)
        ax.text(0, 1.01, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK2)
        save(fig, f"head_to_head_{sweep}")


# --------------------------------------------------------------------------------------------- tables
def summary(rows, h2h=None, peer=None):
    L = ["# Results (tanh policy, self-play PPO on 1v1 Simple Tag)", "",
         "Generated by `src/make_figures.py`; per-policy rows in `data/`. NashConv: 4 warm-started best-response seeds",
         "x 1M steps per role, 200 episodes. Lower is better. `mean ± sd` over training seeds.", ""]

    L += ["## Headline comparison (entropy 0)", "", "| Method | NashConv | Seeds | Per seed |", "|---|---|---|---|"]
    for lab, _, rs, key in methods(rows):
        v = [r[key] for r in rs]; m, s = ms(v)
        L.append(f"| {lab.replace(chr(10), ' ')} | {m:.1f} ± {s:.1f} | {len(v)} | {', '.join(f'{x:.1f}' for x in v)} |")

    g = groups(rows, "entropy_clip_tanh")
    ents = sorted({r["ent_coef"] for v in g.values() for r in v})
    L += ["", "## Entropy × clipping (5 seeds)", "", "| clip \\ entropy | " + " | ".join(f"{e:g}" for e in ents) + " |",
          "|---" * (len(ents) + 1) + "|"]
    for clip in sorted(CLIP_RAMP):
        cells = []
        for e in ents:
            v = [r["nashconv"] for vv in g.values() for r in vv if r["clip_coef"] == clip and r["ent_coef"] == e]
            cells.append("{:.1f} ± {:.1f}".format(*ms(v)))
        L.append(f"| {clip} | " + " | ".join(cells) + " |")

    L += ["", "## Penalty runs", "",
          "| Sweep | Penalty | Target | Clip | NashConv | Seeds | KL / update | Final std |", "|---|---|---|---|---|---|---|---|"]
    for sweep in ("penalty_screen_tanh", "penalty_followup_tanh"):
        for v in groups(rows, sweep).values():
            r0 = v[0]; m, s = ms([r["nashconv"] for r in v])
            L.append(f"| {sweep.replace('_tanh', '')} | {r0['penalty']} | {r0['penalty_target']:g} | "
                     f"{'0.2' if r0['clip_policy'] else 'off'} | {m:.1f} ± {s:.1f} | {len(v)} | "
                     f"{st.median(r['kl_per_update'] for r in v):.4f} | {st.mean(r['final_std'] for r in v):.2f} |")
    L += ["", "KL / update: median over the second half of training. W2 penalties are measured on the squashed",
          "(tanh) actions; their targets are smaller than KL's because the distances are smaller at equal step size.", ""]

    if peer:
        L += ["## Peer-augmented NashConv", "",
              "Learned best responses are weak in the runner role: other trained runners (mostly the KL runner) gain ~11",
              "against most chasers, where the learned runner BR found 1-6. Any trained policy is a candidate best response,",
              "so per role we take max(learned BR gain, best other trained policy's gain) -- still a lower bound, but tighter.",
              "Peers are picked on cross-play data (seed 300000) and re-measured on 1000 fresh episodes (seed 500000).",
              "Source: `src/peer_bound.py`; per-checkpoint data in `data/peer_bound.json`.", "",
              "| Method | Seeds | Learned NashConv | Peer-augmented NashConv | Per seed (peer-augmented) |", "|---|---|---|---|---|"]
        for key, v in peer.items():
            lm, ls = ms([x for x, _ in v]); am, as_ = ms([a for _, a in v])
            L.append(f"| {key} | {len(v)} | {lm:.1f} ± {ls:.1f} | {am:.1f} ± {as_:.1f} | "
                     f"{', '.join(f'{a:.1f}' for _, a in v)} |")
        L.append("")
    L += ["## FSP variants (5 seeds)", "",
          "δ-uniform opponent sampling (Bansal et al. 2018): opponents and the scored average policy use only the newest",
          "(1 - δ) of the ~40 snapshots. δ = 0 is classic FSP. Same budget and PPO settings (clip 0.2, ent 0) throughout.", "",
          "| Variant | NashConv | Per seed |", "|---|---|---|"]
    for lab, rs, key in fsp_rows(rows):
        v = [r[key] for r in rs]; m, s = ms(v)
        L.append(f"| {lab} | {m:.1f} ± {s:.1f} | {', '.join(f'{x:.1f}' for x in v)} |")
    L.append("")

    L += ["## FSP tuning (δ = 0.9)", "",
          "PPO settings tuned for FSP itself instead of reused from self-play. clip 0.2 / ent 0 is the δ = 0.9 run above",
          "(5 seeds); the others have 3 seeds (runs/fsp_tune_tanh), except clip 0.1 / ent 0, the best setting, which has",
          "2 more (seeds 3-4, runs/fsp_tune_extra_seeds_tanh).", "",
          "**Caution:** clip 0.3 / ent 0 has a collapsed chaser (self-play chaser return ~3 vs ~30 normally). Its learned",
          "best-response chaser, warm-started from that chaser, stays stuck, while other trained chasers score ~65 more",
          "against its runner. Its low learned NashConv is an artifact of a failed best response, not a good policy.", "",
          "| Clip | Entropy | NashConv (final) | NashConv (average) | Seeds | Per seed (final) |", "|---|---|---|---|---|---|"]
    for clip, ent, rs in fsp_tune_rows(rows):
        v, a = [r["nashconv"] for r in rs], [r["nashconv_avg"] for r in rs]
        L.append(f"| {clip:g} | {ent:g} | {ms(v)[0]:.1f} ± {ms(v)[1]:.1f} | {ms(a)[0]:.1f} ± {ms(a)[1]:.1f} | {len(v)} | "
                 f"{', '.join(f'{x:.1f}' for x in v)} |")
    L.append("")

    if h2h:
        L += ["## Head to head (cross-play within each sweep)", "",
              "Every chaser seed of one configuration plays every runner seed of another (200 episodes per pair, stochastic",
              "policies); cells are mean chaser return (zero-sum). Matrices: `figures/head_to_head_<sweep>.png`,",
              "`data/head_to_head_<sweep>.csv`. Per configuration: **as chaser** = mean return earned against every runner",
              "config (higher = better chaser); **conceded as runner** = mean chaser return allowed against every chaser",
              "config (lower = better runner); **net** = the difference. Sorted by net. These rank policies against each",
              "other, not against a best response, so they complement NashConv rather than replace it.", ""]
        for sweep, (labels, M, _) in h2h.items():
            if len(labels) < 2:
                continue
            att, con, net = strength(M)
            L += [f"### {H2H_TITLE.get(sweep, sweep)}", "", "| Configuration | As chaser | Conceded as runner | Net |",
                  "|---|---|---|---|"]
            for i in np.argsort(-net):
                L.append(f"| {labels[i]} | {att[i]:.1f} | {con[i]:.1f} | {net[i]:+.1f} |")
            L.append("")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L))
    print("saved summary.md")


# ------------------------------------------------------------------------------------------- behavior
def behavior(rows, episodes, seed):
    import torch
    from matplotlib.animation import FuncAnimation, PillowWriter
    from envs.tag import TagVecEnv
    from opponents import load_policy
    from visualize import rollout, draw

    def median_seed(rs):
        rs = sorted(rs, key=lambda r: r["nashconv"])
        return rs[len(rs) // 2]

    def pick(sweep, **kw):
        return [r for r in rows if r["sweep"] == sweep and all(r[k] == v for k, v in kw.items())]

    policies = [
        ("Clip 0.2, ent 0", pick("entropy_clip_tanh", clip_coef=0.2, ent_coef=0.0)),
        ("Clip 0.2, ent 0.2", pick("entropy_clip_tanh", clip_coef=0.2, ent_coef=0.2)),
        ("FSP (final)", pick("fsp_tanh")),
        ("KL penalty 0.01", pick("penalty_screen_tanh", penalty="kl", penalty_target=0.01)),
        ("W2 movement 5e-5", pick("penalty_screen_tanh", penalty="tanh-movement", penalty_target=0.00005)),
    ]
    torch.set_num_threads(1)
    rolled, manifest = [], ["| Row | Run (median-NashConv seed) | NashConv |", "|---|---|---|"]
    for lab, rs in policies:
        r = median_seed(rs)
        run = os.path.join(HERE, r["run_dir"])
        cfg = json.load(open(os.path.join(run, "config.json")))
        venv = TagVecEnv(1, cfg["max_cycles"], seed=seed, symmetric=cfg.get("symmetric", True),
                         zero_sum=cfg.get("zero_sum", False), share_vel=cfg.get("share_vel", False))
        torch.manual_seed(seed)                       # same action noise stream for every policy
        eps = rollout(load_policy(os.path.join(run, "final.pt")), venv, episodes, seed, deterministic=False)
        rolled.append((f"{lab}\nNashConv {r['nashconv']:.1f}", eps))
        manifest.append(f"| {lab} | `src/{r['run_dir']}` | {r['nashconv']:.1f} |")
        print(f"rolled out {lab}: {r['run_dir']}")

    d = os.path.join(OUT, "behavior"); os.makedirs(d, exist_ok=True)
    R, E, T = len(rolled), episodes, rolled[0][1][0]["states"].__len__() - 1

    def grid():
        fig, axs = plt.subplots(R, E, figsize=(2.6 * E + 1.4, 2.7 * R), squeeze=False)
        for i, (lab, _) in enumerate(rolled):
            axs[i][0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=11, labelpad=12)
        return fig, axs

    def frame(axs, t):
        for i, (lab, eps) in enumerate(rolled):
            for j in range(E):
                draw(axs[i][j], eps[j], t)
                axs[i][j].title.set_fontsize(8)
                for sp in axs[i][j].spines.values():
                    sp.set_visible(False)
                axs[i][j].grid(False)
            axs[i][0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=11, labelpad=12)
        for j in range(E):
            axs[0][j].set_title(f"start {j + 1}\n" + axs[0][j].get_title(), fontsize=8)

    fig, axs = grid(); frame(axs, T); fig.tight_layout()
    fig.savefig(os.path.join(d, "behavior_grid.png"), dpi=200); fig.savefig(os.path.join(d, "behavior_grid.pdf"))
    plt.close(fig)
    fig, axs = grid(); fig.tight_layout()
    FuncAnimation(fig, lambda t: frame(axs, t), frames=T + 1).save(
        os.path.join(d, "behavior_grid.gif"), writer=PillowWriter(fps=6), dpi=70)
    plt.close(fig)
    open(os.path.join(d, "README.md"), "w").write(
        "# Behavior grid\n\nRed = chaser, green = runner, grey = obstacles, dashed = arena edge; trails show the path so far.\n"
        f"Every row plays the same {E} starting positions (env seeds {seed}..{seed + E - 1}) and the same action-noise seed;\n"
        "actions are sampled from the stochastic policy (the one NashConv scores). Each row is the training seed with the\n"
        "median NashConv for that setting. Titles show cumulative chaser / runner return.\n\n" + "\n".join(manifest) + "\n")
    print("saved behavior/behavior_grid.{png,pdf,gif}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from_data", action="store_true", help="rebuild from results/data/*.csv instead of runs/")
    p.add_argument("--skip_behavior", action="store_true")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=2024)
    a = p.parse_args()
    if a.from_data:
        rows, h2h = read_data(), head_to_head_read()
    else:
        rows, h2h = collect(), head_to_head_collect(); write_data(rows)
    fig_entropy(rows); fig_penalty_matched_kl(rows); peer = peer_read(); fig_methods(rows, peer); fig_head_to_head(h2h)
    if not a.from_data:
        fig_saturation(rows)
    summary(rows, h2h, peer)
    if not (a.from_data or a.skip_behavior):
        behavior(rows, a.episodes, a.seed)


if __name__ == "__main__":
    main()
