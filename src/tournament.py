"""Cross-method head-to-head tournament from finished sweeps (no training).

    python tournament.py --config configs/tournament_tanh.yaml --out_dir runs/tournament_tanh

Resolves each method's checkpoints (<sweep>/config_XXX/seed_S/candidate/final.pt), checks every source
configuration against the sweep's configurations.json, then runs exploit.crossplay over all checkpoints.
Writes <out_dir>/crossplay.{json,png} (per checkpoint), crossplay_configs.{json,png} (method averages over all
seed pairs; "configuration" = method index), and methods.json (method index -> label and checkpoints).
"""
import argparse, json, os

import torch
import yaml

import exploit

HERE = os.path.dirname(os.path.abspath(__file__))


def resolve(cfg, runs):
    ckpts, ids, seeds, methods = [], [], [], []
    for m, method in enumerate(cfg["methods"]):
        got = []
        for s in method["sources"]:
            settings = json.load(open(os.path.join(runs, s["sweep"], "configurations.json")))[s["config"]]
            wrong = {k: (settings.get(k), v) for k, v in s.get("expect", {}).items() if settings.get(k) != v}
            if wrong:
                raise ValueError(f"{method['label']}: {s['sweep']} config {s['config']} has (actual, expected) {wrong}")
            for seed in s["seeds"]:
                path = os.path.join(runs, s["sweep"], f"config_{s['config']:03d}", f"seed_{seed}", "candidate", "final.pt")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"{method['label']}: missing {path}")
                got.append(seed); ckpts.append(path); ids.append(m); seeds.append(seed)
        if sorted(got) != sorted(cfg["seeds"]):
            raise ValueError(f"{method['label']}: seeds {sorted(got)}, expected {sorted(cfg['seeds'])}")
        methods.append(dict(index=m, label=method["label"], checkpoints=ckpts[-len(got):]))
    return ckpts, ids, seeds, methods


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--runs", default=os.path.join(HERE, "runs"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(args.config))
    ckpts, ids, seeds, methods = resolve(cfg, args.runs)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "methods.json"), "w") as f:
        json.dump(dict(config=cfg, methods=methods), f, indent=1)
    print(f"{len(methods)} methods, {len(ckpts)} checkpoints, {len(ckpts) ** 2} matches", flush=True)
    exploit.crossplay(ckpts, episodes=cfg["episodes"], seed=cfg["seed"], out=os.path.join(args.out_dir, "crossplay"),
                      device=args.device, labels=[f"{methods[m]['label']} | seed {s}" for m, s in zip(ids, seeds)],
                      configuration_ids=ids, seeds=seeds, expected_seeds=cfg["seeds"])


if __name__ == "__main__":
    main()
