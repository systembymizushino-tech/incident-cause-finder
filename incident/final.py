"""python -m incident.final

Repeats the hardest test with other random starts, then trains the model that the dashboard uses."""
import json
import numpy as np
import torch
from .features import NAMES
from .models import Graph, rule_own
from .study import confidence, load, rank, splits


def main():
    x, y, kinds, _ = load()
    rule = rank(rule_own(x), y) == 1
    out, kept = {}, None
    for name, use_graph in (("network without the graph", False), ("graph network", True)):
        runs = []
        for seed in range(3):
            s = np.zeros(x.shape[:2])
            for fit, held in splits("kind", y, kinds):
                s[held] = Graph(use_graph=use_graph).fit(x[fit], y[fit], seed=seed).score(x[held])
            runs.append(s)
            print(name, seed, (rank(s, y) == 1).mean(), flush=True)
        right = np.mean([rank(s, y) == 1 for s in runs], axis=0)
        i = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
        out[name] = {"first_per_seed": [float((rank(s, y) == 1).mean()) for s in runs], "first": float(right.mean()),
                     "gain_over_rule_95": [round(float(q), 3) for q in np.quantile(right[i].mean(1) - rule[i].mean(1), [0.025, 0.975])],
                     "by_kind": {k: round(float(right[kinds == k].mean()), 3) for k in map(str, np.unique(kinds))}}
        if not use_graph:
            kept = runs
    # When should it say "not sure"? Lead of the first suspect, measured on fault kinds that were not in training.
    lead = np.concatenate([confidence(s) for s in kept])
    right = np.concatenate([rank(s, y) == 1 for s in kept])
    cut = float(np.quantile(lead, 0.3))
    out["not_sure_below"] = cut
    out["right_when_sure"], out["right_when_not_sure"] = float(right[lead >= cut].mean()), float(right[lead < cut].mean())
    json.dump(out, open("results/unseen.json", "w"), indent=2)
    model = Graph(use_graph=False).fit(x, y)
    torch.save({"nets": [n.state_dict() for n in model.nets], "mean": torch.tensor(model.mean), "scale": torch.tensor(model.scale), "cut": cut,
                "features": NAMES}, "incident/model.pt")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
