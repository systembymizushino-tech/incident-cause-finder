"""python -m incident.study

Three tests, from easy to hard:
  known    the fault kinds in the test were also in training (5 folds)
  service  the broken service was never broken in training
  kind     the fault kind was never in training
"""
import collections, gzip, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .features import SERVICES, table
from .models import Boosting, Graph, rule_loudest, rule_own

LEARNERS = {"boosting": Boosting, "network without the graph": lambda: Graph(use_graph=False), "graph network": Graph}


def load():
    cache = Path("data/features.npz")
    source = Path("data/incidents.jsonl.gz")
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in (source, Path(__file__).with_name("features.py"))):
        c = np.load(cache)
        return c["x"], c["y"], c["kinds"], c["distracted"]
    with gzip.open("data/incidents.jsonl.gz", "rt") as f:
        rows = [json.loads(l) for l in f]
    rows.sort(key=lambda r: r["seed"])
    out = {"x": np.stack([table(r) for r in rows]), "y": np.array([SERVICES.index(r["service"]) for r in rows]),
           "kinds": np.array([r["kind"] for r in rows]), "distracted": np.array([r["distraction"] is not None for r in rows])}
    np.savez(cache, **out)
    return tuple(out.values())


def rank(score, y):
    """1 means the cause was the first suspect. Ties count against the method."""
    if not np.isfinite(score).all():
        raise ValueError("A score is not a finite number")
    return (score >= score[np.arange(len(y)), y][:, None]).sum(1)


def confidence(score):
    """How far the first suspect is ahead of the second."""
    top = np.sort(score, axis=1)
    return top[:, -1] - top[:, -2]


def summary(score, y):
    r = rank(score, y)
    right, sure = r == 1, confidence(score)
    keep = sure >= np.quantile(sure, 0.3)  # answer only the 70% it is most sure about
    rng = np.random.default_rng(0)
    boot = [right[rng.integers(0, len(y), len(y))].mean() for _ in range(2000)]
    return {"first": float(right.mean()), "first_95": [round(float(q), 3) for q in np.quantile(boot, [0.025, 0.975])],
            "top3": float((r <= 3).mean()), "first_when_sure": float(right[keep].mean())}


def splits(test, y, kinds):
    if test == "known":
        return list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, kinds))
    group = y if test == "service" else kinds
    return [(np.where(group != g)[0], np.where(group == g)[0]) for g in np.unique(group)]


def main():
    x, y, kinds, distracted = load()
    print(len(y), "incidents", dict(collections.Counter(kinds.tolist())))
    report = {"incidents": len(y), "with_distraction": int(distracted.sum()), "tests": {}, "by_kind": {}, "gain_of_graph_over_rule": {}}
    for test in ("known", "service", "kind"):
        scores = {"rule: loudest service": rule_loudest(x), "rule: own errors and time": rule_own(x)}
        for name, make in LEARNERS.items():
            s = np.zeros((len(y), len(SERVICES)))
            for fit, held in splits(test, y, kinds):
                s[held] = make().fit(x[fit], y[fit]).score(x[held])
            scores[name] = s
        report["tests"][test] = {n: summary(s, y) for n, s in scores.items()}
        report["by_kind"][test] = {n: {k: round(float((rank(s, y) == 1)[kinds == k].mean()), 3) for k in map(str, np.unique(kinds))} for n, s in scores.items()}
        report["tests"][test]["with_distraction"] = {n: round(float((rank(s, y) == 1)[distracted].mean()), 3) for n, s in scores.items()}
        a, b = (rank(scores[n], y) == 1 for n in ("graph network", "rule: own errors and time"))
        rng = np.random.default_rng(1)
        d = [(a[i].mean() - b[i].mean()) for i in rng.integers(0, len(y), (2000, len(y)))]
        report["gain_of_graph_over_rule"][test] = [round(float(q), 3) for q in np.quantile(d, [0.025, 0.975])]
        print("\n" + test)
        for n in scores:
            r = report["tests"][test][n]
            print(f"  {n:28} first {r['first']:.3f} {r['first_95']}  top3 {r['top3']:.3f}  when sure {r['first_when_sure']:.3f}",
                  report["by_kind"][test][n])
    Path("results").mkdir(exist_ok=True)
    json.dump(report, open("results/report.json", "w"), indent=2)


if __name__ == "__main__":
    main()
