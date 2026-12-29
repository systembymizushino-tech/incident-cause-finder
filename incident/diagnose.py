"""Names the most likely cause from two sets of traces: healthy, and during the incident."""
from pathlib import Path
import numpy as np
import torch
from .features import NAMES, SERVICES, table
from .models import Graph, GraphNet

_model = None


def model():
    global _model
    if _model is None:
        saved = torch.load(Path(__file__).with_name("model.pt"), weights_only=True)  # plain numbers only, no code
        if saved["features"] != NAMES:
            raise ValueError("The model was trained with other features. Run: python -m incident.final")
        m = Graph(use_graph=False)
        m.mean, m.scale, m.cut = saved["mean"].numpy(), saved["scale"].numpy(), saved["cut"]
        m.nets = []
        for state in saved["nets"]:
            net = GraphNet(len(NAMES), use_graph=False)
            net.load_state_dict(state)
            m.nets.append(net.eval())
        _model = m
    return _model


def evidence(row):
    """The largest changes in words, for a person to check. The model does not use these sentences."""
    v, found = dict(zip(NAMES, row)), []
    share = lambda name, text: found.append((abs(v[name]) * 4, text.format(f"{v[name]:+.0%}"))) if v[name] > 0.03 else None
    times = lambda name, text: found.append((v[name], text.format(f"{np.exp(v[name]):.1f}"))) if v[name] > 0.4 else None
    share("own_errors", "errors that start here: {}")
    share("in_connection", "lost connections from its callers: {}")
    share("in_timeout", "callers giving up on it: {}")
    share("out_timeout", "giving up on its own calls: {}")
    times("own_time_p95", "its own work is {} times slower")
    times("gap_p95", "delay before it answers is {} times longer")
    if v["rate"] < -1:
        found.append((-v["rate"], f"receives {1 - np.exp(v['rate']):.0%} fewer requests"))
    return [t for _, t in sorted(found, reverse=True)[:3]]


def diagnose(before, during):
    x = table({"before": before, "during": during})
    m = model()
    score = m.score(x[None])[0]
    order = np.argsort(-score)
    chance = np.exp(score) / np.exp(score).sum()
    return {"sure": bool(score[order[0]] - score[order[1]] >= m.cut),
            "suspects": [{"service": SERVICES[i], "score": round(float(chance[i]), 3), "evidence": evidence(x[i])} for i in order]}
