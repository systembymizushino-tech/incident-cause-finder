"""Turns the traces of one incident into a table with one row per service. The fault itself is never looked at."""
import collections
import numpy as np
from .service import EDGES, SERVICES

INDEX = {s: i for i, s in enumerate(SERVICES)}
NAMES = ["rate", "errors", "own_errors", "time_p50", "time_p95", "own_time_p50", "own_time_p95",          # what the service sees
         "in_failed", "in_timeout", "in_connection", "gap_p50", "gap_p95",                                # what its callers see
         "out_failed", "out_timeout", "out_time_p50", "out_max_p95"]                                      # its own calls
TIMES = [n for n in NAMES if "time_p" in n or "gap" in n or "out_max" in n]


def _q(values, q):
    return float(np.quantile(values, q)) if len(values) else 0.0


def _union(intervals):
    total, end = 0.0, -1.0
    for a, b in sorted(intervals):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def window(spans, seconds):
    """Numbers for each service in one time window."""
    children, server_of = collections.defaultdict(list), {}
    by = {k: collections.defaultdict(list) for k in ("server", "in", "out")}
    for s in spans:
        if s["kind"] == "server":
            by["server"][s["service"]].append(s)
            server_of[s["parent"]] = s
        else:
            by["out"][s["service"]].append(s)
            by["in"][s["peer"]].append(s)
            children[s["parent"]].append(s)
    table = np.zeros((len(SERVICES), len(NAMES)))
    for name, i in INDEX.items():
        server, incoming, out = (by[k][name] for k in ("server", "in", "out"))
        length = [s["end"] - s["start"] for s in server]
        own = [s["end"] - s["start"] - _union([(c["start"], c["end"]) for c in children[s["id"]]]) for s in server]
        # An error is the service's own if none of its calls failed.
        own_errors = [bool(s["error"]) and not any(c["error"] for c in children[s["id"]]) for s in server]
        share = lambda xs, what=None: float(np.mean([bool(x["error"]) if what is None else x["error"] == what for x in xs])) if xs else 0.0
        # Time that callers waited but the service did not see: the network, or a process too busy to answer.
        # It is negative when the caller gave up before the service finished.
        gap = [max(0.0, c["end"] - c["start"] - (server_of[c["id"]]["end"] - server_of[c["id"]]["start"])) for c in incoming if c["id"] in server_of]
        out_length = [c["end"] - c["start"] for c in out]
        table[i] = [len(server) / seconds, share(server), float(np.mean(own_errors)) if own_errors else 0.0,
                    _q(length, .5), _q(length, .95), _q(own, .5), _q(own, .95),
                    share(incoming), share(incoming, "timeout"), share(incoming, "connection"), _q(gap, .5), _q(gap, .95),
                    share(out), share(out, "timeout"), _q(out_length, .5), _q(out_length, .95)]
    return table


def table(incident, seconds=4.0):
    """Change of every number: a log ratio for times and rates, a difference for shares."""
    before, during = (window(incident[k], seconds) for k in ("before", "during"))
    ratio = np.isin(NAMES, TIMES + ["rate"])
    floor = np.where(np.array(NAMES) == "rate", 0.25, 0.002)
    out = np.where(ratio, np.log((np.maximum(during, 0) + floor) / (np.maximum(before, 0) + floor)), during - before)
    if not np.isfinite(out).all():
        raise ValueError("A feature is not a finite number")
    return out


def adjacency():
    calls = np.zeros((len(SERVICES), len(SERVICES)))
    for a, b in EDGES:
        calls[INDEX[a], INDEX[b]] = 1
    return calls


def with_context(x):
    """For a model that sees one service at a time: also its rank in the incident and what its neighbours look like.
    x: incidents x services x features."""
    calls = adjacency()
    centred = x - x.max(axis=1, keepdims=True)
    down = np.stack([np.where(calls[i][None, :, None] > 0, x, -9.0).max(axis=1) for i in range(len(SERVICES))], axis=1)
    up = np.stack([np.where(calls[:, i][None, :, None] > 0, x, -9.0).max(axis=1) for i in range(len(SERVICES))], axis=1)
    return np.concatenate([x, centred, down, up], axis=2)
