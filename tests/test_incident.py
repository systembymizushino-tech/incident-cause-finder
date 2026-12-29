import asyncio
import numpy as np
import pytest
from incident.diagnose import diagnose
from incident.features import NAMES, SERVICES, _union, table, with_context
from incident.lab import FAULTS, Lab, plan
from incident.models import Graph, rule_own
from incident.service import CALLS
from incident.study import rank, splits


def span(service, kind, start, end, id, parent=None, error=None, peer=None):
    return dict(service=service, kind=kind, start=start, end=end, id=id, parent=parent, error=error, peer=peer, trace="t")


def visit(n, own=0.01, gap=0.001, error=None):
    """gateway calls users; users takes `own` seconds."""
    t = float(n)
    return [span("gateway", "server", t, t + own + 0.02, f"g{n}", error=error and "500"),
            span("gateway", "client", t + 0.01, t + 0.01 + own + gap, f"c{n}", f"g{n}", error, "users"),
            span("users", "server", t + 0.01 + gap, t + 0.01 + gap + own, f"u{n}", f"c{n}", error)]


def cell(x, service, name):
    return x[SERVICES.index(service), NAMES.index(name)]


def test_overlapping_calls_are_not_counted_twice():
    assert _union([(0, 2), (1, 3), (5, 6)]) == 4


def test_a_slow_service_is_blamed_and_not_its_caller():
    x = table({"before": sum(map(visit, range(20)), []), "during": sum((visit(i, own=0.2) for i in range(20)), [])})
    assert cell(x, "users", "own_time_p95") > 2
    assert cell(x, "gateway", "time_p95") > 1.5 and cell(x, "gateway", "own_time_p95") < 0.1
    assert SERVICES[rule_own(x[None])[0].argmax()] == "users"


def test_errors_passed_on_are_not_own_errors():
    x = table({"before": sum(map(visit, range(20)), []), "during": sum((visit(i, error="500") for i in range(20)), [])})
    assert cell(x, "users", "own_errors") == 1 and cell(x, "gateway", "errors") == 1 and cell(x, "gateway", "own_errors") == 0


def test_a_silent_service_and_a_late_answer_give_finite_numbers():
    assert np.isfinite(table({"before": sum(map(visit, range(5)), []), "during": []})).all()
    late = [span("gateway", "client", 0, 0.1, "c", "g", "timeout", "users"), span("users", "server", 0.01, 0.9, "u", "c")]
    assert np.isfinite(table({"before": late, "during": late})).all()


def test_splits_never_mix_training_and_test():
    y, kinds = np.arange(90) % 9, np.array(["a", "b", "c"] * 30)
    for fit, held in splits("kind", y, kinds):
        assert not set(kinds[fit]) & set(kinds[held])
    for fit, held in splits("service", y, kinds):
        assert not set(y[fit]) & set(y[held])


def test_rank_counts_ties_against_the_method_and_rejects_nan():
    assert rank(np.array([[1.0, 1.0, 0.0]]), np.array([0]))[0] == 2
    with pytest.raises(ValueError):
        rank(np.array([[np.nan, 1.0]]), np.array([0]))


def test_the_plan_is_balanced_and_possible():
    jobs = plan(80)
    assert all(sum(k == kind for *_, k in jobs) == 10 for kind in FAULTS)
    assert all(s in CALLS for _, s, k in jobs if k == "timeout")


def test_the_network_learns_a_simple_pattern():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, len(SERVICES), len(NAMES))), rng.integers(0, len(SERVICES), 300)
    x[np.arange(300), y, 0] += 4
    s = Graph(members=1, epochs=30).fit(x[:200], y[:200]).score(x[200:])
    assert (rank(s, y[200:]) == 1).mean() > 0.9
    assert with_context(x).shape == (300, len(SERVICES), 4 * len(NAMES))


def test_a_real_crash_is_found():
    async def go():
        async with Lab(9700) as lab:
            return await lab.incident(1, "payments", "crash")
    x = asyncio.run(go())
    r = diagnose(x["before"], x["during"])
    assert r["suspects"][0]["service"] == "payments" and r["suspects"][0]["evidence"]
