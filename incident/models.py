"""Each method gives every service a score. The highest is the suspected cause."""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn
from .features import NAMES, adjacency, with_context

F = {n: i for i, n in enumerate(NAMES)}
torch.set_num_threads(2)


def rule_loudest(x):
    """What many dashboards suggest: the service with the most errors or the largest slowdown."""
    return 3 * x[..., F["errors"]] + x[..., F["time_p95"]]


def rule_own(x):
    """What an experienced engineer checks: errors and time that started in the service or on the way to it."""
    return (3 * x[..., F["own_errors"]] + 3 * x[..., F["in_connection"]] + 2 * x[..., F["in_timeout"]]
            + np.maximum(x[..., F["own_time_p95"]], x[..., F["gap_p95"]]))


class Boosting:
    def fit(self, x, y, seed=0):
        z = with_context(x)
        flat = z.reshape(-1, z.shape[-1])
        label = (np.arange(x.shape[1])[None] == y[:, None]).ravel()
        self.model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=200, min_samples_leaf=15,
                                                    l2_regularization=1.0, random_state=seed).fit(flat, label)
        return self

    def score(self, x):
        z = with_context(x)
        p = np.clip(self.model.predict_proba(z.reshape(-1, z.shape[-1]))[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(x.shape[:2])


class GraphNet(nn.Module):
    """Messages travel along the calls in both directions. All services share the same weights, and the network is
    never told a service's name, so it cannot learn that one of them is "usually" the cause."""

    def __init__(self, size, width=48, rounds=3, use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.first = nn.Linear(size, width)
        self.rounds = nn.ModuleList(nn.ModuleDict({"me": nn.Linear(width, width), "down": nn.Linear(width, width), "up": nn.Linear(width, width),
                                                   "all": nn.Linear(width, width), "norm": nn.LayerNorm(width)}) for _ in range(rounds))
        self.last = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        calls = torch.tensor(adjacency(), dtype=torch.float32)
        self.register_buffer("down", calls / calls.sum(1, keepdim=True).clamp(min=1))
        self.register_buffer("up", calls.T / calls.T.sum(1, keepdim=True).clamp(min=1))

    def forward(self, x):
        h = nn.functional.gelu(self.first(x))
        for r in self.rounds:
            m = r["me"](h) + r["all"](h.mean(1, keepdim=True))
            if self.use_graph:
                m = m + r["down"](self.down @ h) + r["up"](self.up @ h)
            h = r["norm"](h + nn.functional.gelu(m))
        return self.last(h).squeeze(-1)


class Graph:
    """The average of a few networks with different random starts."""

    def __init__(self, use_graph=True, members=3, epochs=120):
        self.use_graph, self.members, self.epochs = use_graph, members, epochs

    def fit(self, x, y, seed=0):
        self.mean, self.scale = x.mean((0, 1)), x.std((0, 1)) + 1e-3
        a, b, self.nets = self._prepare(x), torch.tensor(y), []
        for m in range(self.members):
            torch.manual_seed(100 * seed + m)
            net = GraphNet(x.shape[-1], use_graph=self.use_graph)
            steps = self.epochs * (len(a) // 64 + 1)
            best = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
            plan = torch.optim.lr_scheduler.OneCycleLR(best, 3e-3, total_steps=steps)
            net.train()
            for step in range(steps):
                i = torch.randint(len(a), (64,))
                loss = nn.functional.cross_entropy(net(a[i]), b[i], label_smoothing=0.05)
                best.zero_grad()
                loss.backward()
                best.step()
                plan.step()
            self.nets.append(net.eval())
        return self

    def _prepare(self, x):
        return torch.tensor(np.clip((x - self.mean) / self.scale, -6, 6), dtype=torch.float32)

    def score(self, x):
        with torch.no_grad():
            p = torch.stack([net(self._prepare(x)).softmax(-1) for net in self.nets]).mean(0)
        return p.clamp(min=1e-9).log().numpy()
