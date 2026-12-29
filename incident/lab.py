"""Starts the services, sends traffic, breaks something, and records the traces.

  python -m incident.lab 800      records 800 incidents into data/incidents.jsonl.gz
"""
import asyncio, collections, gzip, json, random, sys, time
from pathlib import Path
import aiohttp
from .service import CALLS, SERVICES

SECONDS = 4.0  # before the fault, and again during it
FAULTS = {
    "crash": lambda r: {"crash": True},
    "errors": lambda r: {"errors": r.uniform(0.25, 0.9)},
    "slow": lambda r: {"slow": r.uniform(0.03, 0.25)},                 # e.g. a slow disk or query
    "cpu": lambda r: {"cpu": r.uniform(0.012, 0.03)},                  # work that blocks everything else
    "network": lambda r: {"network": r.uniform(0.03, 0.2)},            # on the way to the service
    "pool": lambda r: {"pool": 1, "slow": r.uniform(0.01, 0.03)},      # requests queue for one connection
    "pause": lambda r: {"pause": r.uniform(0.2, 0.45)},                # the process freezes now and then
    "timeout": lambda r: {"timeout": r.uniform(0.002, 0.008)},         # its own setting is wrong, others are healthy
}


class Lab:
    def __init__(self, first_port):
        self.ports = {s: first_port + i for i, s in enumerate(SERVICES)}

    async def __aenter__(self):
        self.processes = []
        for s in SERVICES:
            p = await asyncio.create_subprocess_exec(sys.executable, "-m", "incident.service", s, str(self.ports[s]), json.dumps(self.ports),
                                                     stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            self.processes.append(p)
        for p in self.processes:
            await p.stdout.readline()
        self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
        return self

    async def __aexit__(self, *_):
        await self.session.close()
        for p in self.processes:
            p.kill()
            await p.wait()

    async def set(self, service, fault, work):
        async with self.session.post(f"http://127.0.0.1:{self.ports[service]}/_control", json={"fault": fault, "work": work}):
            pass

    async def spans(self):
        async def one(s):
            async with self.session.get(f"http://127.0.0.1:{self.ports[s]}/_control") as r:
                return await r.json()
        return [x for part in await asyncio.gather(*map(one, SERVICES)) for x in part]

    async def traffic(self, rate, seconds, rng):
        async def visit(kind):
            try:
                async with self.session.get(f"http://127.0.0.1:{self.ports['gateway']}/{kind}", timeout=aiohttp.ClientTimeout(total=3)):
                    pass
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
        end, tasks = time.monotonic() + seconds, []
        while time.monotonic() < end:
            tasks.append(asyncio.create_task(visit(rng.choices(["browse", "login", "checkout"], [3, 1, 3])[0])))
            await asyncio.sleep(rng.expovariate(rate))
        await asyncio.gather(*tasks)

    async def incident(self, seed, service, kind):
        """Healthy traffic, then the same with one fault. In a third of cases a healthy service also gets a bit slower."""
        rng = random.Random(seed)
        work = {s: rng.uniform(0.002, 0.008) for s in SERVICES}
        rate = rng.uniform(15, 35)
        await asyncio.gather(*(self.set(s, {}, work[s]) for s in SERVICES))
        await self.traffic(rate, 0.5, rng)
        await self.spans()
        await self.traffic(rate, SECONDS, rng)
        before = await self.spans()
        fault = FAULTS[kind](rng)
        distraction = rng.choice([s for s in SERVICES if s != service]) if rng.random() < 1 / 3 else None
        if distraction:
            await self.set(distraction, {}, work[distraction] * rng.uniform(1.5, 3))
        await self.set(service, fault, work[service])
        await self.traffic(rate * rng.uniform(0.8, 1.3), SECONDS, rng)
        during = await self.spans()
        return {"seed": seed, "service": service, "kind": kind, "fault": fault, "distraction": distraction,
                "before": before, "during": during}


def plan(count):
    """Every fault kind equally often, on every service that can have it."""
    jobs, rng = [], random.Random(7)
    for i in range(count):
        kind = list(FAULTS)[i % len(FAULTS)]
        options = [s for s in SERVICES if kind != "timeout" or s in CALLS]
        jobs.append((i, options[(i // len(FAULTS)) % len(options)], kind))
    rng.shuffle(jobs)
    return jobs


async def record(count, labs=5):
    jobs, start, done = plan(count), time.time(), collections.Counter()
    Path("data").mkdir(exist_ok=True)
    with gzip.open("data/incidents.jsonl.gz", "wt", compresslevel=3) as out:
        async def worker(n):
            async with Lab(9100 + 20 * n) as lab:
                while jobs:
                    x = await lab.incident(*jobs.pop())
                    out.write(json.dumps(x) + "\n")
                    done["all"] += 1
                    if done["all"] % 50 == 0:
                        print(done["all"], "incidents", round(time.time() - start), "s", flush=True)
        await asyncio.gather(*map(worker, range(labs)))


if __name__ == "__main__":
    asyncio.run(record(int(sys.argv[1])))
