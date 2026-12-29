"""One small web service. The lab starts nine of them, each in its own process.

  python -m incident.service orders 9104 '{"inventory": 9105, ...}'

Every request creates OpenTelemetry spans, and the trace id travels between services in the standard header.
"""
import asyncio, json, random, sys, time
import aiohttp
from aiohttp import web
from opentelemetry import propagate, trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import SpanKind, Status, StatusCode

# Who calls whom, for each kind of visit. Calls in one inner list happen at the same time.
CALLS = {
    "gateway": {"browse": [["catalog"]], "login": [["users"]], "checkout": [["users"], ["orders"]]},
    "catalog": {"browse": [["search", "pricing"]]},
    "orders": {"checkout": [["inventory", "pricing"], ["payments"]]},
    "payments": {"checkout": [["ledger"]]},
}
SERVICES = ["gateway", "users", "catalog", "search", "pricing", "orders", "inventory", "payments", "ledger"]
EDGES = sorted({(a, b) for a, kinds in CALLS.items() for steps in kinds.values() for s in steps for b in s})
TIMEOUT = 0.4


class Memory(SpanExporter):
    def __init__(self):
        self.spans = []

    def export(self, spans):
        for s in spans:
            a = s.attributes
            self.spans.append({
                "service": a["service.name"], "kind": "server" if s.kind == SpanKind.SERVER else "client",
                "peer": a.get("peer.service"), "error": a.get("error.type"), "start": s.start_time / 1e9, "end": s.end_time / 1e9,
                "trace": f"{s.context.trace_id:032x}", "id": f"{s.context.span_id:016x}",
                "parent": f"{s.parent.span_id:016x}" if s.parent else None})
        return SpanExportResult.SUCCESS


async def main(name, port, ports):
    memory = Memory()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer("incident")
    state = {"fault": {}, "work": 0.004}
    places = asyncio.Semaphore(32)
    small = {}
    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))

    async def call(peer, kind):
        limit = state["fault"].get("timeout", TIMEOUT)
        for attempt in range(2):  # one retry, as real services often do
            with tracer.start_as_current_span("GET " + peer, kind=SpanKind.CLIENT, record_exception=False,
                                              attributes={"service.name": name, "peer.service": peer}) as span:
                headers, problem = {}, None
                propagate.inject(headers)
                try:
                    async with session.get(f"http://127.0.0.1:{ports[peer]}/{kind}", headers=headers,
                                           timeout=aiohttp.ClientTimeout(total=limit)) as r:
                        if r.status == 200:
                            return True
                        problem = "500"
                except asyncio.TimeoutError:
                    problem = "timeout"
                except aiohttp.ClientError:
                    problem = "connection"
                span.set_attribute("error.type", problem)
                span.set_status(Status(StatusCode.ERROR))
        return False

    async def handle(request):
        fault = state["fault"]
        if fault.get("crash"):
            request.transport.abort()  # the caller sees a lost connection and this service records nothing
            return web.Response()
        if fault.get("network"):
            await asyncio.sleep(random.expovariate(1 / fault["network"]))  # before the span: not visible here
        kind = request.path[1:]
        with tracer.start_as_current_span("/" + kind, context=propagate.extract(request.headers), kind=SpanKind.SERVER,
                                          attributes={"service.name": name}) as span:
            gate = small.setdefault(fault["pool"], asyncio.Semaphore(fault["pool"])) if "pool" in fault else places
            async with gate:
                await asyncio.sleep(state["work"] * random.lognormvariate(0, 0.5) + fault.get("slow", 0) * random.lognormvariate(0, 0.3))
                if "cpu" in fault:
                    end = time.perf_counter() + fault["cpu"]
                    while time.perf_counter() < end:
                        pass
                good = random.random() >= fault.get("errors", 0)
                for step in CALLS.get(name, {}).get(kind, []) if good else []:
                    if not all(await asyncio.gather(*(call(p, kind) for p in step))):
                        good = False
                        break
            if not good:
                span.set_attribute("error.type", "500")
                span.set_status(Status(StatusCode.ERROR))
        return web.Response(status=200 if good else 500)

    async def pauses():
        while True:
            pause = state["fault"].get("pause")
            await asyncio.sleep(0.6 * random.uniform(0.7, 1.3) if pause else 0.1)
            if pause:
                time.sleep(pause)  # the whole process stops, like a long garbage collection

    async def control(request):
        if request.method == "POST":
            new = await request.json()
            state["fault"], state["work"] = new["fault"], new["work"]
            small.clear()
            return web.Response()
        spans, memory.spans = memory.spans, []
        return web.json_response(spans)

    app = web.Application()
    app.router.add_route("*", "/_control", control)
    app.router.add_get("/{kind}", handle)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    background = asyncio.create_task(pauses())
    print("ready", flush=True)
    await asyncio.get_running_loop().run_in_executor(None, sys.stdin.read)  # ends when the lab goes away
    background.cancel()
    await session.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])))
