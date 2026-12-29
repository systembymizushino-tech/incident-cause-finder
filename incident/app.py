"""A live dashboard: break a real service and see whether the model finds it.

  python -m incident.app      then open http://localhost:8000
"""
import asyncio, json, os, random
from pathlib import Path
from aiohttp import web
from .diagnose import diagnose
from .lab import FAULTS, SECONDS, Lab
from .service import CALLS, EDGES, SERVICES

HERE = Path(__file__).parent


async def lab_context(app):
    async with Lab(int(os.environ.get("LAB_PORT", "9300"))) as lab:
        app["lab"], app["busy"] = lab, asyncio.Lock()
        yield


async def info(_):
    return web.json_response({"services": SERVICES, "edges": EDGES, "faults": {k: [s for s in SERVICES if k != "timeout" or s in CALLS] for k in FAULTS},
                              "seconds": 2 * SECONDS + 0.5})


async def incident(request):
    try:
        wanted = await request.json()
        service, kind = wanted.get("service") or random.choice(SERVICES), wanted.get("kind") or random.choice(list(FAULTS))
    except (ValueError, AttributeError):
        raise web.HTTPBadRequest(text="Send a JSON object")
    if not wanted.get("service") and kind == "timeout":
        service = random.choice(list(CALLS))
    if service not in SERVICES or kind not in FAULTS or (kind == "timeout" and service not in CALLS):
        raise web.HTTPBadRequest(text="Unknown service or fault")
    if request.app["busy"].locked():
        raise web.HTTPConflict(text="Another incident is running")
    async with request.app["busy"]:
        x = await request.app["lab"].incident(random.getrandbits(32), service, kind)
    # The model gets only the traces. The answer is added afterwards, for the page.
    result = await asyncio.to_thread(diagnose, x["before"], x["during"])
    return web.json_response(result | {"truth": {"service": service, "kind": kind, "distraction": x["distraction"]}})


async def page(_):
    return web.FileResponse(HERE / "index.html")


def application():
    app = web.Application()
    app.cleanup_ctx.append(lab_context)
    app.add_routes([web.get("/", page), web.get("/info", info), web.post("/incidents", incident)])
    return app


if __name__ == "__main__":
    web.run_app(application(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
