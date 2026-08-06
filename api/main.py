import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from simulator import (
    TICK_SECONDS,
    SimState,
    interrupt_truck,
    resumen_bucket,
    reroute_if_affected,
    simulation_loop_all,
)
from simulator import _push_aviso as push_aviso

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# ALLOWED_ORIGINS="*" (default) o lista separada por comas, ej:
# "http://localhost:5173,https://smartmine.vercel.app"
_allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*")
origins = ["*"] if _allowed_origins.strip() == "*" else [o.strip() for o in _allowed_origins.split(",")]

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


def _load_json(name):
    return json.load(open(BASE_DIR / "data" / name, encoding="utf-8"))


def make_default_session(modo="smartmine"):
    trucks = _load_json("trucks.json")
    shovels = _load_json("shovels.json")
    graph = _load_json("mine_graph.json")
    return SimState(trucks, shovels, graph, modo=modo)


def build_custom_session(payload, modo="smartmine"):
    """Traduce el JSON del constructor al formato interno de SimState."""
    graph = {
        "nodos": [{"id": n["id"], "x": n["x"], "y": n["y"]} for n in payload["nodes"]],
        "aristas": [],
        "entrada": payload["dump_node"],
    }
    for e in payload["edges"]:
        arista = {
            "from": e["from"],
            "to": e["to"],
            "distancia_km": e["distancia_km"],
            "bloqueado": e.get("bloqueado", False),
        }
        if e.get("cp"):
            arista["cp"] = e["cp"]
        graph["aristas"].append(dict(arista))
        # las rutas se recorren en ambos sentidos
        reversa = dict(arista)
        reversa["from"], reversa["to"] = e["to"], e["from"]
        graph["aristas"].append(reversa)

    shovels = [
        {
            "id": s["id"],
            "nodo": s["nodo_id"],
            "capacidad_cola": s.get("capacidad_cola", 3),
            "cola_actual": [],
            "enabled": True,
        }
        for s in payload["shovels"]
    ]

    trucks = []
    for i, t in enumerate(payload["trucks"], start=1):
        nodo = next(n for n in payload["nodes"] if n["id"] == t["nodo_inicial"])
        trucks.append(
            {
                "id": t.get("id") or f"T{i:02d}",
                "tipo": t.get("tipo", "CAT797"),
                "nodo_actual": t["nodo_inicial"],
                "estado": "idle",
                "pala_asignada": None,
                "path": [],
                "progreso_km": 0.0,
                "x": nodo["x"],
                "y": nodo["y"],
            }
        )

    return SimState(trucks, shovels, graph, source_payload=payload, modo=modo)


# Cada sesión "visible" (default/custom, modo="smartmine") corre en paralelo
# con una sesión "sombra" (modo="baseline", mismos datos iniciales), ambas
# avanzando al mismo tiempo en simulation_loop_all — así se puede comparar
# en vivo sin que el usuario tenga que elegir/alternar el modo manualmente.
SHADOW_SUFFIX = "__baseline"


def shadow_name(session: str) -> str:
    return f"{session}{SHADOW_SUFFIX}"


sessions: dict[str, SimState] = {
    "default": make_default_session("smartmine"),
    shadow_name("default"): make_default_session("baseline"),
}


def get_session(session: str) -> SimState:
    state = sessions.get(session)
    if state is None:
        raise HTTPException(status_code=404, detail=f"session '{session}' not found")
    return state


def get_shadow(session: str) -> SimState | None:
    return sessions.get(shadow_name(session))


def build_metrics(session: str, state: SimState) -> dict:
    """Métricas de la sesión visible + la comparación en vivo contra su
    sesión sombra (el modo que state.modo NO es)."""
    metricas = state.metricas
    shadow = get_shadow(session)
    if state.modo == "smartmine":
        smart_state, base_state = state, shadow
    else:
        smart_state, base_state = shadow, state
    metricas["comparacion"] = {
        "smartmine": resumen_bucket(smart_state.stats) if smart_state else None,
        "baseline": resumen_bucket(base_state.stats) if base_state else None,
    }
    return metricas


# Sockets suscritos a cada sesión, independientes del objeto SimState en sí
# (que puede reemplazarse por completo en /sim/reset o /custom/create).
ws_clients: dict[str, set[WebSocket]] = {}


async def broadcast_loop():
    while True:
        for session_name, clients in list(ws_clients.items()):
            if not clients:
                continue
            state = sessions.get(session_name)
            if state is None:
                continue
            payload = {
                "trucks": state.trucks,
                "shovels": state.shovels,
                "metricas": build_metrics(session_name, state),
                "graph": state.graph,
                "avisos": state.avisos,
            }
            dead = []
            for ws in list(clients):
                try:
                    await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                clients.discard(ws)
        await asyncio.sleep(TICK_SECONDS)


@app.websocket("/ws")
async def ws_session(websocket: WebSocket, session: str = "default"):
    await websocket.accept()
    ws_clients.setdefault(session, set()).add(websocket)
    try:
        while True:
            # el cliente no envía nada; solo usamos receive para detectar el cierre
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.get(session, set()).discard(websocket)


@app.on_event("startup")
async def startup():
    asyncio.create_task(simulation_loop_all(sessions))
    asyncio.create_task(broadcast_loop())


@app.get("/state")
def get_state(session: str = "default"):
    state = get_session(session)
    return {"trucks": state.trucks, "shovels": state.shovels}


@app.post("/speed/{multiplier}")
def set_speed(multiplier: float, session: str = "default"):
    state = get_session(session)
    state.speed_multiplier = multiplier
    shadow = get_shadow(session)
    if shadow is not None:
        shadow.speed_multiplier = multiplier
    return {"ok": True}


@app.post("/sim/speed/{multiplier}")
def set_speed_alias(multiplier: float, session: str = "default"):
    return set_speed(multiplier, session)


@app.get("/metrics")
def get_metrics(session: str = "default"):
    return build_metrics(session, get_session(session))


@app.post("/sim/start")
def sim_start(session: str = "default"):
    get_session(session).running = True
    shadow = get_shadow(session)
    if shadow is not None:
        shadow.running = True
    return {"ok": True}


@app.post("/sim/stop")
def sim_stop(session: str = "default"):
    get_session(session).running = False
    shadow = get_shadow(session)
    if shadow is not None:
        shadow.running = False
    return {"ok": True}


@app.post("/sim/reset")
def sim_reset(session: str = "default"):
    get_session(session)  # 404 si no existe
    if session == "default":
        sessions["default"] = make_default_session("smartmine")
        sessions[shadow_name("default")] = make_default_session("baseline")
    else:
        old = sessions[session]
        if old.source_payload is None:
            raise HTTPException(status_code=400, detail=f"session '{session}' has no source to reset from")
        sessions[session] = build_custom_session(old.source_payload, modo="smartmine")
        sessions[shadow_name(session)] = build_custom_session(old.source_payload, modo="baseline")
    return {"ok": True}


@app.get("/graph")
def get_graph(session: str = "default"):
    state = get_session(session)
    return state.graph


def _toggle_road_on_state(state: SimState, a: str, b: str) -> bool:
    """Aplica el bloqueo/desbloqueo de una arista sobre un estado dado.
    Retorna True si ahora está bloqueada."""
    now_blocked = False
    for e in state.graph["aristas"]:
        if (e["from"] == a and e["to"] == b) or (e["from"] == b and e["to"] == a):
            e["bloqueado"] = not e["bloqueado"]
            now_blocked = e["bloqueado"]
    for t in state.trucks:
        reroute_if_affected(t, state)
    return now_blocked


@app.post("/graph/road/toggle")
def toggle_road(body: dict, session: str = "default"):
    state = get_session(session)
    a, b = body["from"], body["to"]
    exists = any(
        (e["from"] == a and e["to"] == b) or (e["from"] == b and e["to"] == a) for e in state.graph["aristas"]
    )
    if not exists:
        raise HTTPException(status_code=404, detail=f"edge {a}-{b} not found")

    now_blocked = _toggle_road_on_state(state, a, b)
    push_aviso(state, f"Ruta {a} → {b} {'bloqueada' if now_blocked else 'reabierta'}.", tipo="bloqueo")

    shadow = get_shadow(session)
    if shadow is not None:
        _toggle_road_on_state(shadow, a, b)

    return {"ok": True}


def _toggle_shovel_on_state(state: SimState, shovel_id: str) -> bool | None:
    pala = next((s for s in state.shovels if s["id"] == shovel_id), None)
    if pala is None:
        return None
    pala["enabled"] = not pala.get("enabled", True)
    if not pala["enabled"]:
        for t in state.trucks:
            # los camiones que ya cargaron y van de vuelta al vertedero
            # (fase "vuelta") terminan su viaje con normalidad; solo se
            # interrumpen los que todavía iban hacia esta pala o cargando en ella.
            if t.get("pala_asignada") == shovel_id and t.get("_fase") != "vuelta":
                interrupt_truck(t, state)
        pala["cola_actual"] = []
    return pala["enabled"]


@app.post("/graph/shovel/{shovel_id}/toggle")
def toggle_shovel(shovel_id: str, session: str = "default"):
    state = get_session(session)
    enabled = _toggle_shovel_on_state(state, shovel_id)
    if enabled is None:
        raise HTTPException(status_code=404, detail=f"shovel {shovel_id} not found")

    push_aviso(state, f"Pala {shovel_id} {'habilitada de nuevo' if enabled else 'deshabilitada'}.", tipo="pala")

    shadow = get_shadow(session)
    if shadow is not None:
        _toggle_shovel_on_state(shadow, shovel_id)

    return {"ok": True, "enabled": enabled}


def _add_truck_to_state(state: SimState, tipo: str, nodo_id: str):
    nodo = next((n for n in state.graph["nodos"] if n["id"] == nodo_id), None)
    if nodo is None:
        return None
    existing_ids = {t["id"] for t in state.trucks}
    n = len(state.trucks) + 1
    new_id = f"T{n:02d}"
    while new_id in existing_ids:
        n += 1
        new_id = f"T{n:02d}"

    truck = {
        "id": new_id,
        "tipo": tipo,
        "nodo_actual": nodo_id,
        "estado": "idle",
        "pala_asignada": None,
        "path": [],
        "progreso_km": 0.0,
        "x": nodo["x"],
        "y": nodo["y"],
    }
    state.trucks.append(truck)
    return truck


@app.post("/trucks/add")
def add_truck(body: dict, session: str = "default"):
    state = get_session(session)
    nodo_id = body["nodo_inicial"]
    tipo = body.get("tipo", "CAT797")
    truck = _add_truck_to_state(state, tipo, nodo_id)
    if truck is None:
        raise HTTPException(status_code=404, detail=f"node {nodo_id} not found")

    shadow = get_shadow(session)
    if shadow is not None:
        _add_truck_to_state(shadow, tipo, nodo_id)

    return truck


def _remove_truck_from_state(state: SimState, truck_id: str) -> bool:
    truck = next((t for t in state.trucks if t["id"] == truck_id), None)
    if truck is None:
        return False
    state.trucks.remove(truck)
    state.release_lock(truck_id)
    for s in state.shovels:
        if truck_id in s["cola_actual"]:
            s["cola_actual"].remove(truck_id)
    return True


@app.post("/trucks/{truck_id}/remove")
def remove_truck(truck_id: str, session: str = "default"):
    state = get_session(session)
    removed = _remove_truck_from_state(state, truck_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"truck {truck_id} not found")

    push_aviso(state, f"Camión {truck_id} sufrió una avería mecánica y salió de servicio.", tipo="averia")

    shadow = get_shadow(session)
    if shadow is not None:
        _remove_truck_from_state(shadow, truck_id)

    return {"ok": True}


@app.post("/custom/create")
def custom_create(payload: dict):
    sessions["custom"] = build_custom_session(payload, modo="smartmine")
    sessions[shadow_name("custom")] = build_custom_session(payload, modo="baseline")
    return {"ok": True, "session": "custom"}
