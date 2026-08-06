import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.predictor import predict_cycle_time
from optimization.assigner import assign_trucks
from optimization.pathfinding import find_route

TICK_SECONDS = 1.0
TRUCK_SPEED_KMH = 30
LOADING_TIME_SEC = 8
DUMPING_TIME_SEC = 5
HISTORIAL_MAX = 200


class SimState:
    def __init__(self, trucks, shovels, graph, source_payload=None):
        self.trucks = trucks
        self.shovels = shovels
        self.graph = graph
        self.dump_node = graph.get("entrada", graph["nodos"][0]["id"])
        self.speed_multiplier = 1.0
        self.ciclos_completados = 0
        self.tiempos_espera = []
        self.tiempos_ciclo = []
        self.sim_clock_sec = 0.0
        self.running = False
        # Payload original usado para reconstruir esta sesión en /sim/reset
        # (None para la sesión "default", que se recarga desde los JSON de data/)
        self.source_payload = source_payload

    def node(self, node_id):
        return next(n for n in self.graph["nodos"] if n["id"] == node_id)

    def edge_distance(self, a, b):
        for e in self.graph["aristas"]:
            if e["from"] == a and e["to"] == b:
                return e["distancia_km"]
        return 1.0  # fallback

    def shovel(self, shovel_id):
        return next(s for s in self.shovels if s["id"] == shovel_id)

    @property
    def metricas(self):
        espera_prom = sum(self.tiempos_espera) / len(self.tiempos_espera) if self.tiempos_espera else 0.0
        ciclo_prom = sum(self.tiempos_ciclo) / len(self.tiempos_ciclo) if self.tiempos_ciclo else 0.0
        return {
            "tiempo_espera_promedio": round(espera_prom, 2),
            "ciclos_completados": self.ciclos_completados,
            "tiempo_ciclo_promedio": round(ciclo_prom, 2),
            "camiones_activos": sum(1 for t in self.trucks if t["estado"] != "idle"),
        }


def assign_idle_trucks(state):
    idle_trucks = [t for t in state.trucks if t["estado"] == "idle"]
    if not idle_trucks:
        return

    shovels_disponibles = [s for s in state.shovels if s.get("enabled", True)]
    if not shovels_disponibles:
        return

    hora_dia = time.localtime().tm_hour
    predictions = {}
    for t in idle_trucks:
        for s in shovels_disponibles:
            ruta = find_route(state.graph, t["nodo_actual"], s["nodo"])
            features = {
                "distancia_km": ruta["distancia_km"],
                "tipo_camion": t["tipo"],
                "hora_dia": hora_dia,
                "cola_pala_actual": len(s["cola_actual"]),
            }
            predictions[(t["id"], s["id"])] = predict_cycle_time(t["id"], s["id"], features)

    asignaciones = assign_trucks(idle_trucks, shovels_disponibles, predictions)

    for t in idle_trucks:
        pala_id = asignaciones.get(t["id"])
        if not pala_id:
            continue
        pala = state.shovel(pala_id)
        ruta = find_route(state.graph, t["nodo_actual"], pala["nodo"])

        t["pala_asignada"] = pala_id
        t["path"] = ruta["path"]
        t["progreso_km"] = 0.0
        t["estado"] = "hauling"
        t["_fase"] = "ida"
        t["_ciclo_inicio"] = state.sim_clock_sec
        t["_espera_inicio"] = state.sim_clock_sec
        pala["cola_actual"].append(t["id"])


def _push_historial(lista, valor):
    lista.append(valor)
    if len(lista) > HISTORIAL_MAX:
        del lista[0]


def advance_truck(truck, state, dt_seconds):
    dt_sim = dt_seconds * state.speed_multiplier

    if truck["estado"] == "hauling":
        dt_km = TRUCK_SPEED_KMH * (dt_sim / 3600)
        truck["progreso_km"] = truck.get("progreso_km", 0) + dt_km

        acumulado = 0.0
        path = truck["path"]
        for i in range(len(path) - 1):
            tramo_km = state.edge_distance(path[i], path[i + 1])
            if acumulado + tramo_km >= truck["progreso_km"]:
                n1, n2 = state.node(path[i]), state.node(path[i + 1])
                frac = (truck["progreso_km"] - acumulado) / tramo_km if tramo_km > 0 else 1.0
                truck["x"] = n1["x"] + (n2["x"] - n1["x"]) * frac
                truck["y"] = n1["y"] + (n2["y"] - n1["y"]) * frac
                return
            acumulado += tramo_km

        # llegó al final del path
        destino = path[-1]
        truck["nodo_actual"] = destino
        nodo = state.node(destino)
        truck["x"], truck["y"] = nodo["x"], nodo["y"]
        truck["progreso_km"] = 0.0

        if truck.get("_fase", "ida") == "ida":
            truck["estado"] = "loading"
            truck["timer_restante"] = LOADING_TIME_SEC
            espera = state.sim_clock_sec - truck.get("_espera_inicio", state.sim_clock_sec)
            _push_historial(state.tiempos_espera, round(espera / 60, 3))
        else:
            truck["estado"] = "dumping"
            truck["timer_restante"] = DUMPING_TIME_SEC

    elif truck["estado"] == "loading":
        truck["timer_restante"] = truck.get("timer_restante", LOADING_TIME_SEC) - dt_sim
        if truck["timer_restante"] <= 0:
            pala = state.shovel(truck["pala_asignada"])
            if truck["id"] in pala["cola_actual"]:
                pala["cola_actual"].remove(truck["id"])

            ruta = find_route(state.graph, truck["nodo_actual"], state.dump_node)
            truck["path"] = ruta["path"]
            truck["progreso_km"] = 0.0
            truck["estado"] = "hauling"
            truck["_fase"] = "vuelta"

    elif truck["estado"] == "dumping":
        truck["timer_restante"] = truck.get("timer_restante", DUMPING_TIME_SEC) - dt_sim
        if truck["timer_restante"] <= 0:
            ciclo = state.sim_clock_sec - truck.get("_ciclo_inicio", state.sim_clock_sec)
            _push_historial(state.tiempos_ciclo, round(ciclo / 60, 3))
            state.ciclos_completados += 1

            truck["estado"] = "idle"
            truck["pala_asignada"] = None
            truck["path"] = []
            truck["_fase"] = None


def tick(state):
    assign_idle_trucks(state)
    for truck in state.trucks:
        advance_truck(truck, state, TICK_SECONDS)
    state.sim_clock_sec += TICK_SECONDS * state.speed_multiplier


async def simulation_loop(state):
    while True:
        if state.running:
            tick(state)
        await asyncio.sleep(TICK_SECONDS)


async def simulation_loop_all(sessions):
    while True:
        for state in list(sessions.values()):
            if state.running:
                tick(state)
        await asyncio.sleep(TICK_SECONDS)
