import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.predictor import predict_cycle_time
from optimization.assigner import assign_trucks, assign_trucks_baseline
from optimization.pathfinding import find_route

TICK_SECONDS = 1.0
TRUCK_SPEED_KMH = 30
LOADING_TIME_SEC = 8
DUMPING_TIME_SEC = 5
HISTORIAL_MAX = 200


def nuevo_stats_bucket():
    """Acumuladores de métricas para un modo de asignación ('smartmine' o
    'baseline'), para poder comparar uno contra el otro."""
    return {
        "tiempos_espera": [],
        "tiempos_ciclo": [],
        "ciclos_completados": 0,
        "sec_trabajando": 0.0,
        "sec_esperando": 0.0,
    }


def resumen_bucket(bucket):
    if bucket["ciclos_completados"] == 0:
        return None
    espera_prom = sum(bucket["tiempos_espera"]) / len(bucket["tiempos_espera"]) if bucket["tiempos_espera"] else 0.0
    ciclo_prom = sum(bucket["tiempos_ciclo"]) / len(bucket["tiempos_ciclo"]) if bucket["tiempos_ciclo"] else 0.0
    total_sec = bucket["sec_trabajando"] + bucket["sec_esperando"]
    utilizacion = round(100 * bucket["sec_trabajando"] / total_sec, 1) if total_sec > 0 else 0.0
    return {
        "tiempo_espera_promedio": round(espera_prom, 2),
        "tiempo_ciclo_promedio": round(ciclo_prom, 2),
        "ciclos_completados": bucket["ciclos_completados"],
        "utilizacion_pct": utilizacion,
    }


class SimState:
    def __init__(self, trucks, shovels, graph, source_payload=None, modo="smartmine"):
        self.trucks = trucks
        self.shovels = shovels
        self.graph = graph
        self.dump_node = graph.get("entrada", graph["nodos"][0]["id"])
        self.speed_multiplier = 1.0
        self.sim_clock_sec = 0.0
        self.running = False
        # Estrategia de asignación fija para toda la vida de esta sesión:
        # "smartmine" (ML + OR-Tools) o "baseline" (pala más cercana, sin
        # optimización). Cada sesión "visible" (default/custom) corre en
        # paralelo con una sesión "sombra" en el otro modo (ver main.py),
        # ambas avanzando al mismo tiempo, para poder comparar en vivo.
        self.modo = modo
        self.stats = nuevo_stats_bucket()
        # Minutos acumulados que la IA estima haber ahorrado al elegir, para
        # cada camión, la pala con menor tiempo de ciclo predicho en vez de
        # la siguiente mejor alternativa disponible en ese momento.
        # Solo aplica al modo "smartmine".
        self.tiempo_ahorrado_min = 0.0
        # Payload original usado para reconstruir esta sesión en /sim/reset
        # (None para la sesión "default", que se recarga desde los JSON de data/)
        self.source_payload = source_payload
        # (from, to) -> truck_id que actualmente recorre esa arista dirigida,
        # para que dos camiones no viajen en la misma dirección de la misma ruta a la vez.
        self.edge_locks = {}
        # Registro de eventos legibles para el panel de "Avisos" del frontend
        # (por qué se asignó un camión a una pala, recálculos de ruta, etc.).
        self.avisos = []

    def node(self, node_id):
        return next(n for n in self.graph["nodos"] if n["id"] == node_id)

    def edge_distance(self, a, b):
        for e in self.graph["aristas"]:
            if e["from"] == a and e["to"] == b:
                return e["distancia_km"]
        return 1.0  # fallback

    def release_lock(self, truck_id):
        edge = next((e for e, owner in self.edge_locks.items() if owner == truck_id), None)
        if edge is not None:
            del self.edge_locks[edge]

    def shovel(self, shovel_id):
        return next(s for s in self.shovels if s["id"] == shovel_id)

    @property
    def metricas(self):
        resumen_actual = resumen_bucket(self.stats) or {
            "tiempo_espera_promedio": 0.0,
            "tiempo_ciclo_promedio": 0.0,
            "ciclos_completados": 0,
            "utilizacion_pct": 0.0,
        }
        return {
            "modo": self.modo,
            "tiempo_espera_promedio": resumen_actual["tiempo_espera_promedio"],
            "ciclos_completados": resumen_actual["ciclos_completados"],
            "tiempo_ciclo_promedio": resumen_actual["tiempo_ciclo_promedio"],
            "utilizacion_pct": resumen_actual["utilizacion_pct"],
            "camiones_activos": sum(1 for t in self.trucks if t["estado"] != "idle"),
            "tiempo_ahorrado_min": round(self.tiempo_ahorrado_min, 1),
        }


def _explicar_asignacion(state, truck, pala_id, features_por_par, predictions):
    """Arma un mensaje legible de por qué se envió `truck` a `pala_id`,
    comparándolo contra la siguiente mejor alternativa disponible.
    Retorna (texto, minutos_ahorrados) o None si faltan datos."""
    propia = features_por_par.get((truck["id"], pala_id))
    propio_ciclo = predictions.get((truck["id"], pala_id))
    if propia is None or propio_ciclo is None:
        return None

    alternativas = [
        predictions[(truck["id"], sid)]
        for (tid, sid) in predictions
        if tid == truck["id"] and sid != pala_id
    ]

    razones = []
    ahorro_min = 0.0
    if alternativas:
        mejor_alt = min(alternativas)
        diff_min = round((mejor_alt - propio_ciclo) / 60, 1)
        if diff_min > 0:
            ahorro_min = diff_min
            razones.append(f"reduce el ciclo estimado en {diff_min} min frente a la siguiente mejor opción")
        else:
            razones.append(f"tiempo de ciclo estimado: {round(propio_ciclo / 60, 1)} min")
    else:
        razones.append(f"tiempo de ciclo estimado: {round(propio_ciclo / 60, 1)} min")

    cola = propia["cola_pala_actual"]
    if cola == 0:
        razones.append("la pala tiene disponibilidad inmediata (sin cola)")
    else:
        razones.append(f"la pala tiene {cola} camión(es) en cola")

    razones.append(f"la distancia a recorrer es {round(propia['distancia_km'], 2)} km")

    texto = f"Camión {truck['id']} enviado a la pala {pala_id} porque " + "; ".join(razones) + "."
    return texto, ahorro_min


def assign_idle_trucks(state):
    idle_trucks = [t for t in state.trucks if t["estado"] == "idle"]
    if not idle_trucks:
        return

    shovels_disponibles = [s for s in state.shovels if s.get("enabled", True)]
    if not shovels_disponibles:
        return

    hora_dia = time.localtime().tm_hour
    predictions = {}
    features_por_par = {}
    for t in idle_trucks:
        for s in shovels_disponibles:
            ruta = find_route(state.graph, t["nodo_actual"], s["nodo"])
            features = {
                "distancia_km": ruta["distancia_km"],
                "tipo_camion": t["tipo"],
                "hora_dia": hora_dia,
                "cola_pala_actual": len(s["cola_actual"]),
            }
            features_por_par[(t["id"], s["id"])] = features
            predictions[(t["id"], s["id"])] = predict_cycle_time(t["id"], s["id"], features)

    if state.modo == "baseline":
        distancias = {par: f["distancia_km"] for par, f in features_por_par.items()}
        asignaciones = assign_trucks_baseline(idle_trucks, shovels_disponibles, distancias)
    else:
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

        if state.modo == "smartmine":
            explicacion = _explicar_asignacion(state, t, pala_id, features_por_par, predictions)
            if explicacion:
                texto, ahorro_min = explicacion
                state.tiempo_ahorrado_min += ahorro_min
                _push_aviso(state, texto, tipo="asignacion")
        else:
            distancia = round(features_por_par[(t["id"], pala_id)]["distancia_km"], 2)
            _push_aviso(
                state,
                f"Camión {t['id']} enviado a la pala {pala_id} (modo tradicional: pala más cercana, {distancia} km).",
                tipo="asignacion",
            )


def _push_historial(lista, valor):
    lista.append(valor)
    if len(lista) > HISTORIAL_MAX:
        del lista[0]


AVISOS_MAX = 30


def _push_aviso(state, texto, tipo="info"):
    state.avisos.append({"ts": round(state.sim_clock_sec, 1), "texto": texto, "tipo": tipo})
    if len(state.avisos) > AVISOS_MAX:
        del state.avisos[0]


def _locate_segment(path, progreso_km, state):
    """Ubica en qué arista (path[i] -> path[i+1]) cae progreso_km.
    Retorna (idx, acumulado, tramo_km) o (None, acumulado_total, None) si ya llegó al final."""
    acumulado = 0.0
    for i in range(len(path) - 1):
        tramo_km = state.edge_distance(path[i], path[i + 1])
        if acumulado + tramo_km >= progreso_km:
            return i, acumulado, tramo_km
        acumulado += tramo_km
    return None, acumulado, None


def _arrive(truck, state):
    """El camión llegó al final de su path actual: transiciona de fase."""
    destino = truck["path"][-1] if truck["path"] else truck["nodo_actual"]
    truck["nodo_actual"] = destino
    nodo = state.node(destino)
    truck["x"], truck["y"] = nodo["x"], nodo["y"]
    truck["progreso_km"] = 0.0
    # limpiar el path recorrido: si no, queda un path viejo con progreso_km=0,
    # lo que hace que el frontend renderice al camión de vuelta en path[0]
    # (el nodo de origen) mientras carga/descarga, como si "teletransportara".
    truck["path"] = []

    if truck.get("_fase", "ida") == "ida":
        truck["estado"] = "loading"
        truck["timer_restante"] = LOADING_TIME_SEC
        espera = state.sim_clock_sec - truck.get("_espera_inicio", state.sim_clock_sec)
        _push_historial(state.stats["tiempos_espera"], round(espera / 60, 3))
    else:
        truck["estado"] = "dumping"
        truck["timer_restante"] = DUMPING_TIME_SEC


def interrupt_truck(truck, state):
    """Detiene a un camión en plena ruta (p.ej. su pala fue deshabilitada) sin
    que su posición visual "salte": lo deja parado en el nodo de inicio de la
    arista que estaba cruzando, en vez de dejar nodo_actual desincronizado de x/y."""
    state.release_lock(truck["id"])
    path = truck.get("path") or []
    if truck["estado"] == "hauling" and len(path) >= 2:
        idx, _, _ = _locate_segment(path, truck.get("progreso_km", 0.0), state)
        nodo_id = path[idx] if idx is not None else path[-1]
        nodo = state.node(nodo_id)
        truck["nodo_actual"] = nodo_id
        truck["x"], truck["y"] = nodo["x"], nodo["y"]

    truck["estado"] = "idle"
    truck["pala_asignada"] = None
    truck["path"] = []
    truck["progreso_km"] = 0.0
    truck["_fase"] = None


def reroute_if_affected(truck, state):
    """Si el tramo restante de la ruta planificada de `truck` usa una arista
    que acaba de quedar bloqueada, recalcula la ruta en tiempo real desde el
    próximo nodo (el camión termina de cruzar la arista en la que ya está,
    si la estaba cruzando, y desde ahí sigue por el desvío)."""
    if truck["estado"] != "hauling":
        return
    path = truck.get("path") or []
    if len(path) < 2:
        return

    idx, _, _ = _locate_segment(path, truck.get("progreso_km", 0.0), state)
    if idx is None:
        return

    restante = path[idx + 1 :]
    if len(restante) < 2:
        return  # ya casi llega a este tramo, no queda nada que replanificar

    bloqueada = any(
        e["bloqueado"]
        for a, b in zip(restante, restante[1:])
        for e in state.graph["aristas"]
        if e["from"] == a and e["to"] == b
    )
    if not bloqueada:
        return

    destino = path[-1]
    siguiente_nodo = path[idx + 1]
    try:
        nueva_ruta = find_route(state.graph, siguiente_nodo, destino)
    except Exception:
        _push_aviso(
            state,
            f"Camión {truck['id']}: la ruta se bloqueó y no hay desvío disponible; continúa esperando.",
            tipo="alerta",
        )
        return

    truck["path"] = path[: idx + 2] + nueva_ruta["path"][1:]
    _push_aviso(state, f"Camión {truck['id']} recalculó su ruta en tiempo real por un camino bloqueado.", tipo="reroute")


def advance_truck(truck, state, dt_seconds):
    dt_sim = dt_seconds * state.speed_multiplier

    if truck["estado"] == "hauling":
        path = truck["path"]
        if len(path) < 2:
            state.release_lock(truck["id"])
            _arrive(truck, state)
            return

        # Con velocidades altas (5x/20x/etc.) un solo tick puede cruzar más de
        # una arista, así que avanzamos arista por arista, verificando/tomando
        # el candado de cada una en el camino (no solo el de la primera).
        #
        # EPS existe porque, en punto flotante, progreso puede terminar a una
        # distancia sub-ULP del límite de la arista (p.ej. 0.49999999999999994
        # en vez de 0.5). Cuando eso pasa, "idx" se avanza EXPLÍCITAMENTE
        # (idx += 1) en vez de volver a ubicar el segmento con
        # _locate_segment(path, progreso, ...): como esa función usa ">=", con
        # progreso apoyado justo en el límite siempre re-encuentra el MISMO
        # segmento anterior — un bucle sin salida, atrapado en un residuo de
        # ~1e-16, que nunca termina y cuelga el event loop sin excepción.
        # El límite de iteraciones del for es la red de seguridad final: un
        # camión no puede cruzar más aristas que las que tiene su path.
        EPS = 1e-9
        remaining_km = TRUCK_SPEED_KMH * (dt_sim / 3600)
        progreso = truck.get("progreso_km", 0.0)
        idx, acumulado, tramo_km = _locate_segment(path, progreso, state)

        def _avanzar_segmento():
            nonlocal idx, acumulado, tramo_km
            idx += 1
            if idx > len(path) - 2:
                idx = None
            else:
                acumulado = progreso
                tramo_km = state.edge_distance(path[idx], path[idx + 1])

        for _ in range(len(path) + 2):
            if idx is None:
                state.release_lock(truck["id"])
                truck["progreso_km"] = progreso
                _arrive(truck, state)
                return

            if remaining_km <= EPS:
                break

            edge = (path[idx], path[idx + 1])
            espacio_en_arista = (acumulado + tramo_km) - progreso

            if espacio_en_arista <= EPS:
                # ya está en el límite de esta arista (residuo de punto
                # flotante): saltar al siguiente segmento sin gastar
                # presupuesto de este tick.
                if state.edge_locks.get(edge) == truck["id"]:
                    del state.edge_locks[edge]
                progreso = acumulado + tramo_km
                _avanzar_segmento()
                continue

            owner = state.edge_locks.get(edge)
            if owner is not None and owner != truck["id"]:
                # otro camión ya recorre esta arista en la misma dirección: esperar aquí
                break
            state.edge_locks[edge] = truck["id"]

            avance = min(remaining_km, espacio_en_arista)
            progreso += avance
            remaining_km -= avance

            if avance >= espacio_en_arista - EPS:
                # cruzó por completo esta arista: soltarla y pasar a la próxima
                del state.edge_locks[edge]
                _avanzar_segmento()

        truck["progreso_km"] = progreso
        if idx is None:
            state.release_lock(truck["id"])
            _arrive(truck, state)
            return

        n1, n2 = state.node(path[idx]), state.node(path[idx + 1])
        frac = (progreso - acumulado) / tramo_km if tramo_km > 0 else 0.0
        truck["x"] = n1["x"] + (n2["x"] - n1["x"]) * frac
        truck["y"] = n1["y"] + (n2["y"] - n1["y"]) * frac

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
            bucket = state.stats
            _push_historial(bucket["tiempos_ciclo"], round(ciclo / 60, 3))
            bucket["ciclos_completados"] += 1

            truck["estado"] = "idle"
            truck["pala_asignada"] = None
            truck["path"] = []
            truck["_fase"] = None


def tick(state):
    assign_idle_trucks(state)
    for truck in state.trucks:
        advance_truck(truck, state, TICK_SECONDS)

    dt_sim = TICK_SECONDS * state.speed_multiplier
    bucket = state.stats
    for truck in state.trucks:
        if truck["estado"] == "idle":
            bucket["sec_esperando"] += dt_sim
        else:
            bucket["sec_trabajando"] += dt_sim

    state.sim_clock_sec += dt_sim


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
