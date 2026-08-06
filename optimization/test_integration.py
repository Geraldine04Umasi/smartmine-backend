"""
optimization/test_integration.py — Fase 5: prueba de integración end-to-end.

Usa el predict_cycle_time REAL de Persona A (no un mock) para generar predicciones
de todas las combinaciones camión-pala, se las pasa a assign_trucks(), y con el
resultado llama find_route() para cada camión asignado.

Correr con:
    pytest optimization/test_integration.py -v
"""
import json
from datetime import datetime
from pathlib import Path

import pytest

from ml.predictor import predict_batch
from optimization.assigner import assign_trucks
from optimization.pathfinding import find_route

DATA_DIR = Path(__file__).parent.parent / "data"


def cargar_datos():
    graph = json.loads((DATA_DIR / "mine_graph.json").read_text(encoding="utf-8"))
    trucks = json.loads((DATA_DIR / "trucks.json").read_text(encoding="utf-8"))
    shovels = json.loads((DATA_DIR / "shovels.json").read_text(encoding="utf-8"))
    return graph, trucks, shovels


def construir_predicciones(graph, trucks, shovels, hora_dia=None):
    """Para cada camión idle y cada pala, calcula features reales (distancia vía A*)
    y llama al predictor real de Persona A."""
    if hora_dia is None:
        hora_dia = datetime.now().hour

    pairs = []
    for t in trucks:
        if t["estado"] != "idle":
            continue
        for s in shovels:
            ruta = find_route(graph, t["nodo_actual"], s["nodo"])
            pairs.append({
                "truck_id": t["id"],
                "shovel_id": s["id"],
                "features": {
                    "distancia_km": ruta["distancia_km"],
                    "tipo_camion": t["tipo"],
                    "hora_dia": hora_dia,
                    "cola_pala_actual": len(s["cola_actual"]),
                },
            })
    return predict_batch(pairs)


@pytest.fixture(scope="module")
def datos():
    return cargar_datos()


@pytest.fixture(scope="module")
def idle_ids(datos):
    _, trucks, _ = datos
    return {t["id"] for t in trucks if t["estado"] == "idle"}


@pytest.fixture(scope="module")
def predictions(datos):
    graph, trucks, shovels = datos
    return construir_predicciones(graph, trucks, shovels)


@pytest.fixture(scope="module")
def asignaciones(datos, predictions):
    trucks, shovels = datos[1], datos[2]
    return assign_trucks(trucks, shovels, predictions)


def test_predicciones_cubren_todas_las_combinaciones_idle(datos, idle_ids, predictions):
    _, _, shovels = datos
    assert len(predictions) == len(idle_ids) * len(shovels)
    for truck_id in idle_ids:
        for s in shovels:
            assert (truck_id, s["id"]) in predictions
            assert isinstance(predictions[(truck_id, s["id"])], float)


def test_asignaciones_solo_incluyen_camiones_idle(idle_ids, asignaciones):
    assert set(asignaciones.keys()).issubset(idle_ids)


def test_asignaciones_respetan_capacidad_de_cola(datos, asignaciones):
    _, _, shovels = datos
    conteo = {}
    for shovel_id in asignaciones.values():
        conteo[shovel_id] = conteo.get(shovel_id, 0) + 1
    for s in shovels:
        disponible = s["capacidad_cola"] - len(s["cola_actual"])
        assert conteo.get(s["id"], 0) <= max(disponible, 0)


def test_rutas_calculadas_coinciden_con_origen_y_destino(datos, asignaciones):
    graph, trucks, shovels = datos
    nodo_por_id = {t["id"]: t["nodo_actual"] for t in trucks}
    nodo_pala = {s["id"]: s["nodo"] for s in shovels}

    for truck_id, shovel_id in asignaciones.items():
        ruta = find_route(graph, nodo_por_id[truck_id], nodo_pala[shovel_id])
        assert ruta["path"][0] == nodo_por_id[truck_id]
        assert ruta["path"][-1] == nodo_pala[shovel_id]
        assert ruta["distancia_km"] > 0
