"""
optimization/demo.py — Fase 6: demo standalone de la parte de Persona B.

No depende de la API de Persona C. Corre el pipeline completo (predictor real ->
assign_trucks -> find_route) y lo imprime como tabla legible en consola, para
verificar visualmente que todo funciona antes de integrar con el resto del equipo.

Uso:
    python -m optimization.demo
"""
import json
from datetime import datetime
from pathlib import Path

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


def imprimir_tabla(filas, encabezados):
    anchos = [
        max(len(str(f[i])) for f in ([encabezados] + filas))
        for i in range(len(encabezados))
    ]
    linea = "  ".join(h.ljust(w) for h, w in zip(encabezados, anchos))
    print(linea)
    print("-" * len(linea))
    for f in filas:
        print("  ".join(str(v).ljust(w) for v, w in zip(f, anchos)))


def main():
    graph, trucks, shovels = cargar_datos()

    predictions = construir_predicciones(graph, trucks, shovels)
    asignaciones = assign_trucks(trucks, shovels, predictions)

    nodo_por_id = {t["id"]: t["nodo_actual"] for t in trucks}
    nodo_pala = {s["id"]: s["nodo"] for s in shovels}
    idle_ids = [t["id"] for t in trucks if t["estado"] == "idle"]

    filas = []
    for truck_id in idle_ids:
        shovel_id = asignaciones.get(truck_id, "-- sin asignar --")
        if shovel_id == "-- sin asignar --":
            filas.append([truck_id, shovel_id, "-", "-", "-"])
            continue
        ruta = find_route(graph, nodo_por_id[truck_id], nodo_pala[shovel_id])
        tiempo_pred = predictions[(truck_id, shovel_id)]
        filas.append([
            truck_id,
            shovel_id,
            f"{tiempo_pred} min",
            " -> ".join(ruta["path"]),
            f"{ruta['distancia_km']} km",
        ])

    print(f"SmartMine AI - Demo Persona B ({len(idle_ids)} camiones idle, "
          f"{len(shovels)} palas, hora_dia={datetime.now().hour})\n")
    imprimir_tabla(filas, ["Camion", "Pala asignada", "Tiempo predicho", "Ruta", "Distancia"])


if __name__ == "__main__":
    main()
