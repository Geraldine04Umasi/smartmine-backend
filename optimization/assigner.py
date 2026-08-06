"""
optimization/assigner.py — Persona B (Optimización)

Función que Persona C importa directamente en api/simulator.py:

    from optimization.assigner import assign_trucks

Contrato acordado en el documento maestro:
    Asignación: { truck_id: shovel_id }
"""
from ortools.linear_solver import pywraplp


def assign_trucks(trucks: list, shovels: list, predictions: dict) -> dict:
    """Problema de asignación lineal: minimiza tiempo de ciclo predicho total
    + penalización por cola existente, respetando la capacidad de cola de cada pala.

    Permite holgura: si no hay capacidad suficiente para todos los camiones idle,
    algunos quedan sin asignar en este tick en vez de que el solver falle.

    Retorna { truck_id: shovel_id }.
    """
    idle_trucks = [t for t in trucks if t["estado"] == "idle"]
    if not idle_trucks or not shovels:
        return {}

    solver = pywraplp.Solver.CreateSolver("SCIP")

    PENALIZACION_SIN_ASIGNAR = 100_000  # mucho peor que cualquier tiempo de ciclo real

    x = {}  # x[i,j] = 1 si camión i va a pala j
    sin_asignar = {}  # sin_asignar[i] = 1 si el camión i queda sin asignar este tick
    for t in idle_trucks:
        for s in shovels:
            x[t["id"], s["id"]] = solver.BoolVar(f"x_{t['id']}_{s['id']}")
        sin_asignar[t["id"]] = solver.BoolVar(f"sin_asignar_{t['id']}")

    # cada camión se asigna a exactamente una pala, o queda explícitamente sin asignar
    # (holgura: evita que el solver falle si no hay capacidad para todos)
    for t in idle_trucks:
        solver.Add(sum(x[t["id"], s["id"]] for s in shovels) + sin_asignar[t["id"]] == 1)

    # no exceder capacidad de cola disponible de cada pala
    for s in shovels:
        capacidad_disponible = s["capacidad_cola"] - len(s["cola_actual"])
        solver.Add(
            sum(x[t["id"], s["id"]] for t in idle_trucks) <= max(capacidad_disponible, 0)
        )

    # minimizar tiempo total predicho + penalización por cola existente,
    # castigando fuertemente dejar camiones sin asignar
    costo = solver.Sum(
        x[t["id"], s["id"]] * (predictions.get((t["id"], s["id"]), 999) + len(s["cola_actual"]) * 2)
        for t in idle_trucks
        for s in shovels
    ) + solver.Sum(
        sin_asignar[t["id"]] * PENALIZACION_SIN_ASIGNAR for t in idle_trucks
    )
    solver.Minimize(costo)
    solver.Solve()

    asignaciones = {}
    for t in idle_trucks:
        for s in shovels:
            if x[t["id"], s["id"]].solution_value() > 0.5:
                asignaciones[t["id"]] = s["id"]
    return asignaciones


def assign_trucks_baseline(trucks: list, shovels: list, distancias: dict) -> dict:
    """Estrategia tradicional (sin ML ni optimización global), para usar como
    punto de comparación (baseline) frente a assign_trucks: cada camión idle
    se manda, uno por uno en el orden en que llegan, a la pala disponible más
    cercana en distancia de ruta — sin predecir tiempos de ciclo ni considerar
    el impacto de esa decisión en los demás camiones.

    Retorna { truck_id: shovel_id }.
    """
    idle_trucks = [t for t in trucks if t["estado"] == "idle"]
    if not idle_trucks or not shovels:
        return {}

    ocupacion = {s["id"]: len(s["cola_actual"]) for s in shovels}
    asignaciones = {}
    for t in idle_trucks:
        con_espacio = [s for s in shovels if ocupacion[s["id"]] < s["capacidad_cola"]]
        candidatas = con_espacio or shovels
        mejor = min(candidatas, key=lambda s: distancias.get((t["id"], s["id"]), float("inf")))
        asignaciones[t["id"]] = mejor["id"]
        ocupacion[mejor["id"]] += 1
    return asignaciones
