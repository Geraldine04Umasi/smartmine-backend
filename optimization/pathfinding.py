"""
optimization/pathfinding.py — Persona B (Rutas)

Función que Persona C importa directamente en api/simulator.py:

    from optimization.pathfinding import find_route

Contrato acordado en el documento maestro:
    Ruta: { "path": [...], "distancia_km": float }
"""
import networkx as nx


def build_graph(graph_data: dict) -> nx.DiGraph:
    """Arma un grafo dirigido de NetworkX a partir del formato del contrato,
    omitiendo las aristas marcadas como bloqueadas."""
    G = nx.DiGraph()
    for n in graph_data["nodos"]:
        G.add_node(n["id"], x=n["x"], y=n["y"])
    for e in graph_data["aristas"]:
        if not e["bloqueado"]:
            G.add_edge(e["from"], e["to"], weight=e["distancia_km"])
    return G


def _heuristic(G: nx.DiGraph, a: str, b: str) -> float:
    """Distancia euclidiana entre nodos — admisible para A* en este grafo."""
    ax, ay = G.nodes[a]["x"], G.nodes[a]["y"]
    bx, by = G.nodes[b]["x"], G.nodes[b]["y"]
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def find_route(graph: dict, start_node: str, end_node: str) -> dict:
    """A* real con NetworkX. Retorna { path: [...], distancia_km: float }."""
    G = build_graph(graph)
    path = nx.astar_path(
        G, start_node, end_node,
        heuristic=lambda a, b: _heuristic(G, a, b),
        weight="weight",
    )
    distancia_km = nx.path_weight(G, path, weight="weight")
    return {"path": path, "distancia_km": distancia_km}
