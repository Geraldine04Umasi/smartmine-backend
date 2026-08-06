"""
ml/predictor.py — Persona A (Datos + Modelo ML)

Función que Persona C importa directamente en api/simulator.py:

    from ml.predictor import predict_cycle_time

Contrato acordado en el documento maestro:
    Predicción: { (truck_id, shovel_id): minutos }
"""

from pathlib import Path
import joblib
import pandas as pd

_MODEL_PATH = Path(__file__).parent / "model.pkl"
_ENCODER_PATH = Path(__file__).parent / "tipo_camion_encoder.pkl"

_model = None
_encoder = None


def _load_artifacts():
    """Carga perezosa: el modelo se lee del disco solo la primera vez que se usa."""
    global _model, _encoder
    if _model is None or _encoder is None:
        _model = joblib.load(_MODEL_PATH)
        _encoder = joblib.load(_ENCODER_PATH)
    return _model, _encoder


def predict_cycle_time(truck_id: str, shovel_id: str, features: dict) -> float:
    """
    Predice el tiempo de ciclo completo (minutos) para un camión asignado a una pala.

    Args:
        truck_id: id del camión (no se usa como feature, es solo trazabilidad)
        shovel_id: id de la pala (no se usa como feature, es solo trazabilidad)
        features: dict con:
            - distancia_km (float)
            - tipo_camion (str)      ej: "CAT797", "CAT785", "Komatsu930"
            - hora_dia (int 0-23)
            - cola_pala_actual (int)

    Returns:
        float: minutos estimados del ciclo completo.
    """
    model, encoder = _load_artifacts()

    tipo_camion = features["tipo_camion"]
    if tipo_camion in encoder.classes_:
        tipo_camion_enc = encoder.transform([tipo_camion])[0]
    else:
        # Tipo de camión no visto en entrenamiento -> fallback al más común (clase 0)
        tipo_camion_enc = 0

    X = pd.DataFrame([{
        "distancia_km": features["distancia_km"],
        "tipo_camion_enc": tipo_camion_enc,
        "hora_dia": features["hora_dia"],
        "cola_pala_actual": features["cola_pala_actual"],
    }])

    pred = model.predict(X)[0]
    return float(round(pred, 2))


def predict_batch(pairs: list[dict]) -> dict:
    """
    Helper opcional para que Persona B/C pidan varias predicciones de una vez
    (por ejemplo, todas las combinaciones camión-pala disponibles antes de optimizar).

    Args:
        pairs: lista de dicts, cada uno con:
            { "truck_id": str, "shovel_id": str, "features": dict }

    Returns:
        dict con formato { (truck_id, shovel_id): minutos }
    """
    result = {}
    for p in pairs:
        key = (p["truck_id"], p["shovel_id"])
        result[key] = predict_cycle_time(p["truck_id"], p["shovel_id"], p["features"])
    return result


# --- Mock temporal (por si Persona C necesita integrar ANTES de que el modelo esté listo) ---
def predict_cycle_time_mock(truck_id: str, shovel_id: str, features: dict) -> float:
    """Versión mock sin modelo, mismo tiempo/velocidad promedio. Úsala solo en el min 20."""
    distancia_km = features.get("distancia_km", 2.0)
    cola = features.get("cola_pala_actual", 0)
    return round((distancia_km / 30) * 60 * 2 + 6 + cola * 3.5, 2)