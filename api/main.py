import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from simulator import SimState, simulation_loop

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# ALLOWED_ORIGINS="*" (default) o lista separada por comas, ej:
# "http://localhost:5173,https://smartmine.vercel.app"
_allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*")
origins = ["*"] if _allowed_origins.strip() == "*" else [o.strip() for o in _allowed_origins.split(",")]

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

trucks = json.load(open(BASE_DIR / "data" / "trucks.json", encoding="utf-8"))
shovels = json.load(open(BASE_DIR / "data" / "shovels.json", encoding="utf-8"))
graph = json.load(open(BASE_DIR / "data" / "mine_graph.json", encoding="utf-8"))
state = SimState(trucks, shovels, graph)


@app.on_event("startup")
async def startup():
    asyncio.create_task(simulation_loop(state))


@app.get("/state")
def get_state():
    return {"trucks": state.trucks, "shovels": state.shovels}


@app.post("/speed/{multiplier}")
def set_speed(multiplier: float):
    state.speed_multiplier = multiplier
    return {"ok": True}


@app.get("/metrics")
def get_metrics():
    return state.metricas
