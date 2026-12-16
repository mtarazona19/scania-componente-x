"""Servicio de inferencia. Ejecutar: python -m uvicorn api:app --host 127.0.0.1 --port 8000"""
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from motor import Motor

app = FastAPI(title='SCANIA Componente X · mantenimiento predictivo', version='1.0')
motor = Motor()
DB = os.getenv('EVENT_DB', 'eventos.sqlite')


class Entrada(BaseModel):
    variables: list[str]
    time_step: list[float]
    lecturas: list[list[float | None]]
    especificaciones: dict[str, str]
    vehicle_id: int | None = None


def registrar(id_, estado, ms, puntaje=None, alerta=None):
    with sqlite3.connect(DB) as db:
        db.execute('CREATE TABLE IF NOT EXISTS eventos (id TEXT PRIMARY KEY, fecha TEXT, version INTEGER, '
                   'estado TEXT, latencia_ms REAL, puntaje REAL, alerta INTEGER)')
        db.execute('INSERT INTO eventos VALUES (?,?,?,?,?,?,?)',
                   (id_, datetime.now(timezone.utc).isoformat(), motor.c['version'], estado, ms, puntaje, alerta))


@app.get('/health')
def health():
    return {'estado': 'ok', 'modelo': motor.c['modelo'], 'version': motor.c['version']}


@app.get('/model')
def model():
    return motor.c


@app.exception_handler(RequestValidationError)
async def formato_invalido(request: Request, exc: RequestValidationError):
    registrar(str(uuid.uuid4()), 'entrada_invalida', 0)
    return JSONResponse(status_code=422, content={'detail': 'Formato de entrada inválido'})


@app.post('/predict')
def predict(e: Entrada):
    inicio, id_ = time.perf_counter(), str(uuid.uuid4())
    try:
        r = motor.predecir(e.model_dump())
    except ValueError as exc:
        registrar(id_, 'entrada_invalida', 1000 * (time.perf_counter() - inicio))
        raise HTTPException(422, detail=str(exc))
    ms = 1000 * (time.perf_counter() - inicio)
    registrar(id_, 'ok', ms, r['puntaje'], r['alerta'])
    return {**r, 'umbral': motor.c['umbral'], 'id': id_, 'version': motor.c['version'], 'latencia_ms': ms}
