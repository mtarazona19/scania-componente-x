import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
os.environ['EVENT_DB'] = str(Path(tempfile.mkdtemp()) / 'eventos.sqlite')

from fastapi.testclient import TestClient  # noqa: E402
from api import app  # noqa: E402
from motor import verificar  # noqa: E402

cliente = TestClient(app)


def leer(nombre):
    return json.loads((RAIZ / 'ejemplos' / f'{nombre}.json').read_text(encoding='utf-8'))


def test_integridad():
    assert verificar() > 0


def test_health():
    assert cliente.get('/health').json()['estado'] == 'ok'


@pytest.mark.parametrize('nombre,alerta', [('valida_con_alerta', 1), ('valida_sin_alerta', 0)])
def test_entradas_validas(nombre, alerta):
    e = leer(nombre)
    r = cliente.post('/predict', json=e)
    assert r.status_code == 200
    assert r.json()['alerta'] == alerta == e['esperado']['alerta']
    assert r.json()['puntaje'] == pytest.approx(e['esperado']['puntaje'], abs=1e-6)


def test_faltan_lecturas():
    r = cliente.post('/predict', json=leer('invalida_faltan_lecturas'))
    assert r.status_code == 422 and '11 lecturas' in r.json()['detail']


def test_orden_de_variables():
    e = leer('valida_sin_alerta')
    e['variables'] = e['variables'][::-1]
    assert cliente.post('/predict', json=e).status_code == 422


def test_tiempo_desordenado():
    e = leer('valida_sin_alerta')
    e['time_step'] = e['time_step'][::-1]
    assert cliente.post('/predict', json=e).status_code == 422


def test_demasiados_faltantes():
    e = copy.deepcopy(leer('valida_sin_alerta'))
    e['lecturas'][0] = e['lecturas'][1] = e['lecturas'][2] = [None] * 105
    assert cliente.post('/predict', json=e).status_code == 422


@pytest.mark.parametrize('pagina', ['Portada', 'Resumen ejecutivo', 'Exploración del dataset', 'Comparación de modelos',
                                    'Diagnóstico por camión', 'Simulador', 'Costos y umbral', 'Interpretabilidad',
                                    'Monitoreo y deriva', 'Databricks y MLOps', 'API REST', 'Conclusiones'])
def test_paginas_del_dashboard(pagina):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RAIZ / 'streamlit_app.py'), default_timeout=60)
    at.session_state['seccion'] = pagina
    at.run()
    assert not at.exception
