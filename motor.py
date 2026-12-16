"""Inferencia del Componente X: mismo preprocesamiento que en entrenamiento, sin reajustar nada."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
A = RAIZ / 'artefactos'
W = 10            # diferencias por ventana
N_LECTURAS = 11   # lecturas crudas necesarias para obtener 10 diferencias
RECORTE = 10.0    # límite, en desviaciones estándar, para valores extremos


def normalizar(dif, imputador, escalador, columnas):
    """Imputa con la mediana de train, escala y recorta. dif: (filas, variables)."""
    z = escalador.transform(imputador.transform(pd.DataFrame(dif, columns=columnas)))
    return np.clip(z, -RECORTE, RECORTE).astype('float32')


def resumir(v):
    """(ventanas, 10, variables) -> último valor, media y pendiente por variable."""
    t = np.arange(v.shape[1], dtype='float32')
    t -= t.mean()
    return np.concatenate([v[:, -1], v.mean(1), np.einsum('ntd,t->nd', v, t) / (t @ t)], axis=1).astype('float32')


def log_nivel(lecturas, time_step):
    """Nivel acumulado de cada variable en escala logarítmica, más el tiempo de uso."""
    x = np.asarray(lecturas, dtype='float32')
    return np.column_stack([np.sign(x) * np.log1p(np.abs(x)), np.asarray(time_step, dtype='float32')]).astype('float32')


def verificar():
    """Compara cada artefacto con su huella SHA-256."""
    manifest = json.loads((A / 'manifest.json').read_text(encoding='utf-8'))
    for nombre, esperado in manifest.items():
        if hashlib.sha256((A / nombre).read_bytes()).hexdigest() != esperado:
            raise ValueError(f'Artefacto alterado: {nombre}')
    return len(manifest)


class Motor:
    def __init__(self):
        verificar()
        self.c = json.loads((A / 'contrato.json').read_text(encoding='utf-8'))
        p = joblib.load(A / 'preprocesador.joblib')
        self.imputador, self.escalador, self.codificador = p['imputador'], p['escalador'], p['codificador']
        self.imputador_n, self.escalador_n = p['imputador_nivel'], p['escalador_nivel']
        self.modelo = joblib.load(A / 'modelo.joblib')

    def validar(self, e):
        """Devuelve (time_step, lecturas, especificaciones) o lanza ValueError con un mensaje claro."""
        c = self.c
        if not isinstance(e, dict):
            raise ValueError('La entrada debe ser un objeto JSON.')
        if e.get('variables') != c['variables']:
            raise ValueError('Los nombres u orden de las 105 variables no coinciden con el contrato.')
        try:
            t = np.asarray(e['time_step'], dtype=float)
            x = np.asarray(e['lecturas'], dtype=float)     # null -> NaN
        except (KeyError, TypeError, ValueError):
            raise ValueError('time_step y lecturas deben ser numéricos.')
        if x.shape != (N_LECTURAS, len(c['variables'])) or t.shape != (N_LECTURAS,):
            raise ValueError(f'Se requieren {N_LECTURAS} lecturas de {len(c["variables"])} variables.')
        if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError('time_step debe ser creciente y sin faltantes.')
        if np.isinf(x).any():
            raise ValueError('Hay valores infinitos.')
        if np.isnan(x).mean() > c['max_faltantes']:
            raise ValueError(f'Más de {c["max_faltantes"]:.0%} de valores faltantes.')
        s = e.get('especificaciones')
        if not isinstance(s, dict) or set(s) != set(c['especificaciones']) or not all(isinstance(v, str) for v in s.values()):
            raise ValueError('Faltan especificaciones del camión (Spec_0 a Spec_7).')
        return t, x, s

    def caracteristicas(self, e):
        t, x, s = self.validar(e)
        dif = np.column_stack([np.diff(x.astype('float32'), axis=0), np.diff(t).astype('float32')])
        z = normalizar(dif, self.imputador, self.escalador, self.c['variables'] + ['dt'])
        esp = self.codificador.transform(pd.DataFrame([s])[self.c['especificaciones']]).astype('float32')
        niv = normalizar(log_nivel(x[-1:], t[-1:]), self.imputador_n, self.escalador_n, self.c['variables'] + ['dt'])
        return np.concatenate([resumir(z[None]), esp, niv], axis=1)

    def predecir(self, e):
        p = float(self.modelo.predict_proba(self.caracteristicas(e))[0, 1])
        return {'puntaje': p, 'alerta': int(p >= self.c['umbral'])}
