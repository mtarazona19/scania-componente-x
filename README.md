# SCANIA Componente X: mantenimiento predictivo

Dashboard, API y modelos para anticipar si un camión necesitará reparar el Componente X en los próximos 24 time_steps. Proyecto integrador de Ingeniería de Sistemas Inteligentes, Maestría en Inteligencia Artificial, Universidad Continental.

**Equipo:** Kevin Joseph Ramos Chumpitaz, Gabriela Rojas Mallqui, Miguel Angel Tarazona Odar
**Docente:** Joe Jesus Figueroa Vilcarromero

## Ejecutar en una PC

Requiere Python 3.11 (probado con 3.11.9 y 3.12). En PowerShell, desde esta carpeta:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

El dashboard abre en http://localhost:8501. Para iniciar la API, en otra terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

La documentación de la API queda en http://127.0.0.1:8000/docs.

## Contenido

| Ruta | Qué contiene |
|---|---|
| `streamlit_app.py` | Dashboard |
| `motor.py` | Validación de la entrada, preprocesamiento e inferencia |
| `api.py` | `GET /health`, `GET /model` y `POST /predict` |
| `artefactos/` | Modelo elegido, los cuatro modelos, preprocesador, contrato y huellas SHA-256 |
| `datos/` | Resultados y muestra de 120 camiones que usa el dashboard |
| `ejemplos/` | Dos entradas válidas y una inválida |
| `entrenamiento/` | Código de entrenamiento y evaluación |
| `pruebas/` | Pruebas automáticas |

## Reproducir el entrenamiento

Descarga los CSV de train y de test desde el [catálogo oficial](https://researchdata.se/en/catalogue/dataset/2024-34). `TRABAJO` es una carpeta vacía para archivos intermedios.

```powershell
python entrenamiento/entrenar.py CARPETA_TRAIN TRABAJO
python entrenamiento/evaluar.py TRABAJO CARPETA_TEST CARPETA_TRAIN
```

## Método

- Los camiones se separan completos en entrenamiento, validación y prueba (60/20/20).
- El preprocesamiento se ajusta solo con entrenamiento.
- El modelo se elige por AP en validación, y el umbral por el menor costo en validación.
- La prueba se evalúa una sola vez, con el modelo ya elegido.

## Límites

El puntaje ordena camiones por riesgo, pero no es una probabilidad calibrada. Hay muchas falsas alarmas. Es una demostración académica con datos históricos y no debe usarse para ordenar la parada de un vehículo.

## Datos

SCANIA Component X Dataset, versión 3, DOI [10.5878/bnh5-ka77](https://doi.org/10.5878/bnh5-ka77), licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Este repositorio incluye una muestra y resultados transformados por el equipo.

## Uso de IA

Claude (Anthropic) apoyó la búsqueda del dataset, la programación y la redacción. Las métricas provienen de ejecuciones reales con los datos originales.
