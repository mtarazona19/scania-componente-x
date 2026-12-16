"""SCANIA Componente X · dashboard del proyecto integrador.

Todas las cifras se leen de datos/ y artefactos/; esta app no entrena ni modifica el modelo.
"""
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from motor import N_LECTURAS, RAIZ, Motor

D, E = RAIZ / 'datos', RAIZ / 'ejemplos'
AZUL, NARANJA, VERDE, VIOLETA = '#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7'
TINTA, GRIS, LINEA, ROJO = '#16273a', '#5b6b7c', '#dfe5ec', '#c93536'
NOMBRES = {'LogisticRegression': 'Regresión logística', 'HistGradientBoosting': 'HistGradientBoosting',
           'CNN1D': 'CNN 1D', 'LSTM': 'LSTM'}
COLOR = {'LogisticRegression': AZUL, 'HistGradientBoosting': NARANJA, 'CNN1D': VERDE, 'LSTM': VIOLETA}
EJECUTIVA = ['Portada', 'Resumen ejecutivo', 'Costos y umbral', 'Conclusiones']
TECNICA = ['Portada', 'Resumen ejecutivo', 'Exploración del dataset', 'Comparación de modelos', 'Diagnóstico por camión',
           'Simulador', 'Costos y umbral', 'Interpretabilidad', 'Monitoreo y deriva', 'Databricks y MLOps', 'API REST',
           'Conclusiones']
SUSTENTACION = ['Portada', 'Exploración del dataset', 'Comparación de modelos', 'Diagnóstico por camión',
                'Costos y umbral', 'Interpretabilidad', 'Monitoreo y deriva', 'Conclusiones']
VISTAS = {'Vista técnica': TECNICA, 'Vista ejecutiva': EJECUTIVA, 'Vista sustentación': SUSTENTACION}

st.set_page_config(page_title='SCANIA Componente X', page_icon='🚚', layout='wide')
st.markdown("""<style>
[data-testid="stSidebar"]{background:#10303a}
[data-testid="stSidebar"] *{color:#e8f0f2}
[data-testid="stSidebar"] hr{border-color:#2d525e}
.block-container{padding-top:3.2rem;max-width:1240px}
.portada{background:#10303a;color:#fff;border-radius:12px;padding:34px 38px;margin-bottom:20px}
.portada .sup{color:#9fd0c9;font-weight:600;font-size:.92rem}
.portada h1{color:#fff;font-size:2.15rem;line-height:1.2;margin:.5rem 0 .7rem;padding:0}
.portada p{color:#dbe8ea;margin:.25rem 0}
.ficha{background:#fff;border:1px solid #dfe5ec;border-radius:10px;padding:16px 18px;min-height:124px;margin-bottom:12px}
.ficha .r{color:#5b6b7c;font-size:.88rem}
.ficha .v{color:#16273a;font-size:1.65rem;font-weight:700;line-height:1.3}
.ficha .d{color:#5b6b7c;font-size:.83rem}
</style>""", unsafe_allow_html=True)


# ---------- utilidades
def miles(x):
    return f'{x:,.0f}'.replace(',', '\u00a0')


def num(x, d=3):
    return f'{x:.{d}f}'.replace('.', ',')


def pct(x, d=1):
    return f'{100 * x:.{d}f} %'.replace('.', ',')


def fichas(items):
    for col, (r, v, d) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="ficha"><div class="r">{r}</div><div class="v">{v}</div><div class="d">{d}</div></div>',
                     unsafe_allow_html=True)


def grafica(fig, x='', y='', alto=360, leyenda=True, clave=None):
    fig.update_layout(height=alto, margin=dict(l=10, r=20, t=44, b=10), paper_bgcolor='#fff', plot_bgcolor='#fff',
                      font=dict(color=TINTA, size=13), showlegend=leyenda, separators=', ',
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), bargap=.3)
    fig.update_xaxes(title=x, gridcolor=LINEA, zeroline=False, automargin=True)
    fig.update_yaxes(title=y, gridcolor=LINEA, zeroline=False, automargin=True)
    st.plotly_chart(fig, use_container_width=True, config={'displaylogo': False}, key=clave)


@st.cache_resource
def motor():
    m = Motor()
    m.predecir(json.loads((E / 'valida_sin_alerta.json').read_text(encoding='utf-8')))  # evita que el primer cálculo salga lento
    return m


@st.cache_data
def csv(nombre):
    return pd.read_csv(D / f'{nombre}.csv')


@st.cache_data
def parquet(nombre):
    return pd.read_parquet(D / f'{nombre}.parquet')


@st.cache_data
def ejemplo(nombre):
    return json.loads((E / f'{nombre}.json').read_text(encoding='utf-8'))


M = motor()
C = M.c
U, VARS, ESPEC = C['umbral'], C['variables'], C['especificaciones']
RES = json.loads((D / 'resultados.json').read_text(encoding='utf-8'))
COMP = csv('comparacion_modelos').sort_values('AP', ascending=False)
GANADOR = NOMBRES[C['modelo']]


def entrada(v, t):
    """Últimas 11 lecturas crudas del camión hasta time_step = t."""
    f = parquet('flota_lecturas')
    w = f[(f.vehicle_id == v) & (f.time_step <= t + .05)].tail(N_LECTURAS)
    esp = csv('flota_camiones').set_index('vehicle_id').loc[v, ESPEC].to_dict()
    return dict(vehicle_id=int(v), variables=VARS, time_step=w.time_step.round(1).tolist(),
                lecturas=w[VARS].to_numpy(dtype=float).tolist(), especificaciones=esp)


def estado(p):
    return '🔴 Alerta' if p >= U else '🟢 Sin alerta'


def hipotesis():
    ap = COMP.set_index('modelo').AP
    dl = COMP[COMP.familia == 'DL'].iloc[0]
    d1 = dl.AP - ap['LogisticRegression']
    t = csv('h2_especificaciones').pivot(index='semilla', columns='especificaciones', values='AP_val')
    d2 = t[True] - t[False]
    r = csv('robustez').set_index('escenario').AP
    return dl, d1, d2, r


# ---------- secciones
def portada():
    st.markdown(f"""<div class="portada"><div class="sup">Universidad Continental · Maestría en Inteligencia Artificial ·
    Ingeniería de Sistemas Inteligentes</div>
    <h1>Anticipación de fallas del Componente X en camiones Scania</h1>
    <p>Sistema que prioriza qué camiones revisar, a partir de sus lecturas operacionales, antes de una reparación
    en los próximos {C['horizonte']} time_steps.</p><br>
    <p><b>Equipo:</b> Kevin Joseph Ramos Chumpitaz · Gabriela Rojas Mallqui · Miguel Angel Tarazona Odar</p>
    <p><b>Docente:</b> Joe Jesus Figueroa Vilcarromero</p>
    <p><b>Dataset:</b> SCANIA Component X, datos reales de flota (CC BY 4.0)</p></div>""", unsafe_allow_html=True)
    fichas([('Lecturas', miles(1122452), 'registros de operación'), ('Camiones', miles(23550), '2 272 con reparación'),
            ('Variables', '105', 'más 8 especificaciones'), ('Modelos comparados', '4', '2 de ML y 2 de DL, 3 configuraciones cada uno')])
    st.subheader('Qué integra el trabajo')
    st.write('Preparación de datos en Databricks, comparación de regresión logística, HistGradientBoosting, CNN 1D y LSTM, '
             'elección del umbral por costo, interpretabilidad, pruebas de robustez, monitoreo de deriva y una API de inferencia.')
    st.info('Demostración académica con datos históricos. Una alerta sugiere revisar un camión; no ordena detenerlo.')


def resumen():
    st.title('Resumen ejecutivo')
    o, pc = RES['prueba_oficial'], RES['por_camion']
    st.write(f'El modelo elegido, **{GANADOR}**, ordena los camiones por riesgo mejor que el azar, pero genera muchas falsas '
             f'alarmas. Sirve para **priorizar revisiones**, no para decidir por sí solo.')
    fichas([('Camiones en riesgo detectados', pct(o['recall'], 0), f"{o['TP']} de {o['positivas']} en la prueba oficial"),
            ('Aciertos entre las alertas', pct(o['precision']), f"frente a {pct(o['AP_azar'])} si se eligiera al azar"),
            ('Capacidad de ordenar (ROC-AUC)', num(o['ROC_AUC'], 2), '0,5 es azar; 1 es perfecto'),
            ('Costo frente a la mejor opción sin modelo', pct(o['J'] / min(o['J_nunca'], o['J_siempre']) - 1, 0),
             f"{miles(o['J'])} en vez de {miles(min(o['J_nunca'], o['J_siempre']))}")])
    al = (o['TP'] + o['FP']) / o['n']
    st.warning(f"Con el umbral actual, {pct(al, 0)} de los camiones de la prueba oficial recibe una alerta. Conviene revisar primero los de mayor "
               f"puntaje. Sin modelo, alertar siempre costaría {miles(o['J_siempre'])} y no alertar nunca, {miles(o['J_nunca'])}.")
    st.caption(f"Prueba oficial de Scania: {miles(o['n'])} camiones no usados en el entrenamiento, evaluados una sola vez.")

    st.subheader('Centro de operaciones: flota de demostración')
    q = parquet('predicciones_prueba')
    cam = csv('flota_camiones')
    q = q[q.vehicle_id.isin(cam.vehicle_id)]
    a, b = st.columns([2, 1])
    corte = a.slider('Momento de la revisión (time_step)', 40, 300, 120, 10)
    ver = b.checkbox('Mostrar qué ocurrió después', help='Dato retrospectivo. El modelo no lo conoce.')
    u = q[q.time_step <= corte].groupby('vehicle_id').tail(1)
    u = u[u.time_step > corte - 25].sort_values('puntaje', ascending=False)
    if u.empty:
        st.info('No hay camiones con lecturas recientes en ese momento. Elige otro valor.')
        return
    n = int((u.puntaje >= U).sum())
    st.write(f'**{n} de {len(u)}** camiones con lecturas recientes están en alerta.')
    t = pd.DataFrame({'Camión': u.vehicle_id, 'Estado': u.puntaje.map(estado), 'Puntaje': u.puntaje,
                      'Última lectura': u.time_step})
    if ver:
        t['Qué ocurrió'] = np.where(u.y == 1, 'Reparado en ≤ 24', np.where(u.reparado == 1, 'Reparado más tarde', 'Sin reparación'))
    st.dataframe(t, hide_index=True, use_container_width=True, height=360, column_config={
        'Puntaje': st.column_config.ProgressColumn(format='%.3f', min_value=0, max_value=float(max(q.puntaje.max(), U)))})
    st.caption('120 camiones de prueba: 30 reparados y 90 sin reparación, elegidos al azar dentro de cada grupo. Hay más '
               'reparados que en la flota real (cerca del 10 %) para poder mostrar casos.')


def exploracion():
    st.title('Exploración del dataset')
    t = csv('duracion_estudio')
    fichas([('Camiones reparados', pct(t.in_study_repair.mean()), '2 272 de 23 550'),
            ('Lecturas por camión', miles(t.lecturas.median()), f'mediana; de {t.lecturas.min()} a {t.lecturas.max()}'),
            ('Faltantes', '< 1 %', f"máximo {num(csv('faltantes')['faltantes_%'].max(), 2)} % en una variable"),
            ('Duplicados', '0', 'camión y time_step')])
    st.subheader('Los camiones reparados salen antes del estudio')
    fig = go.Figure()
    for k, n, c in [(0, 'Sin reparación', AZUL), (1, 'Con reparación', NARANJA)]:
        h, bo = np.histogram(t.loc[t.in_study_repair == k, 'length_of_study_time_step'], bins=np.arange(70, 521, 15))
        fig.add_scatter(x=(bo[1:] + bo[:-1]) / 2, y=100 * h / h.sum(), name=n, mode='lines', line=dict(color=c, width=2),
                        hovertemplate='%{y:.1f} % de los camiones<extra>' + n + '</extra>')
    fig.update_layout(hovermode='x unified')
    grafica(fig, 'Duración del estudio (time_step)', '% de camiones del grupo')
    st.write('Los camiones sin reparación están **censurados**: no fallaron durante el estudio, pero no se sabe qué pasó después. '
             'Por eso se excluyen sus últimas 24 unidades de tiempo, cuya etiqueta es desconocida.')

    st.subheader('Señales de un camión')
    cam = csv('flota_camiones')
    a, b, c = st.columns([1.3, 1, 1])
    v = a.selectbox('Camión', cam.vehicle_id, format_func=lambda i: f"{i} · {'reparado' if cam.set_index('vehicle_id').in_study_repair[i] else 'sin reparación'}")
    s = b.selectbox('Variable', VARS)
    modo = c.radio('Mostrar', ['Uso entre lecturas', 'Acumulado'], horizontal=True)
    w = parquet('flota_lecturas').query('vehicle_id == @v')
    y = w[s] if modo == 'Acumulado' else w[s].diff()
    fig = go.Figure(go.Scatter(x=w.time_step, y=y, mode='lines+markers', line=dict(color=AZUL, width=2), marker=dict(size=5),
                               hovertemplate='time_step %{x}<br>%{y:,.0f}<extra></extra>'))
    z = cam.set_index('vehicle_id').loc[v]
    if z.in_study_repair:
        fin = z.length_of_study_time_step
        fig.add_vrect(x0=fin - 24, x1=fin, fillcolor=ROJO, opacity=.12, line_width=0, annotation_text='≤ 24 para la reparación')
    grafica(fig, 'time_step', f'Variable {s} (unidad anónima)', leyenda=False)

    st.subheader('Particiones por camión completo')
    p = csv('particiones_resumen')
    p['particion'] = p.particion.map({'train': 'Entrenamiento', 'val': 'Validación', 'test': 'Prueba interna'})
    p['positivas_%'] = p['positivas_%'].map(lambda x: num(x, 2) + ' %')
    st.dataframe(p.rename(columns={'particion': 'Partición', 'camiones': 'Camiones', 'camiones_con_ventana': 'Con ventana completa',
                                   'ventanas': 'Ventanas', 'positivas': 'Con y = 1', 'positivas_%': '% con y = 1'}),
                 hide_index=True, use_container_width=True)
    st.caption('En entrenamiento se usa 1 de cada 5 ventanas sin falla, por eso su porcentaje es mayor. Validación y prueba '
               'conservan la proporción real. Los camiones con menos de 11 lecturas no forman una ventana y quedan sin evaluar.')


def comparacion():
    st.title('Comparación de modelos')
    v = RES['validacion']
    g = COMP.iloc[0]
    st.write(f'**{GANADOR}** obtiene el mejor AP en validación ({num(g.AP)}), {num(g.AP / v["AP_azar"], 1)} veces el del azar '
             f'({num(v["AP_azar"])}). Los cuatro modelos usan los mismos camiones, las mismas ventanas y las mismas variables.')
    a, b = st.columns(2)
    with a:
        t = COMP.sort_values('AP')
        fig = go.Figure(go.Bar(x=t.AP, y=t.modelo.map(NOMBRES), orientation='h', marker_color=t.modelo.map(COLOR),
                               text=t.AP.map(num), textposition='outside', hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
        fig.add_vline(x=v['AP_azar'], line_dash='dash', line_color=GRIS, annotation_text='azar', annotation_position='top')
        fig.update_xaxes(range=[0, t.AP.max() * 1.2])
        st.markdown('**AP en validación**')
        grafica(fig, 'AP (mayor es mejor)', leyenda=False)
    with b:
        cu, fig = csv('curvas_pr'), go.Figure()
        for m in COMP.modelo:
            q = cu[(cu.modelo == m) & (cu.recall >= .01)]
            fig.add_scatter(x=q.recall, y=q.precision, name=NOMBRES[m], mode='lines', line=dict(color=COLOR[m], width=2))
        fig.add_hline(y=v['AP_azar'], line_dash='dash', line_color=GRIS, annotation_text='azar', annotation_position='bottom right')
        st.markdown('**Curva precisión-recall en validación**')
        grafica(fig, 'Recall: fallas detectadas', 'Precisión: alertas acertadas')
    t = COMP[['modelo', 'familia', 'AP', 'ROC_AUC', 'umbral', 'recall', 'precision', 'F1', 'FN', 'FP', 'J', 'segundos']].copy()
    t['modelo'] = t.modelo.map(NOMBRES)
    st.dataframe(t.rename(columns={'modelo': 'Modelo', 'familia': 'Familia', 'J': 'Costo J', 'segundos': 'Segundos'}).round(4),
                 hide_index=True, use_container_width=True)
    st.caption('Cada modelo usa el umbral que minimiza su costo en validación, así que esos costos son algo optimistas.')

    st.subheader('Prueba final del modelo elegido')
    t = pd.DataFrame({n: RES[k] for n, k in [('Validación', 'validacion'), ('Prueba interna', 'prueba_interna'), ('Prueba oficial', 'prueba_oficial')]}).T
    t = t[['n', 'positivas', 'AP', 'AP_azar', 'ROC_AUC', 'recall', 'precision', 'J', 'J_nunca', 'J_siempre']].reset_index()
    for c in ('AP', 'AP_azar', 'ROC_AUC', 'recall', 'precision'):
        t[c] = t[c].astype(float).map(num)
    for c in ('n', 'positivas', 'J', 'J_nunca', 'J_siempre'):
        t[c] = t[c].astype(float).map(miles)
    st.dataframe(t.rename(columns={'index': 'Conjunto', 'n': 'Casos', 'positivas': 'Con y = 1', 'AP_azar': 'AP del azar',
                                   'J': 'Costo J', 'J_nunca': 'Costo: nunca alertar', 'J_siempre': 'Costo: alertar siempre'}), hide_index=True, use_container_width=True)
    o = RES['prueba_oficial']
    st.caption(f"La prueba oficial evalúa la última lectura de cada camión. {o['sin_ventana']} de {miles(o['camiones_totales'])} camiones "
               f"tienen menos de 11 lecturas y quedaron fuera; {o['positivas_sin_ventana']} de ellos sí estaban en riesgo.")
    with st.expander('Configuraciones probadas y entrenamiento de las redes'):
        t = csv('configuraciones')
        t['modelo'] = t.modelo.map(NOMBRES)
        st.dataframe(t.round(4), hide_index=True, use_container_width=True)
        fig = go.Figure()
        for m in ('CNN1D', 'LSTM'):
            h = csv(f'historial_{m}')
            fig.add_scatter(x=h.epoca, y=h.AP_val, name=NOMBRES[m], mode='lines+markers', line=dict(color=COLOR[m], width=2))
        grafica(fig, 'Época', 'AP en validación', 300)


def diagnostico():
    st.title('Diagnóstico por camión')
    origen = st.radio('Entrada', ['Camión de demostración', 'Casos de prueba', 'Subir JSON'], horizontal=True)
    e = None
    if origen == 'Camión de demostración':
        cam = csv('flota_camiones').set_index('vehicle_id')
        q = parquet('predicciones_prueba')
        q = q[q.vehicle_id.isin(cam.index)]
        orden = q.groupby('vehicle_id').puntaje.max().sort_values(ascending=False).index
        a, b = st.columns([1, 2])
        v = a.selectbox('Camión (ordenados por puntaje máximo)', orden)
        s = q[q.vehicle_id == v].sort_values('time_step')
        t = b.select_slider('Lectura a evaluar (time_step)', s.time_step.tolist(), value=s.time_step.iloc[-1])
        fig = go.Figure(go.Scatter(x=s.time_step, y=s.puntaje, mode='lines+markers', line=dict(color=AZUL, width=2), marker=dict(size=6),
                                   hovertemplate='time_step %{x}<br>puntaje %{y:.3f}<extra></extra>'))
        fig.add_hline(y=U, line_dash='dash', line_color=ROJO, annotation_text='umbral de alerta', annotation_position='top left')
        fig.add_vline(x=t, line_color=GRIS, line_dash='dot')
        z = cam.loc[v]
        if z.in_study_repair:
            fin = z.length_of_study_time_step
            fig.add_vrect(x0=fin - 24, x1=fin, fillcolor=ROJO, opacity=.12, line_width=0)
            st.caption(f'Este camión fue reparado en time_step {fin}. La franja marca los 24 anteriores; el modelo no conoce ese dato.')
        else:
            st.caption('Este camión no registró reparación durante el estudio.')
        grafica(fig, 'time_step', 'Puntaje', 320, leyenda=False)
        e = entrada(v, t)
    elif origen == 'Casos de prueba':
        n = st.selectbox('Caso', ['valida_con_alerta', 'valida_sin_alerta', 'invalida_faltan_lecturas'],
                         format_func={'valida_con_alerta': 'Válido, con alerta', 'valida_sin_alerta': 'Válido, sin alerta',
                                      'invalida_faltan_lecturas': 'Inválido: falta una lectura'}.get)
        e = ejemplo(n)
    else:
        st.write('El archivo debe tener 11 lecturas crudas consecutivas de un camión. Puedes partir de este ejemplo:')
        st.download_button('Descargar ejemplo', json.dumps(ejemplo('valida_sin_alerta')), 'entrada_ejemplo.json', 'application/json')
        f = st.file_uploader('Archivo JSON', type='json')
        if f:
            try:
                e = json.load(f)
            except (ValueError, UnicodeDecodeError):
                st.error('El archivo no es un JSON válido.')
    if e is None:
        return
    inicio = time.perf_counter()
    try:
        r = M.predecir(e)
    except ValueError as exc:
        st.error(f'Entrada rechazada: {exc}')
        return
    ms = 1000 * (time.perf_counter() - inicio)
    fichas([('Resultado', estado(r['puntaje']), 'decisión con el umbral congelado'), ('Puntaje', num(r['puntaje']), 'no es una probabilidad calibrada'),
            ('Umbral', num(U), 'elegido por costo en validación'), ('Tiempo de cálculo', f'{num(ms, 0)} ms', f"modelo versión {C['version']}")])
    st.write('Conviene **programar una revisión** de este camión.' if r['alerta'] else 'No hay motivo para adelantar la revisión según el modelo.')


TODAS = 'Todas las variables'


def simulador():
    st.title('Simulador')
    st.write('Cambia el uso reciente de una variable y observa cómo responde el modelo. Mide sensibilidad del modelo, no causas de falla.')
    q = parquet('predicciones_prueba')
    ids = csv('flota_camiones').vehicle_id
    u = q[q.vehicle_id.isin(ids)].groupby('vehicle_id').tail(1).set_index('vehicle_id')
    imp = [v for v in csv('importancia').variable if v in VARS]
    a, b, c = st.columns(3)
    v = a.selectbox('Camión', u.index)
    s = b.selectbox('Variable (por importancia)', [TODAS] + imp)
    f = c.slider('Uso en las últimas 10 lecturas', 0, 300, 150, 10, format='%d %%', help='100 % deja el uso sin cambios.')
    e = entrada(v, u.time_step[v])
    base = M.predecir(e)
    x = np.array(e['lecturas'])
    cols = list(range(len(VARS))) if s == TODAS else [VARS.index(s)]
    s = imp[0] if s == TODAS else s
    j = VARS.index(s)
    original = x[:, j].copy()
    x[:, cols] = x[0, cols] + (x[:, cols] - x[0, cols]) * f / 100
    nuevo = M.predecir({**e, 'lecturas': x.tolist()})
    fichas([('Original', num(base['puntaje']), estado(base['puntaje'])), ('Modificado', num(nuevo['puntaje']), estado(nuevo['puntaje'])),
            ('Diferencia', f"{nuevo['puntaje'] - base['puntaje']:+.3f}".replace('.', ','), 'cambio en el puntaje')])
    fig = go.Figure()
    fig.add_scatter(x=e['time_step'], y=original, name='Original', mode='lines+markers', line=dict(color=AZUL, width=2))
    fig.add_scatter(x=e['time_step'], y=x[:, j], name='Modificado', mode='lines+markers', line=dict(color=NARANJA, width=2, dash='dash'))
    grafica(fig, 'time_step', f'Variable {s}, acumulado')
    st.caption('Cambiar una sola variable suele mover muy poco el puntaje, porque el modelo combina 105 variables. '
               'Con «Todas las variables», el gráfico muestra la más importante.')


def costos():
    st.title('Costos y umbral')
    st.write('El costo total es **J = costo por falla no detectada × FN + costo por falsa alarma × FP**. Los valores iniciales, 400 y 9, son '
             'promedios de la tabla de costos que Scania publicó con el dataset. Muévelos para ver cómo cambia la decisión.')
    a, b, c = st.columns(3)
    fn = a.number_input('Falla no detectada (FN)', 1, 5000, C['costos']['FN'], 10)
    fp = b.number_input('Falsa alarma (FP)', 1, 1000, C['costos']['FP'], 1)
    m = c.selectbox('Modelo', COMP.modelo, format_func=NOMBRES.get)
    t = csv('umbrales').query('modelo == @m').sort_values('umbral').copy()
    t['J'] = fn * t.FN + fp * t.FP
    r = t.loc[t.J.idxmin()]
    v = RES['validacion']
    nunca, siempre = fn * v['positivas'], fp * (v['n'] - v['positivas'])
    fig = go.Figure(go.Scatter(x=t.umbral, y=t.J, mode='lines', line=dict(color=COLOR[m], width=2), name=NOMBRES[m],
                               hovertemplate='umbral %{x:.3f}<br>costo %{y:,.0f}<extra></extra>'))
    fig.add_scatter(x=[r.umbral], y=[r.J], mode='markers', marker=dict(color=ROJO, size=11), name='Menor costo')
    fig.add_hline(y=nunca, line_dash='dash', line_color=GRIS, annotation_text='nunca alertar', annotation_position='top right')
    fig.add_hline(y=siempre, line_dash='dot', line_color=GRIS, annotation_text='alertar siempre', annotation_position='top right')
    grafica(fig, 'Umbral de alerta', 'Costo J en validación')
    mejor = min(nunca, siempre)
    fichas([('Umbral de menor costo', num(r.umbral), NOMBRES[m]), ('Costo J', miles(r.J), f'{pct(r.J / mejor - 1)} frente a la mejor opción sin modelo'),
            ('Fallas detectadas', pct(r.recall, 0), f'{miles(r.TP)} de {miles(r.TP + r.FN)} ventanas'), ('Falsas alarmas', miles(r.FP), f'de {miles(r.FP + r.TN)} ventanas sin falla')])
    st.markdown('**Matriz de confusión con ese umbral**')
    st.dataframe(pd.DataFrame({'Predicho: sin alerta': [miles(r.TN), miles(r.FN)], 'Predicho: alerta': [miles(r.FP), miles(r.TP)]},
                              index=['Real: sin falla en ≤ 24', 'Real: falla en ≤ 24']), use_container_width=True)
    st.caption('Se cuentan ventanas, no camiones: un mismo camión puede generar varias alertas. Cambiar los costos aquí no modifica el umbral del producto.')


def interpretabilidad():
    st.title('Interpretabilidad')
    t = csv('importancia')
    top = t.head(15).sort_values('caida_AP')
    n = t.iloc[0]
    eti = {'dt': 'Tiempo de uso e intervalo'}
    st.write(f"La información que más aporta es **{eti.get(n.variable, 'la variable ' + n.variable)}**: al desordenarla, el AP cae {num(n.caida_AP, 4)}.")
    fig = go.Figure(go.Bar(x=top.caida_AP, y=top.variable.map(lambda v: eti.get(v, v)), orientation='h', marker_color=AZUL,
                           error_x=dict(array=top.desv, color=GRIS, thickness=1), hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
    fig.update_yaxes(type='category')
    grafica(fig, 'Caída del AP al desordenar la variable', alto=500, leyenda=False)
    st.write('Se desordenan juntos todos los datos de cada variable: su uso reciente, tendencia y nivel acumulado. Las barras de error muestran la '
             'variación entre 3 repeticiones.')
    st.warning('Las variables son anónimas y muchas están correlacionadas, así que su importancia se reparte. Esto explica en qué se apoya el '
               'modelo; no demuestra qué causa la falla.')


def monitoreo():
    st.title('Monitoreo y deriva')
    p, lat = csv('psi'), RES['latencia_ms']
    p['max'] = p[['prueba_interna', 'prueba_oficial']].max(axis=1)
    altas = int((p.prueba_oficial >= .25).sum())
    fichas([('PSI máximo, prueba interna', num(p.prueba_interna.max()), 'camiones del mismo estudio'),
            ('PSI máximo, prueba oficial', num(p.prueba_oficial.max()), f'{altas} variables con deriva alta'),
            ('Latencia mediana', f"{num(lat['p50'], 1)} ms", f"p95: {num(lat['p95'], 1)} ms, {lat['n']} casos, en PC local"),
            ('Diferencia motor y lote', '< 0,000001' if RES['paridad_max'] < 1e-6 else num(RES['paridad_max'], 6), 'puntajes reproducidos')])
    t = p.nlargest(12, 'max').sort_values('max')
    fig = go.Figure()
    for c, n, k in [('prueba_interna', 'Prueba interna', AZUL), ('prueba_oficial', 'Prueba oficial', NARANJA)]:
        fig.add_bar(x=t[c], y=t.variable, orientation='h', name=n, marker_color=k, hovertemplate='%{y}: %{x:.3f}<extra>' + n + '</extra>')
    for x, n in [(.1, 'moderada'), (.25, 'alta')]:
        fig.add_vline(x=x, line_dash='dash', line_color=GRIS, annotation_text=n, annotation_position='bottom right')
    fig.update_yaxes(type='category')
    st.subheader('Variables con mayor cambio respecto al entrenamiento')
    grafica(fig, 'PSI (0 = sin cambio)', alto=480)
    st.caption('La prueba oficial contiene solo las 11 últimas lecturas de cada camión, por lo que parte de la diferencia viene de esa selección. '
               'Es una comparación histórica, no deriva observada en producción. Los límites 0,10 y 0,25 son orientativos.')
    st.subheader('Robustez ante datos alterados')
    r = csv('robustez')
    fig = go.Figure(go.Bar(x=r.escenario, y=r.AP, marker_color=[NARANJA] + [AZUL] * (len(r) - 1), text=r.AP.map(num), textposition='outside'))
    fig.update_yaxes(range=[0, r.AP.max() * 1.2])
    grafica(fig, '', 'AP en validación', 320, leyenda=False)
    st.caption('Alteraciones artificiales: ruido proporcional a la desviación de cada variable y valores borrados al azar.')


def mlops():
    st.title('Databricks y MLOps')
    st.write('Los datos se prepararon en **Databricks Free Edition** y quedaron en el volumen `workspace.default.clase4`.')
    st.table(pd.DataFrame([
        ['Bronze', '3 CSV originales de Scania', 'Ejecutado en Databricks'],
        ['Silver', 'Etiquetas, partición por camión y preprocesamiento (4 archivos Parquet)', 'Ejecutado en Databricks'],
        ['Gold', 'Ventanas de 11 lecturas: último valor, media, tendencia y nivel acumulado', 'Ejecutado en PC local'],
        ['Entrenamiento', '4 modelos con 3 configuraciones cada uno', 'Ejecutado en PC local'],
        ['Producto', 'Motor, API, dashboard y pruebas automáticas', 'Ejecutado en PC local'],
        ['Publicación', 'GitHub y Streamlit Community Cloud', 'Esta página'],
        ['Registro en MLflow', 'Parámetros, métricas y versión del modelo', 'Propuesto'],
        ['Contenedores', 'Imagen Docker de la API', 'Propuesto']], columns=['Etapa', 'Contenido', 'Estado']))
    st.subheader('Integración y despliegue continuos')
    st.graphviz_chart("""digraph{rankdir=LR;bgcolor="transparent";node[shape=box,style="rounded,filled",fillcolor=white,color="#9aa8b6",fontname="sans-serif",fontsize=12];
    edge[color="#5b6b7c"];a[label="Cambio en\\nGitHub"];b[label="Pruebas\\nautomáticas"];c[label="Verificación\\nSHA-256"];d[label="Publicación en\\nStreamlit"];e[label="Monitoreo\\nde deriva"];
    f[label="Reentrenar y\\nvalidar"];a->b->c->d->e;e->f[style=dashed];f->a[style=dashed]}""", use_container_width=True)
    st.caption('Las líneas punteadas son una propuesta. Streamlit publica cada cambio del repositorio sin esperar a las pruebas: para exigirlo '
               'habría que proteger la rama principal.')
    st.write('**Seguridad:** la app es pública, no usa credenciales y los camiones están anonimizados. Un uso real necesitaría autenticación y control de acceso.')


def api():
    st.title('API REST')
    st.write('El servicio en FastAPI usa el mismo motor que esta página. Se ejecuta en una PC; aquí se muestra su contrato y se prueban los mismos casos.')
    st.code('pip install -r requirements-dev.txt\npython -m uvicorn api:app --host 127.0.0.1 --port 8000\n# Documentación: http://127.0.0.1:8000/docs', 'bash')
    st.table(pd.DataFrame([['GET', '/health', 'Estado y versión del modelo'], ['GET', '/model', 'Contrato completo'],
                           ['POST', '/predict', 'Puntaje, alerta, umbral, versión y latencia; error 422 si la entrada no es válida']],
                          columns=['Método', 'Ruta', 'Respuesta']))
    st.subheader('Contrato de entrada')
    st.table(pd.DataFrame([
        ['variables', '105 nombres, en el orden del contrato'], ['time_step', '11 valores crecientes'],
        ['lecturas', '11 × 105 valores crudos; null si falta, hasta 20 %'], ['especificaciones', 'Spec_0 a Spec_7, como texto'],
        ['vehicle_id', 'Opcional, solo para identificar']], columns=['Campo', 'Regla']))
    st.subheader('Pruebas')
    filas = []
    for n in ('valida_con_alerta', 'valida_sin_alerta', 'invalida_faltan_lecturas'):
        e = ejemplo(n)
        esp = e.get('esperado')
        try:
            r = M.predecir(e)
            filas.append([n, f"alerta {esp['alerta']}, puntaje {num(esp['puntaje'], 4)}", f"alerta {r['alerta']}, puntaje {num(r['puntaje'], 4)}",
                          '✅' if r['alerta'] == esp['alerta'] and abs(r['puntaje'] - esp['puntaje']) < 1e-6 else '❌'])
        except ValueError as exc:
            filas.append([n, 'rechazo', f'rechazo: {exc}', '✅' if esp is None else '❌'])
    st.table(pd.DataFrame(filas, columns=['Caso', 'Esperado', 'Obtenido ahora', 'Coincide']))
    with st.expander('Ver contrato'):
        st.json(C, expanded=False)


def conclusiones():
    st.title('Conclusiones')
    dl, d1, d2, r = hipotesis()
    o, pc = RES['prueba_oficial'], RES['por_camion']
    ap = COMP.set_index('modelo').AP
    h1 = d1 >= .05
    h2 = 'Evidencia a favor' if (d2 > 0).all() else 'Evidencia en contra' if (d2 <= 0).all() else 'No concluyente'
    caida = 1 - r['Ruido 10 %'] / r['Original']
    st.subheader('Hipótesis')
    st.table(pd.DataFrame([
        ['H1. Una red secuencial supera en al menos 0,05 el AP de la regresión logística',
         f"{NOMBRES[dl.modelo]}: {num(dl.AP)}; regresión logística: {num(ap['LogisticRegression'])}; diferencia {num(d1)}",
         'Se cumple' if h1 else 'No se cumple'],
        ['H2. Las 8 especificaciones del camión mejoran el AP del mejor modelo',
         f'Cambio medio {d2.mean():+.4f}; por semilla: '.replace('.', ',') + '; '.join(f'{x:+.4f}'.replace('.', ',') for x in d2), h2],
        ['H3. El modelo tolera cambios moderados en los datos',
         f"Con ruido del 10 %, el AP pasa de {num(r['Original'])} a {num(r['Ruido 10 %'])}",
         'Se cumple' if caida < .1 else 'No se cumple']], columns=['Hipótesis', 'Evidencia', 'Resultado']))
    st.caption('H3 se considera cumplida si el AP baja menos de 10 %. Son diferencias descriptivas: no se hizo una prueba de significancia.')
    st.subheader('Qué se aprendió')
    st.markdown(f"""
- **El mejor modelo fue {GANADOR}**, con AP {num(ap.iloc[0])} en validación. En la prueba oficial detectó {o['TP']} de {o['positivas']} camiones en riesgo.
- **El problema es difícil:** {pct(1 - o['precision'], 0)} de las alertas de la prueba oficial fueron falsas. Se aceptan porque no detectar una falla cuesta unas
  {C['costos']['FN'] // C['costos']['FP']} veces más que una falsa alarma.
- **A nivel de camión**, en la prueba interna se alertó a tiempo a {pc['detectados_en_zona']} de {pc['reparados_con_ventana_en_zona']} camiones reparados, pero también
  hubo al menos una alerta en {miles(pc['censurados_con_alguna_alerta'])} de {miles(pc['censurados'])} camiones sin reparación.""")
    st.subheader('Límites')
    st.markdown(f"""
- El puntaje ordena camiones por riesgo; no es una probabilidad calibrada.
- Los costos son promedios de la tabla del dataset, no pérdidas reales de una empresa.
- El rendimiento baja fuera de la muestra: el ROC-AUC pasa de {num(RES['validacion']['ROC_AUC'], 2)} en validación a {num(o['ROC_AUC'], 2)} en la prueba oficial.
- Los camiones con menos de 11 lecturas no se pueden evaluar.
- Las variables son anónimas: no se puede traducir una alerta a una causa mecánica.
- La comparación usa {C['horizonte']} time_steps como horizonte; otro valor puede cambiar los resultados.""")
    st.subheader('Siguiente paso')
    st.write('Probar en un taller la lista de camiones priorizados, medir cuántas revisiones encuentran un problema y ajustar el umbral con costos reales.')
    st.caption('Fuente: [SCANIA Component X Dataset](https://researchdata.se/en/catalogue/dataset/2024-34), DOI 10.5878/bnh5-ka77, CC BY 4.0. Datos transformados por el equipo.')


PAGINAS = {'Portada': portada, 'Resumen ejecutivo': resumen, 'Exploración del dataset': exploracion, 'Comparación de modelos': comparacion,
           'Diagnóstico por camión': diagnostico, 'Simulador': simulador, 'Costos y umbral': costos, 'Interpretabilidad': interpretabilidad,
           'Monitoreo y deriva': monitoreo, 'Databricks y MLOps': mlops, 'API REST': api, 'Conclusiones': conclusiones}

with st.sidebar:
    st.markdown('### 🚚 SCANIA Componente X')
    st.caption('Mantenimiento predictivo')
    st.divider()
    secciones = VISTAS[st.radio('Modo de visualización', list(VISTAS))]
    st.divider()
    if st.session_state.get('seccion') not in secciones:
        st.session_state['seccion'] = secciones[0]
    seccion = st.radio('Secciones', secciones, key='seccion')
    st.divider()
    st.caption('Universidad Continental · Maestría en IA')
PAGINAS[seccion]()
