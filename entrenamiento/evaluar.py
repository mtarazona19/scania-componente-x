"""Congela el modelo elegido en validación, lo evalúa una vez en prueba y genera los datos del dashboard.

Uso: python entrenamiento/evaluar.py CARPETA_TRABAJO CARPETA_TEST_OFICIAL
"""
import hashlib, json, platform, shutil, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as AP, roc_auc_score
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from motor import A, N_LECTURAS, W, log_nivel, normalizar, resumir
T, TE = Path(sys.argv[1]), Path(sys.argv[2]); D = R / 'datos'; E = R / 'ejemplos'; E.mkdir(exist_ok=True)
SEED, H, C_FN, C_FP = 42, 24, 400, 9
est, meta, z = joblib.load(T / 'estado.joblib'), joblib.load(T / 'meta.joblib'), np.load(T / 'arr.npz')
df = pd.read_pickle(T / 'df.pkl'); Z, dif, NIV, rul, y, pos = (z[k] for k in ('Z', 'dif', 'NIV', 'rul', 'y', 'pos'))
VARS, ESPEC, ids = meta['VARS'], meta['ESPEC'], meta['ids']; FEATS = VARS + ['dt']; nF = len(FEATS)
pre = joblib.load(A / 'preprocesador.joblib'); Y, I, comp = est['Y'], est['I'], est['comp']
base = Path(sys.argv[3]) if len(sys.argv) > 3 else R.parent
specs = pd.read_csv(base / 'train_specifications.csv').set_index('vehicle_id'); tte = pd.read_csv(base / 'train_tte.csv').set_index('vehicle_id')
gan = comp.iloc[0]; n, u = gan.modelo, float(gan.umbral); modelo = est['fin'][n][1]; cfg = est['fin'][n][2]
assert modelo is not None, 'El modelo elegido es DL: hay que adaptar motor.py'
VID = df.vehicle_id.to_numpy(); REL = np.arange(-W + 1, 1)
SP = pd.DataFrame(pre['codificador'].transform(specs[ESPEC]).astype('float32'), index=specs.index)
def X(fin, Z=Z, NIV=NIV): return np.concatenate([np.concatenate([resumir(Z[f[:, None] + REL]) for f in np.array_split(fin, max(1, len(fin) // 10000))]), SP.loc[VID[fin]].to_numpy(), NIV[fin]], axis=1)
def met(y_, p):
    s = p >= u; fn, fp, tp = int((~s & (y_ == 1)).sum()), int((s & (y_ == 0)).sum()), int((s & (y_ == 1)).sum()); tn = len(y_) - fn - fp - tp
    rc, pr = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return dict(n=len(y_), positivas=int(y_.sum()), AP=AP(y_, p), AP_azar=float(y_.mean()), ROC_AUC=roc_auc_score(y_, p), recall=rc, precision=pr, F1=2 * pr * rc / max(pr + rc, 1e-12),
                FN=fn, FP=fp, TP=tp, TN=tn, J=C_FN * fn + C_FP * fp, J_nunca=C_FN * int(y_.sum()), J_siempre=C_FP * int((y_ == 0).sum()))
Xva = X(I['val']); pva = modelo.predict_proba(Xva)[:, 1]; out = {'validacion': met(Y['val'], pva)}

# Prueba interna: ventanas de 4 710 camiones no vistos
pte = modelo.predict_proba(X(I['test']))[:, 1]; out['prueba_interna'] = met(Y['test'], pte)
pred = pd.DataFrame(dict(vehicle_id=VID[I['test']], time_step=df.time_step.to_numpy()[I['test']].round(1), y=Y['test'], restante=rul[I['test']].round(1), puntaje=pte))
pred['reparado'] = pred.vehicle_id.map(tte.in_study_repair); pred.to_parquet(D / 'predicciones_prueba.parquet', index=False)

# Prueba oficial: última lectura de cada camión, etiqueta publicada (clases 2-4 = reparación en <= 24)
o = pd.read_csv(TE / 'test_operational_readouts.csv').sort_values(['vehicle_id', 'time_step']); lab = pd.read_csv(TE / 'test_labels.csv').set_index('vehicle_id').class_label
so = pd.read_csv(TE / 'test_specifications.csv').set_index('vehicle_id'); total = o.vehicle_id.nunique()
o = o[o.groupby('vehicle_id').vehicle_id.transform('size') >= N_LECTURAS].groupby('vehicle_id').tail(N_LECTURAS); vo = o.vehicle_id.to_numpy()[::N_LECTURAS]
xo = o[VARS].to_numpy('float32').reshape(-1, N_LECTURAS, len(VARS)); to = o.time_step.to_numpy().reshape(-1, N_LECTURAS)
do = np.concatenate([np.diff(xo, axis=1), np.diff(to, axis=1)[..., None].astype('float32')], axis=2)
Zo = normalizar(do.reshape(-1, nF), pre['imputador'], pre['escalador'], FEATS).reshape(-1, W, nF)
po = modelo.predict_proba(np.concatenate([resumir(Zo), pre['codificador'].transform(so.loc[vo, ESPEC]).astype('float32'), normalizar(log_nivel(xo[:, -1], to[:, -1]), pre['imputador_nivel'], pre['escalador_nivel'], FEATS)], axis=1))[:, 1]
clo = lab.loc[vo].to_numpy(); yo = (clo >= 2).astype(int); out['prueba_oficial'] = {**met(yo, po), 'camiones_totales': int(total), 'sin_ventana': int(total - len(vo)), 'positivas_sin_ventana': int((lab >= 2).sum() - yo.sum())}
pd.DataFrame(dict(vehicle_id=vo, clase=clo, y=yo, puntaje=po)).to_csv(D / 'prueba_oficial.csv', index=False)

# Aviso por camión en la prueba interna
g = pred.assign(al=pred.puntaje >= u); r = g[g.reparado == 1]; zona = r[r.y == 1]; con = zona.groupby('vehicle_id').al.any()
ant = zona[zona.al].groupby('vehicle_id').restante.max()
out['por_camion'] = dict(reparados_con_ventana_en_zona=int(len(con)), detectados_en_zona=int(con.sum()), anticipacion_mediana=float(ant.median()),
    censurados=int(g[g.reparado == 0].vehicle_id.nunique()), censurados_con_alguna_alerta=int(g[(g.reparado == 0) & g.al].vehicle_id.nunique()), ventanas_en_alerta=float(g.al.mean()))
print(json.dumps(out, indent=1))

# H2: con y sin especificaciones, 3 semillas (cambia también el submuestreo de negativas)
es_tr = np.isin(VID, list(ids['train'])); posible = pos >= N_LECTURAS - 1; h2 = []
for s in (0, 1, 2):
    f = np.flatnonzero(posible & es_tr & ((y == 1) | ((pos - s) % 5 == 0))); Xs = X(f)
    for esp in (True, False):
        k = np.r_[0:3 * nF + (SP.shape[1] if esp else 0), 3 * nF + SP.shape[1]:Xs.shape[1]]; mod = sklearn.base.clone(modelo)
        if 'random_state' in mod.get_params(): mod.set_params(random_state=SEED + s)
        mod.fit(Xs[:, k], y[f]); h2.append(dict(semilla=SEED + s, especificaciones=esp, AP_val=AP(Y['val'], mod.predict_proba(Xva[:, k])[:, 1]))); print(h2[-1], flush=True)
    del Xs
h2 = pd.DataFrame(h2); h2.to_csv(D / 'h2_especificaciones.csv', index=False)

# H3: perturbaciones controladas sobre validación
rng = np.random.default_rng(SEED); rob = [dict(escenario='Original', AP=out['validacion']['AP'], recall=out['validacion']['recall'], alertas=float((pva >= u).mean()))]
col = np.isin(VID, list(ids['val']))
for nom, niv, tipo in [('Ruido 5 %', .05, 'r'), ('Ruido 10 %', .1, 'r'), ('Ruido 20 %', .2, 'r'), ('Faltantes 5 %', .05, 'f'), ('Faltantes 10 %', .1, 'f'), ('Faltantes 20 %', .2, 'f')]:
    Zp = Z.copy(); med = ((pre['imputador'].statistics_ - pre['escalador'].mean_) / pre['escalador'].scale_).astype('float32')
    q = Zp[col]; q = q + rng.normal(size=q.shape).astype('float32') * niv if tipo == 'r' else np.where(rng.random(q.shape) < niv, med, q); Zp[col] = q; Np = NIV
    if tipo == 'r': Np = NIV + rng.normal(size=NIV.shape).astype('float32') * niv
    else:
        mn = ((pre['imputador_nivel'].statistics_ - pre['escalador_nivel'].mean_) / pre['escalador_nivel'].scale_).astype('float32'); f_ = rng.random(NIV.shape) < niv; f_[:, -1] = False; Np = np.where(f_, mn, NIV)
    p = modelo.predict_proba(X(I['val'], Zp, Np))[:, 1]; rob.append(dict(escenario=nom, AP=AP(Y['val'], p), recall=float((p[Y['val'] == 1] >= u).mean()), alertas=float((p >= u).mean()))); print(rob[-1], flush=True)
rob = pd.DataFrame(rob); rob.to_csv(D / 'robustez.csv', index=False)

# XAI: caída de AP al permutar juntas las características de cada variable (validación, 3 repeticiones)
su = np.r_[np.flatnonzero(Y['val'] == 1), rng.choice(np.flatnonzero(Y['val'] == 0), 40000, replace=False)]; Xs = Xva[su]; ys = Y['val'][su]; b = AP(ys, modelo.predict_proba(Xs)[:, 1]); im = []
fN = 3 * nF + SP.shape[1]; grupos = {f: [j, j + nF, j + 2 * nF, fN + j] for j, f in enumerate(FEATS)}; k = 3 * nF
for s, cats in zip(ESPEC, pre['codificador'].categories_): grupos[s] = list(range(k, k + len(cats))); k += len(cats)
for f, c in grupos.items():
    v = []
    for _ in range(3):
        Xp = Xs.copy(); Xp[:, c] = Xs[rng.permutation(len(Xs))][:, c]; v.append(b - AP(ys, modelo.predict_proba(Xp)[:, 1]))
    im.append(dict(variable=f, caida_AP=np.mean(v), desv=np.std(v)))
im = pd.DataFrame(im).sort_values('caida_AP', ascending=False); im.to_csv(D / 'importancia.csv', index=False); print(im.head(12).to_string())

# Deriva: PSI de las diferencias, bordes fijados en train
ref, psi = {}, []
def calc(v, q):
    v = v[np.isfinite(v)]; a = np.histogram(v, [-np.inf, *q['bordes'], np.inf])[0] / len(v); e, a = np.maximum(q['frecuencias'], 1e-6), np.maximum(a, 1e-6); return float(((a - e) * np.log(a / e)).sum())
te_m = np.isin(VID, list(ids['test']))
for j, f in enumerate(FEATS):
    v = dif[es_tr, j]; v = v[np.isfinite(v)]; bo = np.unique(np.quantile(v, np.linspace(.1, .9, 9))); ref[f] = dict(bordes=bo.tolist(), frecuencias=(np.histogram(v, [-np.inf, *bo, np.inf])[0] / len(v)).tolist())
    psi.append(dict(variable=f, prueba_interna=calc(dif[te_m, j], ref[f]), prueba_oficial=calc(do[..., j].ravel(), ref[f])))
pd.DataFrame(psi).to_csv(D / 'psi.csv', index=False); (A / 'referencia_psi.json').write_text(json.dumps(ref), newline='\n')

# Contrato y modelo congelado
joblib.dump(modelo, A / 'modelo.joblib', compress=3)
(A / 'contrato.json').write_text(json.dumps(dict(version=1, modelo=n, configuracion=cfg, umbral=u, lecturas=N_LECTURAS, ventana=W, horizonte=H, max_faltantes=.2, costos=dict(FN=C_FN, FP=C_FP), variables=VARS, especificaciones=ESPEC,
    entrada='11 lecturas crudas consecutivas de un camión, ordenadas por time_step; null = faltante', salida=['puntaje', 'alerta'], objetivo=f'reparación del Componente X en <= {H} time_steps',
    semilla=SEED, versiones=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__)), indent=1, ensure_ascii=False), encoding='utf-8', newline='\n')

# Flota de demostración: 30 reparados y 90 sin reparación, elegidos al azar entre los de prueba
tv = pred.groupby('vehicle_id').agg(rep=('reparado', 'first'), n=('y', 'size'), pos=('y', 'max')).query('n >= 5')
f1 = rng.choice(tv[(tv.rep == 1) & (tv.pos == 1)].index, 30, replace=False); f0 = rng.choice(tv[tv.rep == 0].index, 90, replace=False); fl = sorted(map(int, [*f1, *f0]))
df[df.vehicle_id.isin(fl)].to_parquet(D / 'flota_lecturas.parquet', index=False); specs.loc[fl].join(tte).reset_index().to_csv(D / 'flota_camiones.csv', index=False)
def entrada(v, t):
    w = df[(df.vehicle_id == v) & (df.time_step <= t + .05)].tail(N_LECTURAS); return dict(vehicle_id=int(v), variables=VARS, time_step=w.time_step.round(1).tolist(), lecturas=[[None if np.isnan(a) else float(a) for a in q] for q in w[VARS].to_numpy()], especificaciones=specs.loc[v, ESPEC].to_dict())
q = pred[pred.vehicle_id.isin(fl)]; si = q[(q.y == 1) & (q.puntaje >= u)].sort_values('puntaje').iloc[-1]; no = q[(q.y == 0) & (q.reparado == 0)].sort_values('puntaje').iloc[len(q[(q.y == 0) & (q.reparado == 0)]) // 4]
for nom, f in (('valida_con_alerta', si), ('valida_sin_alerta', no)):
    e = entrada(int(f.vehicle_id), f.time_step); e['esperado'] = dict(puntaje=float(f.puntaje), alerta=int(f.puntaje >= u)); (E / f'{nom}.json').write_text(json.dumps(e))
e = entrada(int(no.vehicle_id), no.time_step); e['lecturas'] = e['lecturas'][:-1]; (E / 'invalida_faltan_lecturas.json').write_text(json.dumps(e))
(D / 'resultados.json').write_text(json.dumps(out, indent=1), encoding='utf-8', newline='\n')
hu = {f.relative_to(A).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(A.rglob('*')) if f.is_file() and f.name != 'manifest.json'}; (A / 'manifest.json').write_text(json.dumps(hu, indent=1), newline='\n')

# Paridad: el motor debe reproducir los puntajes calculados por lotes
from motor import Motor
m = Motor(); lat, difs = [], []
for f in q.sample(300, random_state=1).itertuples():
    e = entrada(f.vehicle_id, f.time_step); t0 = time.perf_counter(); p = m.predecir(e)['puntaje']; lat.append(1000 * (time.perf_counter() - t0)); difs.append(abs(p - f.puntaje))
print('paridad max', max(difs), 'latencia p50/p95', np.percentile(lat, [50, 95])); out['latencia_ms'] = dict(p50=float(np.median(lat)), p95=float(np.percentile(lat, 95)), n=300); out['paridad_max'] = float(max(difs))
(D / 'resultados.json').write_text(json.dumps(out, indent=1), encoding='utf-8', newline='\n')
