"""M05-M11: ventanas, 2 ML + 2 DL con tres configuraciones, selección en validación y prueba final.

Uso: python entrenamiento/entrenar.py CARPETA_CSV_TRAIN CARPETA_TRABAJO
Selección: AP de validación. La prueba final se hace aparte, una sola vez, en evaluar.py.
"""
import hashlib, json, platform, shutil, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from motor import A, N_LECTURAS, W, log_nivel, normalizar, resumir

TR = Path(sys.argv[1])
SEED, H, PASO_NEG = 42, 24, 5
# Promedios de la matriz de costos publicada con el dataset:
# FN = media(300, 400, 500) (clases 2-4 predichas como 0); FP = media(8, 9, 10) (clase 0 predicha como 2-4).
C_FN, C_FP = 400, 9
np.random.seed(SEED); torch.manual_seed(SEED)
D = R / 'datos'; inicio = time.time()
def log(*a): print(f'[{time.time() - inicio:6.0f}s]', *a, flush=True)

# ---------- datos (misma lógica que M01-M04)
def leer(ruta):
    cab = pd.read_csv(ruta, nrows=0).columns
    v = [c for c in cab if c not in ('vehicle_id', 'time_step')]
    d = pd.read_csv(ruta, dtype={c: 'float32' for c in v} | {'vehicle_id': 'int32', 'time_step': 'float64'})
    return d.sort_values(['vehicle_id', 'time_step']).reset_index(drop=True), v
df, VARS = leer(TR / 'train_operational_readouts.csv')
tte = pd.read_csv(TR / 'train_tte.csv'); specs = pd.read_csv(TR / 'train_specifications.csv')
ESPEC = [c for c in specs if c.startswith('Spec_')]; FEATS = VARS + ['dt']
pd.DataFrame({'variable': VARS, 'faltantes_%': 100 * df[VARS].isna().mean().to_numpy()}).to_csv(D / 'faltantes.csv', index=False)
tte.assign(lecturas=tte.vehicle_id.map(df.groupby('vehicle_id').size())).to_csv(D / 'duracion_estudio.csv', index=False)
m = df[['vehicle_id', 'time_step']].merge(tte, on='vehicle_id', how='left', validate='many_to_one')
rul = (m.length_of_study_time_step - m.time_step).to_numpy(); rep = m.in_study_repair.to_numpy() == 1
y = (rep & (rul <= H)).astype('int8')
ok = rep | (rul > H)                                 # sin lecturas finales de camiones censurados
df = df[ok].reset_index(drop=True); y = y[ok]; rul = rul[ok]
veh = tte[['vehicle_id', 'in_study_repair']]
tr, resto = train_test_split(veh, test_size=.4, random_state=SEED, stratify=veh.in_study_repair)
va, te = train_test_split(resto, test_size=.5, random_state=SEED, stratify=resto.in_study_repair)
ids = {k: set(map(int, v.vehicle_id)) for k, v in zip(['train', 'val', 'test'], [tr, va, te])}
parte = df.vehicle_id.map({i: k for k, s in ids.items() for i in s}).to_numpy()

def diferencias(d):
    v = d.vehicle_id.to_numpy(); x = np.empty((len(d), len(FEATS)), 'float32')
    x[1:, :-1] = np.diff(d[VARS].to_numpy('float32'), axis=0); x[1:, -1] = np.diff(d.time_step.to_numpy())
    x[np.r_[True, v[1:] != v[:-1]]] = np.nan
    return x
dif = diferencias(df); es_tr = parte == 'train'
imp = SimpleImputer(strategy='median').fit(pd.DataFrame(dif[es_tr], columns=FEATS))
esc = StandardScaler().fit(imp.transform(pd.DataFrame(dif[es_tr], columns=FEATS)))
cod = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(specs[specs.vehicle_id.isin(ids['train'])][ESPEC])
Z = normalizar(dif, imp, esc, FEATS)
def tabla_spec(s): return pd.DataFrame(cod.transform(s[ESPEC]).astype('float32'), index=s.vehicle_id)
SP = tabla_spec(specs)
niv = log_nivel(df[VARS].to_numpy('float32'), df.time_step.to_numpy())
imp_n = SimpleImputer(strategy='median').fit(pd.DataFrame(niv[es_tr], columns=FEATS))
esc_n = StandardScaler().fit(imp_n.transform(pd.DataFrame(niv[es_tr], columns=FEATS)))
NIV = normalizar(niv, imp_n, esc_n, FEATS); del niv
VID = df.vehicle_id.to_numpy(); NS = SP.shape[1] + len(FEATS)
def fijas(fin): return np.concatenate([SP.loc[VID[fin]].to_numpy(), NIV[fin]], axis=1)   # especificaciones + nivel acumulado
log('datos', df.shape, {k: len(v) for k, v in ids.items()})

# ---------- ventanas: 11 lecturas crudas = 10 diferencias reales
pos = df.groupby('vehicle_id').cumcount().to_numpy(); posible = pos >= N_LECTURAS - 1
def elegir(k, desfase=0):
    s = posible & (parte == k)
    if k == 'train': s &= (y == 1) | ((pos - desfase) % PASO_NEG == 0)
    return np.flatnonzero(s)
REL = np.arange(-W + 1, 1)
def ml(fin):
    return np.concatenate([np.concatenate([resumir(Z[f[:, None] + REL]) for f in np.array_split(fin, max(1, len(fin) // 10000))]),
                           fijas(fin)], axis=1)
I = {k: elegir(k) for k in ids}; Y = {k: y[i] for k, i in I.items()}
res = pd.DataFrame([{'particion': k, 'camiones': len(ids[k]), 'camiones_con_ventana': int(df.vehicle_id.iloc[i].nunique()),
                     'ventanas': len(i), 'positivas': int(Y[k].sum()), 'positivas_%': 100 * Y[k].mean()} for k, i in I.items()])
res.to_csv(D / 'particiones_resumen.csv', index=False); log('\n' + res.to_string())
Xtr, Xva = ml(I['train']), ml(I['val'])

# ---------- evaluación
def en_umbral(y_, p, u):
    z = p >= u; fn = int(((~z) & (y_ == 1)).sum()); fp = int((z & (y_ == 0)).sum()); tp = int((z & (y_ == 1)).sum()); tn = len(y_) - fn - fp - tp
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(umbral=float(u), FN=fn, FP=fp, TP=tp, TN=tn, recall=rc, precision=pr, F1=2 * pr * rc / max(pr + rc, 1e-12), J=C_FN * fn + C_FP * fp)
def rejilla(y_, p, n=200):
    us = np.unique(np.quantile(p, np.linspace(0, 1, n + 1))); return pd.DataFrame([en_umbral(y_, p, u) for u in us])
def mejor(y_, p): return rejilla(y_, p).sort_values(['J', 'FN']).iloc[0].to_dict()
def resumen(y_, p, u): return dict(AP=AP(y_, p), ROC_AUC=roc_auc_score(y_, p), **en_umbral(y_, p, u))

# ---------- redes
class CNN1D(nn.Module):
    def __init__(s, f, e, h):
        super().__init__(); s.c = nn.Sequential(nn.Conv1d(f, h, 3, padding=1), nn.ReLU(), nn.Conv1d(h, h, 3, padding=1), nn.ReLU())
        s.o = nn.Sequential(nn.Dropout(.2), nn.Linear(2 * h + e, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, e): q = s.c(x.transpose(1, 2)); return s.o(torch.cat([q.mean(2), q.amax(2), e], 1)).squeeze(1)
class LSTM(nn.Module):
    def __init__(s, f, e, h):
        super().__init__(); s.r = nn.LSTM(f, h, batch_first=True); s.o = nn.Sequential(nn.Dropout(.2), nn.Linear(h + e, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, e): q, _ = s.r(x); return s.o(torch.cat([q[:, -1], e], 1)).squeeze(1)
Zt = torch.from_numpy(Z); RELt = torch.from_numpy(REL)
Et = {k: torch.from_numpy(fijas(I[k])) for k in ('train', 'val')}; It = {k: torch.from_numpy(I[k]) for k in ('train', 'val')}
yt = torch.from_numpy(Y['train'].astype('float32'))
def prob_red(m_, k):
    m_.eval()
    with torch.no_grad(): return np.concatenate([torch.sigmoid(m_(Zt[It[k][i:i + 8192, None] + RELt], Et[k][i:i + 8192])).numpy() for i in range(0, len(It[k]), 8192)])
def entrenar_red(clase, h, lr):
    torch.manual_seed(SEED); m_ = clase(len(FEATS), NS, h); op = torch.optim.AdamW(m_.parameters(), lr=lr, weight_decay=1e-3)
    perd = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((yt == 0).sum() / yt.sum()) ** .5)); hist, best, sin = [], (-1, None), 0
    for ep in range(1, 16):
        m_.train(); tot = 0
        for b in torch.randperm(len(yt)).split(512):
            op.zero_grad(); l = perd(m_(Zt[It['train'][b][:, None] + RELt], Et['train'][b]), yt[b]); l.backward(); op.step(); tot += l.item() * len(b)
        a = AP(Y['val'], prob_red(m_, 'val')); hist.append(dict(epoca=ep, perdida_train=tot / len(yt), AP_val=a))
        if a > best[0] + 1e-4: best, sin = (a, {k: v.clone() for k, v in m_.state_dict().items()}), 0
        else:
            sin += 1
            if sin == 4: break
    m_.load_state_dict(best[1]); return m_, hist

# ---------- 4 modelos x 3 configuraciones
def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=400))
def hgb(h, l, n, s=SEED): return HistGradientBoostingClassifier(max_leaf_nodes=h, learning_rate=l, max_iter=n, l2_regularization=5., min_samples_leaf=60, max_features=.3, early_stopping=False, random_state=s)
conf = {'LogisticRegression': [dict(C=.001), dict(C=.01), dict(C=.1)],
        'HistGradientBoosting': [dict(h=7, l=.05, n=300), dict(h=15, l=.05, n=300), dict(h=15, l=.02, n=500)],
        'CNN1D': [dict(h=16, lr=1e-3), dict(h=32, lr=1e-3), dict(h=32, lr=3e-4)],
        'LSTM': [dict(h=16, lr=1e-3), dict(h=32, lr=1e-3), dict(h=32, lr=3e-4)]}
filas, fin, P = [], {}, {}
for nombre, cs in conf.items():
    for c in cs:
        t0 = time.time(); hist = None
        if nombre in ('CNN1D', 'LSTM'): mod, hist = entrenar_red({'CNN1D': CNN1D, 'LSTM': LSTM}[nombre], **c); p = prob_red(mod, 'val')
        else: mod = (lr if nombre == 'LogisticRegression' else hgb)(**c).fit(Xtr, Y['train']); p = mod.predict_proba(Xva)[:, 1]
        a = AP(Y['val'], p); filas.append(dict(modelo=nombre, configuracion=json.dumps(c), AP_val=a, segundos=round(time.time() - t0, 1))); log(filas[-1])
        if nombre not in fin or a > fin[nombre][0]: fin[nombre] = (a, mod, c, hist, filas[-1]['segundos']); P[nombre] = p
pd.DataFrame(filas).to_csv(D / 'configuraciones.csv', index=False)
comp, curvas, rejas = [], [], []
for n, (a, mod, c, hist, seg) in fin.items():
    u = mejor(Y['val'], P[n])['umbral']; comp.append(dict(modelo=n, familia='DL' if hist else 'ML', **resumen(Y['val'], P[n], u), segundos=seg))
    pr, rc, _ = precision_recall_curve(Y['val'], P[n]); q = np.linspace(0, len(pr) - 1, 400).astype(int); curvas.append(pd.DataFrame(dict(modelo=n, recall=rc[q], precision=pr[q])))
    rejas.append(rejilla(Y['val'], P[n]).assign(modelo=n))
    if hist: pd.DataFrame(hist).to_csv(D / f'historial_{n}.csv', index=False); torch.save(mod.state_dict(), A / f'modelos/{n}.pt')
    else: joblib.dump(mod, A / f'modelos/{n}.joblib', compress=3)
comp = pd.DataFrame(comp).sort_values('AP', ascending=False); comp.to_csv(D / 'comparacion_modelos.csv', index=False); log('\n' + comp.to_string())
pd.concat(curvas).to_csv(D / 'curvas_pr.csv', index=False); pd.concat(rejas).to_csv(D / 'umbrales.csv', index=False)
joblib.dump(dict(fin={k: (v[0], None if v[3] else v[1], v[2]) for k, v in fin.items()}, P=P, Y=Y, I=I, comp=comp), Path(sys.argv[2]) / 'estado.joblib')
np.savez(Path(sys.argv[2]) / 'arr.npz', Z=Z, dif=dif, NIV=NIV, rul=rul, y=y, pos=pos); df.to_pickle(Path(sys.argv[2]) / 'df.pkl')
joblib.dump(dict(imputador=imp, escalador=esc, codificador=cod, imputador_nivel=imp_n, escalador_nivel=esc_n), A / 'preprocesador.joblib')
joblib.dump(dict(ids=ids, VARS=VARS, ESPEC=ESPEC), Path(sys.argv[2]) / 'meta.joblib'); log('listo')
