"""
10_teste_nulo_votacao.py — teste nulo com a regra de votação (>= 2 de 3 detectores).
Compara a concentração de alertas no menor cluster K-Means (k=2) nos dados reais
e em bases nulas (permutação independente de cada atributo).
Uso: python 10_teste_nulo_votacao.py <pasta_dos_dados> [n_nulos]
"""
import sys, numpy as np, pandas as pd
from importlib import import_module
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline

D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
FEAT = ["valor_total_depositado","ticket_medio","n_depositos","depositos_por_dia_ativo","desvio_padrao_deposito","coef_variacao_deposito","escalada_deposito","horas_saque_para_deposito","prop_madrugada_utc","intervalo_medio_depositos_h","dias_ativos","taxa_recusa","divergencia_metodo","insistencia_pos_recusa"]
SEED, C = 42, 0.05
df = pd.read_csv(f"{D}/sports_features.csv")
Xs = StandardScaler().fit_transform(df[FEAT].astype(float).values)

def metrica(Z):
    lab = KMeans(2, n_init=10, random_state=SEED).fit_predict(Z)
    small = np.argmin(np.bincount(lab))
    fi = IsolationForest(n_estimators=300, contamination=C, random_state=SEED).fit(Z).predict(Z) == -1
    fl = LocalOutlierFactor(n_neighbors=30, contamination=C).fit_predict(Z) == -1
    ocs = make_pipeline(Nystroem(gamma=1.0/Z.shape[1], n_components=400, random_state=SEED),
                        SGDOneClassSVM(nu=C, random_state=SEED)).fit(Z)
    s = -ocs.decision_function(Z); fo = s >= np.quantile(s, 1 - C)
    out = []
    for nome, f in [("IF", fi), ("votacao 2/3", (fi.astype(int)+fl+fo) >= 2)]:
        a, b = f[lab == small].mean(), f[lab != small].mean()
        out.append((nome, a/b if b > 0 else np.inf, f.sum()))
    return out, (lab == small).mean()

r, p = metrica(Xs)
print("REAL:", [(n, round(x, 1), int(k)) for n, x, k in r], f"menor cluster {p:.1%}")
res = []
for s in range(N):
    rg = np.random.default_rng(1000 + s); Z = Xs.copy()
    for j in range(Z.shape[1]): Z[:, j] = rg.permutation(Z[:, j])
    res.append([x for _, x, _ in metrica(Z)[0]]); print(s, [round(v, 1) for v in res[-1]], flush=True)
res = np.array(res)
for i, n in enumerate(["IF", "votacao 2/3"]):
    print(f"NULO {n}: media {res[:,i].mean():.1f}x, min {res[:,i].min():.1f}, max {res[:,i].max():.1f}")
