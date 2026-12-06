"""
08_robustez_b.py — teste nulo e sensibilidade ao pré-processamento.

(1) concentração dos alertas do Isolation Forest no menor cluster K-Means,
    nos dados reais e em 20 bases nulas (permutação independente de cada atributo);
(2) silhueta para k = 2..8 com z-score simples e com log1p + z-score;
(3) ARI entre as partições k=2 obtidas com e sem log1p.

Requer as saídas de 01-03. Uso: python 08_robustez_b.py ../dados
"""
import numpy as np, pandas as pd, sys
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, adjusted_rand_score
D=sys.argv[1]
df=pd.read_csv(f"{D}/sports_features_anomalias.csv")
FEAT=["valor_total_depositado","ticket_medio","n_depositos","depositos_por_dia_ativo","desvio_padrao_deposito","coef_variacao_deposito","escalada_deposito","horas_saque_para_deposito","prop_madrugada_utc","intervalo_medio_depositos_h","dias_ativos","taxa_recusa","divergencia_metodo","insistencia_pos_recusa"]
X=df[FEAT].astype(float).values
Xs=StandardScaler().fit_transform(X)
def conc(Z,seed=42):
    lab=KMeans(2,n_init=10,random_state=seed).fit_predict(Z)
    small=np.argmin(np.bincount(lab))
    f=IsolationForest(n_estimators=300,contamination=0.05,random_state=seed).fit(Z).predict(Z)==-1
    return f[lab==small].mean()/f[lab!=small].mean(), (lab==small).mean()
r=conc(Xs); print(f"real: razao {r[0]:.1f}x, menor cluster {r[1]:.1%}")
nul=[]
for s in range(20):
    rg=np.random.default_rng(1000+s); Z=Xs.copy()
    for j in range(Z.shape[1]): Z[:,j]=rg.permutation(Z[:,j])
    nul.append(conc(Z))
nul=np.array(nul); print(f"nulo (20 embaralhamentos): razao media {nul[:,0].mean():.1f}x [min {nul[:,0].min():.1f}, max {nul[:,0].max():.1f}], menor cluster medio {nul[:,1].mean():.1%}")
# silhouette by k, raw z vs log1p
LOG=["valor_total_depositado","ticket_medio","n_depositos","depositos_por_dia_ativo","desvio_padrao_deposito","horas_saque_para_deposito","intervalo_medio_depositos_h"]
Xl=df[FEAT].astype(float).copy()
for c in LOG: Xl[c]=np.log1p(Xl[c].clip(lower=0))
for c in ["escalada_deposito","divergencia_metodo"]: Xl[c]=np.sign(Xl[c])*np.log1p(np.abs(Xl[c]))
Xls=StandardScaler().fit_transform(Xl)
for nome,Z in [("z-score",Xs),("log1p+z",Xls)]:
    out=[]
    for k in range(2,9):
        lab=KMeans(k,n_init=10,random_state=42).fit_predict(Z)
        out.append(round(silhouette_score(Z,lab,sample_size=8000,random_state=42),3))
    print(nome,"silhueta k=2..8:",out)
lab_raw=KMeans(2,n_init=10,random_state=42).fit_predict(Xs); lab_log=KMeans(2,n_init=10,random_state=42).fit_predict(Xls)
print("ARI particao k=2 z-score vs log1p:",round(adjusted_rand_score(lab_raw,lab_log),3), "prop menor log:",round(np.bincount(lab_log).min()/len(lab_log),3))
