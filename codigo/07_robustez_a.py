"""
07_robustez_a.py — análises de robustez solicitadas na revisão.

(1) desvio do próprio histórico x alertas populacionais (sobreposição);
(2) Kruskal-Wallis com tamanho de efeito (épsilon²), por janela e por cliente;
(3) subamostragem de CLIENTES sem reposição (200 x 80% dos clientes), não janelas;
(4) concentração dos alertas do Isolation Forest no cluster de alta intensidade.

Requer as saídas de 01-03. Uso: python 07_robustez_a.py ../dados
"""
import numpy as np, pandas as pd, sys
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.stats import kruskal
D = sys.argv[1]
df = pd.read_csv(f"{D}/sports_features_anomalias.csv")
ID = ["AccountIdentifier","janela","inicio_janela"]
FEAT = ["valor_total_depositado","ticket_medio","n_depositos","depositos_por_dia_ativo","desvio_padrao_deposito","coef_variacao_deposito","escalada_deposito","horas_saque_para_deposito","prop_madrugada_utc","intervalo_medio_depositos_h","dias_ativos","taxa_recusa","divergencia_metodo","insistencia_pos_recusa"]
print("janelas", len(df), "clientes", df.AccountIdentifier.nunique())
# (1) per-user history
el = df.z_proprio_historico.notna()
print("\n[1] desvio proprio historico: elegiveis", el.sum(), "sinalizadas", df.loc[el,"desvio_proprio_historico"].sum(),
      f"({df.loc[el,'desvio_proprio_historico'].mean():.1%})")
ct = pd.crosstab(df.loc[el,"desvio_proprio_historico"], df.loc[el,"sinalizada"])
print(ct)
print(df.loc[el].groupby("perfil")["desvio_proprio_historico"].mean())
# (2) Kruskal effect sizes epsilon^2
print("\n[2] Kruskal-Wallis + epsilon^2 (por janela)")
n = len(df); k = df.cluster_kmeans.nunique()
rows=[]
for c in FEAT:
    g=[df.loc[df.cluster_kmeans==v,c].values for v in sorted(df.cluster_kmeans.unique())]
    H,p=kruskal(*g); eps=(H-k+1)/(n-k)
    rows.append((c,round(H,2),p,round(eps,3)))
print(pd.DataFrame(rows,columns=["atributo","H","p","eps2"]).to_string(index=False))
# Kruskal at customer level: mean per customer, cluster = majority
cust = df.groupby("AccountIdentifier").agg({**{c:"mean" for c in FEAT}, "cluster_kmeans":lambda s:s.mode().iloc[0]})
nc=len(cust); rows=[]
for c in FEAT:
    g=[cust.loc[cust.cluster_kmeans==v,c].values for v in sorted(cust.cluster_kmeans.unique())]
    H,p=kruskal(*g); rows.append((c,round(H,2),p,round((H-1)/(nc-2),3)))
print("\n[2b] nivel cliente (media por cliente, cluster majoritario), n=",nc)
print(pd.DataFrame(rows,columns=["atributo","H","p","eps2"]).to_string(index=False))
# (3) subamostragem por cliente (sem reposição)
X = df[FEAT].astype(float).values
Xs = StandardScaler().fit_transform(X)
full = KMeans(2,n_init=10,random_state=42).fit_predict(Xs)
rng=np.random.default_rng(42); clientes=df.AccountIdentifier.values; uc=np.unique(clientes)
aris=[]
for i in range(200):
    sel=rng.choice(uc,size=int(len(uc)*0.8),replace=False)
    m=np.isin(clientes,sel)
    lab=KMeans(2,n_init=10,random_state=42+i).fit_predict(Xs[m])
    aris.append(adjusted_rand_score(full[m],lab))
print(f"\n[3] subamostragem por CLIENTE (200x80% clientes): ARI {np.mean(aris):.3f} ± {np.std(aris):.3f} min {np.min(aris):.3f}")
# (4) null model: shuffle each column independently
def conc(Xs_, seed):
    lab=KMeans(2,n_init=10,random_state=seed).fit_predict(Xs_)
    hi = 0 if Xs_[lab==0,0].mean()>Xs_[lab==1,0].mean() else 1
    iso=IsolationForest(n_estimators=300,contamination=0.05,random_state=seed).fit(Xs_)
    f=iso.predict(Xs_)==-1
    r_hi=f[lab==hi].mean(); r_lo=f[lab!=hi].mean()
    return r_hi, r_lo, r_hi/max(r_lo,1e-9), (lab==hi).mean()
print("\n[4] concentracao IF x KMeans (real):", conc(Xs,42))
res=[]
for s in range(5):
    Xsh=Xs.copy()
    r=np.random.default_rng(100+s)
    for j in range(Xsh.shape[1]): Xsh[:,j]=r.permutation(Xsh[:,j])
    res.append(conc(Xsh,42))
print("    nulo (colunas embaralhadas, 5x):"); [print("   ",tuple(round(v,3) for v in x)) for x in res]
# silhouette by k on log-scaled
