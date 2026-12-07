"""
09_validacao_holdout.py — validação sem reutilizar atributos.

Refaz o K-Means (k=2) SEM taxa_recusa, insistencia_pos_recusa e divergencia_metodo
e testa se esses atributos, fora do agrupamento, diferem entre os perfis;
compara também a taxa de recusa entre perfis dentro de decis de volume depositado.

Uso: python 09_validacao_holdout.py ../dados/sports_features.csv
"""
import sys, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.stats import kruskal, mannwhitneyu
f=pd.read_csv(sys.argv[1])
ALL=["valor_total_depositado","ticket_medio","n_depositos","depositos_por_dia_ativo","desvio_padrao_deposito","coef_variacao_deposito","escalada_deposito","horas_saque_para_deposito","prop_madrugada_utc","intervalo_medio_depositos_h","dias_ativos","taxa_recusa","divergencia_metodo","insistencia_pos_recusa"]
OUT=["taxa_recusa","insistencia_pos_recusa","divergencia_metodo"]
IN=[c for c in ALL if c not in OUT]
full=KMeans(2,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(f[ALL]))
lab=KMeans(2,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(f[IN]))
hi=0 if f.loc[lab==0,"valor_total_depositado"].mean()>f.loc[lab==1,"valor_total_depositado"].mean() else 1
f["hi"]=(lab==hi)
print("clusters sem os 3 atributos: prop alta",round(f.hi.mean(),3),"ARI vs original",round(adjusted_rand_score(full,lab),3))
n=len(f)
for c in OUT:
    a=f.loc[f.hi,c]; b=f.loc[~f.hi,c]; H,p=kruskal(a,b); eps=(H-1)/(n-2)
    print(f"{c}: media alta {a.mean():.4f} baixa {b.mean():.4f} | mediana {a.median():.4f} {b.median():.4f} | H={H:.1f} p={p:.2e} eps2={eps:.3f}")
# controle por volume: decis de valor_total
f["dec"]=pd.qcut(f.valor_total_depositado.rank(method="first"),10,labels=False)
print("\ntaxa_recusa media por decil de volume (alta vs baixa), so decis com ambos >=30:")
for d,g in f.groupby("dec"):
    a=g.loc[g.hi,"taxa_recusa"]; b=g.loc[~g.hi,"taxa_recusa"]
    if len(a)>=30 and len(b)>=30:
        print(d, len(a), len(b), round(a.mean(),4), round(b.mean(),4), f"p={mannwhitneyu(a,b).pvalue:.1e}")
# correlacao parcial-ish: recusa vs volume overall
print("\nSpearman recusa x valor_total:", round(f[["taxa_recusa","valor_total_depositado"]].corr("spearman").iloc[0,1],3))
print("Spearman insistencia x valor_total:", round(f[["insistencia_pos_recusa","valor_total_depositado"]].corr("spearman").iloc[0,1],3))
