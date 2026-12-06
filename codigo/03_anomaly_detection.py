"""
03_anomaly_detection.py

Três detectores, independentes da clusterização (pipelines separados):
    Isolation Forest, Local Outlier Factor, One-Class SVM
com taxa de contaminação declarada a priori (5%).

(a) CONTRA A POPULAÇÃO: cada janela-usuário é pontuada pelos três; a
    sinalização final é a CONCORDÂNCIA de >= 2 dos 3 (proxy de confiança).
(b) CONTRA O PRÓPRIO HISTÓRICO: para cada usuário com >= 3 janelas, o escore
    do Isolation Forest da janela j é comparado à média/desvio das janelas
    anteriores do mesmo usuário (z-score); z > 2 = desvio da própria linha
    de base (mudança de regime).

Também gera:
    - matriz_contingencia_cluster_anomalia()
    - análise de sensibilidade: % de janelas sinalizadas para
      contaminação em {1%, 2%, 5%, 10%}
    - concordância par a par entre os três detectores

Uso:
    python 03_anomaly_detection.py ../dados/sports_features.csv ../dados/sports_features_clusters.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline

sys.path.insert(0, ".")
from importlib import import_module
_c = import_module("02_clustering")
preprocess, ID_COLS, SEED = _c.preprocess, _c.ID_COLS, _c.SEED

CONTAMINACAO = 0.05


def detectores(Xs, contaminacao):
    """Devolve dict nome -> (flag bool, escore 'quanto maior, mais anômalo')."""
    out = {}
    iso = IsolationForest(n_estimators=300, contamination=contaminacao, random_state=SEED).fit(Xs)
    out["IF"] = (iso.predict(Xs) == -1, -iso.score_samples(Xs))

    lof = LocalOutlierFactor(n_neighbors=30, contamination=contaminacao)
    out["LOF"] = (lof.fit_predict(Xs) == -1, -lof.negative_outlier_factor_)

    # One-Class SVM: kernel RBF aproximado (Nyström) + SGD -- versão escalável
    # do OC-SVM para n ~ 26 mil (o OC-SVM exato é O(n²) em memória)
    ocs = make_pipeline(Nystroem(gamma=1.0 / Xs.shape[1], n_components=400, random_state=SEED),
                        SGDOneClassSVM(nu=contaminacao, random_state=SEED)).fit(Xs)
    s = -ocs.decision_function(Xs)
    thr = np.quantile(s, 1 - contaminacao)
    out["OCSVM"] = (s >= thr, s)
    return out


def desvio_proprio_historico(df, escore_col="escore_IF", z_lim=2.0, min_janelas=3):
    """z-score do escore da janela j contra as janelas ANTERIORES do mesmo usuário."""
    df = df.sort_values(["AccountIdentifier", "janela"]).copy()
    g = df.groupby("AccountIdentifier")[escore_col]
    prev_mean = g.transform(lambda s: s.shift(1).expanding().mean())
    prev_std = g.transform(lambda s: s.shift(1).expanding().std(ddof=0))
    n_prev = g.cumcount()
    z = (df[escore_col] - prev_mean) / prev_std.replace(0, np.nan)
    df["z_proprio_historico"] = z.where(n_prev >= min_janelas - 1)
    df["desvio_proprio_historico"] = (df["z_proprio_historico"] > z_lim).fillna(False)
    return df


def matriz_contingencia_cluster_anomalia(cluster, flag, nome_cluster="cluster", nome_flag="sinalizada"):
    """Contagem de janelas-usuário cluster x sinalização. Não é matriz de confusão."""
    return pd.crosstab(pd.Series(cluster, name=nome_cluster), pd.Series(flag, name=nome_flag))


def main(features_path, clusters_path, cluster_col="cluster_kmeans"):
    base = features_path.replace(".csv", "")
    feat = pd.read_csv(features_path)
    clus = pd.read_csv(clusters_path)
    df = feat.merge(clus[ID_COLS + [cluster_col]], on=ID_COLS)
    _, Xs = preprocess(df[feat.columns])

    # ---- (a) população, três detectores, concordância
    det = detectores(Xs, CONTAMINACAO)
    for nome, (flag, score) in det.items():
        df[f"flag_{nome}"] = flag
        df[f"escore_{nome}"] = score
    df["n_detectores"] = df[["flag_IF", "flag_LOF", "flag_OCSVM"]].sum(axis=1)
    df["sinalizada"] = df["n_detectores"] >= 2
    print(f"Contaminação declarada = {CONTAMINACAO:.0%}")
    for nome in ["IF", "LOF", "OCSVM"]:
        print(f"  {nome:6s}: {df[f'flag_{nome}'].mean():.1%} das janelas")
    print(f"  concordância >= 2 de 3: {df['sinalizada'].mean():.1%} das janelas ({df['sinalizada'].sum():,})")
    print(f"  sinalizadas pelos 3: {(df['n_detectores'] == 3).mean():.1%}")

    # ---- (b) próprio histórico
    df = desvio_proprio_historico(df)
    elegiveis = df["z_proprio_historico"].notna()
    print(f"  desvio do próprio histórico (z>2, usuários com >= 3 janelas): "
          f"{df.loc[elegiveis, 'desvio_proprio_historico'].mean():.1%} de {elegiveis.sum():,} janelas elegíveis")

    # ---- perfil de alta intensidade = cluster com maior valor_total_depositado médio
    medias = df.groupby(cluster_col)["valor_total_depositado"].mean()
    alta = medias.idxmax()
    df["perfil"] = np.where(df[cluster_col] == alta, "Alta intensidade", "Baixa intensidade")

    taxa = df.groupby("perfil")["sinalizada"].mean()
    print("\nTaxa de sinalização por perfil:\n" + (taxa * 100).round(1).astype(str).add("%").to_string())
    print(f"  -> {taxa['Alta intensidade'] / taxa['Baixa intensidade']:.1f}x mais concentrada no perfil de alta intensidade")

    # perda financeira mediana (valor total depositado por janela) entre sinalizadas
    perda = df[df["sinalizada"]].groupby("perfil")["valor_total_depositado"].median()
    print("Valor depositado mediano (janelas sinalizadas):\n" + perda.round(0).to_string())
    if len(perda) == 2:
        print(f"  -> {perda['Alta intensidade'] / perda['Baixa intensidade']:.1f}x maior no perfil de alta intensidade")

    matriz_contingencia_cluster_anomalia(df["perfil"], df["sinalizada"]).to_csv(base + "_contingencia_cluster_x_anomalia.csv")

    # ---- concordância par a par
    conc = {}
    for a in ["IF", "LOF", "OCSVM"]:
        for b in ["IF", "LOF", "OCSVM"]:
            conc[(a, b)] = int((df[f"flag_{a}"] & df[f"flag_{b}"]).sum())
    pd.Series(conc).unstack().to_csv(base + "_concordancia_detectores.csv")

    # ---- sensibilidade
    rows = []
    for c in [0.01, 0.02, 0.05, 0.10]:
        d = detectores(Xs, c)
        n2 = (np.vstack([d[k][0] for k in d]).sum(0) >= 2)
        rows.append(dict(contaminacao=c, pct_IF=d["IF"][0].mean(), pct_LOF=d["LOF"][0].mean(),
                         pct_OCSVM=d["OCSVM"][0].mean(), pct_concordancia=n2.mean(), n_concordancia=int(n2.sum())))
        print(f"  sensibilidade: contaminação {c:.0%} -> concordância sinaliza {n2.mean():.1%} ({n2.sum():,} janelas)")
    pd.DataFrame(rows).to_csv(base + "_sensibilidade.csv", index=False)

    df.to_csv(base + "_anomalias.csv", index=False)
    print(f"\nResultado salvo em {base}_anomalias.csv")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Uso: python 03_anomaly_detection.py <features.csv> <clusters.csv> [coluna_cluster]")
        sys.exit(1)
    main(*sys.argv[1:4])
