"""
04_validation_stats.py

Testa se os atributos comportamentais (por janela-usuário) diferenciam
significativamente os clusters (Kruskal-Wallis, como documentado: "12 de 14 atributos
significativos, p < 0.05").

Uso:
    python 04_validation_stats.py ../dados/sports_features.csv ../dados/sports_features_clusters.csv
"""
import sys
import pandas as pd
from scipy.stats import kruskal


def main(features_path: str, clusters_path: str, cluster_col: str = "cluster_kmeans", alpha: float = 0.05):
    feat = pd.read_csv(features_path)
    clust = pd.read_csv(clusters_path)
    ID_COLS = ["AccountIdentifier", "janela", "inicio_janela"]
    df = feat.merge(clust[ID_COLS + [cluster_col]], on=ID_COLS)

    attrs = [c for c in feat.columns if c not in ID_COLS]
    grupos = df[cluster_col].unique()

    sig = 0
    linhas = []
    print(f"Kruskal-Wallis por atributo (clusters = {cluster_col}, alpha = {alpha}):\n")
    for a in attrs:
        amostras = [df.loc[df[cluster_col] == g, a].dropna() for g in grupos]
        amostras = [s for s in amostras if len(s) > 0]
        if len(amostras) < 2:
            continue
        stat, p = kruskal(*amostras)
        marca = "significativo" if p < alpha else "n.s."
        if p < alpha:
            sig += 1
        linhas.append({"atributo": a, "H": stat, "p": p, "significativo": p < alpha})
        print(f"  {a:28s} H={stat:8.2f}  p={p:.4g}  ({marca})")

    print(f"\n{sig} de {len(attrs)} atributos diferenciam significativamente os clusters (p < {alpha})")

    out_csv = features_path.replace(".csv", "_kruskal.csv")
    pd.DataFrame(linhas).to_csv(out_csv, index=False)
    print(f"Tabela salva em {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print("Uso: python 04_validation_stats.py <features.csv> <clusters.csv> [coluna_cluster]")
        sys.exit(1)
    main(*sys.argv[1:])
