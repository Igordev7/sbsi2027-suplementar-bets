"""
02_clustering.py

Entrada: *_features.csv de 01 (uma linha por janela-usuário, 14 atributos).

Faz, nesta ordem:
  1. Pré-processamento único: padronização z-score.
     (USAR_LOG=True aplica log1p antes -- ver comentário no código.)
  2. Seleção de k: cotovelo (inércia) + Silhueta para k = 2..8.
  3. Algoritmos: K-Means, Hierárquico aglomerativo (Ward, em subamostra),
     GMM e DBSCAN -- este com eps calibrado por calibrar_eps_dbscan()
     (k-distance) E com o eps=0,8 não calibrado, para reportar os dois.
  4. Validade interna: Silhueta, Davies-Bouldin, Calinski-Harabasz.
  5. Estabilidade: bootstrap (30 reamostras) medindo ARI.
  6. Matriz de contingência entre algoritmos: matriz_contingencia_clusters().

Saídas (mesmo prefixo do CSV de entrada):
  *_clusters.csv      rótulos por janela-usuário para cada algoritmo
  *_selecao_k.csv     inércia e silhueta por k
  *_tabela4.csv       métricas por algoritmo
  *_bootstrap_ari.csv ARI de cada reamostra (K-Means e GMM)
  *_kdistance.png     gráfico k-distance com o eps escolhido
  *_contingencia_<a>_x_<b>.csv

Uso:
    python 02_clustering.py ../dados/sports_features.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                             davies_bouldin_score, calinski_harabasz_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ID_COLS = ["AccountIdentifier", "janela", "inicio_janela"]
LOG_COLS = ["valor_total_depositado", "ticket_medio", "n_depositos", "desvio_padrao_deposito",
            "horas_saque_para_deposito", "intervalo_medio_depositos_h", "dias_ativos", "depositos_por_dia_ativo"]
SEED = 42
SIL_SAMPLE = 10000   # silhueta em subamostra (n grande -> O(n²))


USAR_LOG = False   # : padronização z-score simples (escolha documentada).
                   # True = log1p antes do z-score: comprime a cauda e produz uma divisão
                   # ~50/50 (gradiente), em vez do perfil intenso minoritário (~20%).


def preprocess(feat: pd.DataFrame, usar_log: bool = USAR_LOG):
    X = feat.drop(columns=ID_COLS).astype(float).copy()
    if usar_log:
        for c in LOG_COLS:
            if c in X:
                X[c] = np.log1p(X[c].clip(lower=0))
        for c in ["escalada_deposito", "divergencia_metodo"]:
            if c in X:
                X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    Xs = StandardScaler().fit_transform(X)
    return X, Xs


def sil(Xs, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2:
        return float("nan")
    return float(silhouette_score(Xs[mask], labels[mask], sample_size=min(SIL_SAMPLE, mask.sum()), random_state=SEED))


def internos(Xs, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2:
        return dict(silhueta=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return dict(silhueta=sil(Xs, labels),
                davies_bouldin=float(davies_bouldin_score(Xs[mask], labels[mask])),
                calinski_harabasz=float(calinski_harabasz_score(Xs[mask], labels[mask])))


def selecionar_k(Xs, ks=range(2, 9)):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        rows.append(dict(k=k, inercia=float(km.inertia_), silhueta=sil(Xs, km.labels_)))
        print(f"    k={k}: inércia={km.inertia_:,.0f}  silhueta={rows[-1]['silhueta']:.3f}")
    return pd.DataFrame(rows)


def calibrar_eps_dbscan(Xs, min_samples=10, out_png=None):
    """Gráfico k-distance: ordena a distância ao k-ésimo vizinho e
    escolhe eps no 'cotovelo' (ponto de máxima distância à reta que liga os
    extremos da curva)."""
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Xs)
    d = np.sort(nn.kneighbors(Xs)[0][:, -1])
    # Leitura automática do cotovelo: a curva sobe abruptamente na cauda, e o
    # ponto de máxima curvatura (método da corda) cai tarde demais (eps~3,2 ->
    # um único cluster). Usamos o início da subida = percentil 90 da curva
    # (~10% das janelas acima do eps), que na base de esportes dá eps~1,6.
    eps = float(np.quantile(d, 0.90))
    if out_png:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(d, color="#2a78d6", lw=1.6)
        ax.axhline(eps, color="#898781", lw=1.1, linestyle=(0, (5, 3)))
        ax.text(0, eps, f"  eps calibrado = {eps:.2f}", va="bottom", fontsize=9, color="#52514e")
        ax.set_xlabel("janelas-usuário ordenadas")
        ax.set_ylabel(f"distância ao {min_samples}º vizinho")
        ax.set_title("k-distance plot para calibração do DBSCAN", loc="left", fontsize=10.5, weight="bold")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
    return eps


def bootstrap_ari(Xs, fit_predict, n_boot=30, frac=0.8, seed=SEED, out_csv=None, nome=""):
    """ARI entre a partição de cada reamostra (com reposição) e a partição da
    base completa, nos índices amostrados."""
    rng = np.random.default_rng(seed)
    n = Xs.shape[0]
    full = fit_predict(Xs, seed)
    aris = []
    for i in range(n_boot):
        idx = np.unique(rng.choice(n, size=int(n * frac), replace=True))
        lab = fit_predict(Xs[idx], seed + i)
        aris.append(adjusted_rand_score(full[idx], lab))
    aris = np.array(aris)
    print(f"    bootstrap {nome}: ARI médio={aris.mean():.3f} ± {aris.std():.3f} (mín {aris.min():.3f})")
    if out_csv:
        pd.DataFrame({"reamostra": np.arange(1, n_boot + 1), "ari": aris}).to_csv(out_csv, index=False)
    return aris


def matriz_contingencia_clusters(labels_a, labels_b, nome_a="A", nome_b="B"):
    """Contagem de janelas-usuário cruzando os clusters de dois algoritmos. NÃO é matriz de confusão: não há rótulo verdadeiro."""
    return pd.crosstab(pd.Series(labels_a, name=nome_a), pd.Series(labels_b, name=nome_b))


def run_all(path: str, k_final: int | None = None):
    base = path.replace(".csv", "")
    feat = pd.read_csv(path)
    X, Xs = preprocess(feat)
    print(f"{path}: {Xs.shape[0]:,} janelas-usuário, {Xs.shape[1]} atributos")

    # ---- seleção de k
    print("  Seleção de k (cotovelo + silhueta):")
    sel = selecionar_k(Xs)
    sel.to_csv(base + "_selecao_k.csv", index=False)
    if k_final is None:
        # regra de parcimônia: o MENOR k cuja silhueta fica a <= 0,02 da máxima
        # (a curva é quase plana; sem isso, k alto vence por diferença irrelevante)
        tol = 0.02
        ok = sel[sel["silhueta"] >= sel["silhueta"].max() - tol]
        k_final = int(ok["k"].min())
    print(f"  k escolhido = {k_final}  (menor k com silhueta a <= 0,02 da máxima)")

    labels, t4 = {}, []

    def km_fp(Xa, s):
        return KMeans(n_clusters=k_final, n_init=10, random_state=s).fit_predict(Xa)

    def gmm_fp(Xa, s):
        return GaussianMixture(n_components=k_final, random_state=s, n_init=3).fit(Xa).predict(Xa)

    # ---- K-Means
    labels["kmeans"] = km_fp(Xs, SEED)
    m = internos(Xs, labels["kmeans"])
    a = bootstrap_ari(Xs, km_fp, out_csv=base + "_bootstrap_ari.csv", nome="K-Means")
    t4.append(dict(algoritmo=f"K-Means (k={k_final})", **m, ari_media=a.mean(), ari_dp=a.std()))

    # ---- Hierárquico (Ward) em subamostra estratificada -> rótulos propagados por centróide
    rng = np.random.default_rng(SEED)
    sub = rng.choice(Xs.shape[0], size=min(6000, Xs.shape[0]), replace=False)
    hc = AgglomerativeClustering(n_clusters=k_final, linkage="ward").fit(Xs[sub])
    cent = np.vstack([Xs[sub][hc.labels_ == c].mean(0) for c in range(k_final)])
    labels["hierarquico"] = np.argmin(((Xs[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
    m = internos(Xs, labels["hierarquico"])
    t4.append(dict(algoritmo=f"Hierárquico aglomerativo (Ward, k={k_final})", **m, ari_media=np.nan, ari_dp=np.nan))

    # ---- GMM
    labels["gmm"] = gmm_fp(Xs, SEED)
    m = internos(Xs, labels["gmm"])
    a = bootstrap_ari(Xs, gmm_fp, out_csv=base + "_bootstrap_ari_gmm.csv", nome="GMM")
    t4.append(dict(algoritmo=f"GMM (k={k_final})", **m, ari_media=a.mean(), ari_dp=a.std()))

    # ---- DBSCAN: não calibrado (eps=0,8) e calibrado (k-distance)
    for nome, eps in [("nao_calibrado", 0.8), ("calibrado", calibrar_eps_dbscan(Xs, 10, base + "_kdistance.png"))]:
        db = DBSCAN(eps=eps, min_samples=10).fit(Xs)
        lab = db.labels_
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        ruido = float((lab == -1).mean())
        labels[f"dbscan_{nome}"] = lab
        m = internos(Xs, lab)
        t4.append(dict(algoritmo=f"DBSCAN (eps={eps:.2f}, {nome.replace('_', ' ')}; {n_cl} clusters, {ruido:.1%} ruído)",
                       **m, ari_media=np.nan, ari_dp=np.nan))
        print(f"    DBSCAN {nome}: eps={eps:.2f}, {n_cl} clusters, {ruido:.1%} ruído, silhueta={m['silhueta']:.3f}")

    t4 = pd.DataFrame(t4)
    t4.to_csv(base + "_tabela4.csv", index=False)
    print("\n  Tabela 4:\n" + t4.round(3).to_string(index=False))

    # ---- ARI e contingência entre algoritmos
    print("\n  ARI entre algoritmos:")
    for a_, b_ in [("kmeans", "gmm"), ("kmeans", "hierarquico"), ("kmeans", "dbscan_calibrado")]:
        print(f"    {a_} vs {b_}: ARI = {adjusted_rand_score(labels[a_], labels[b_]):.3f}")
        matriz_contingencia_clusters(labels[a_], labels[b_], a_, b_).to_csv(base + f"_contingencia_{a_}_x_{b_}.csv")

    out = feat[ID_COLS].copy()
    for nome, lab in labels.items():
        out[f"cluster_{nome}"] = lab
    out.to_csv(base + "_clusters.csv", index=False)
    print(f"\n  Rótulos salvos em {base}_clusters.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python 02_clustering.py <features.csv> [--k 2]")
        sys.exit(1)
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else None
    run_all(sys.argv[1], k)
