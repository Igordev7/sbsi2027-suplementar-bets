"""
05_graficos_resultados.py

Lê as saídas reais de 01/02/03/04 e salva, em ../resultados/figuras/:

  histogramas_correlacao.png  histogramas + matriz de correlação (Spearman)
  cotovelo_silhueta.png       inércia x k e silhueta x k
  perfil_clusters.png         coordenadas paralelas (média padronizada por cluster)
  escore_concordancia_detectores.png     distribuição do escore IF + concordância IF/LOF/OC-SVM
  series_temporais_escore.png        escore de anomalia no tempo, usuários exemplares
  contingencia_algoritmos.png matriz de contingência K-Means x GMM / x Hierárquico
  contingencia_cluster_anomalia.png cluster x sinalização
  tabela4_algoritmos.csv / tabela5_perfis.csv / kruskal.csv / sensibilidade.csv

Paleta: categórica em ordem fixa, sequencial azul, divergente azul<->vermelho.

Uso:
    python 05_graficos_resultados.py ../dados/sports_features.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
C_BAIXA, C_ALTA = "#2a78d6", "#eb6834"      # slots categóricos 1 e 2 (ordem fixa)
C3, C4 = "#1baf7a", "#eda100"               # slots 3 e 4 (usados só nos gráficos de anomalia)
CRITICAL = "#d03b3b"
BLUE = "#2a78d6"
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ec835a", "#d03b3b"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": BASELINE, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.facecolor": SURFACE, "figure.facecolor": "white",
})

ID_COLS = ["AccountIdentifier", "janela", "inicio_janela"]
PERFIS = ["Baixa intensidade", "Alta intensidade"]
CORES = {"Baixa intensidade": C_BAIXA, "Alta intensidade": C_ALTA}
NOMES = {
    "valor_total_depositado": "Valor total depositado", "ticket_medio": "Ticket médio",
    "n_depositos": "Nº de depósitos", "depositos_por_dia_ativo": "Depósitos por dia ativo",
    "desvio_padrao_deposito": "Desvio-padrão do depósito", "coef_variacao_deposito": "Coef. de variação",
    "escalada_deposito": "Escalada (inclinação)", "horas_saque_para_deposito": "Horas saque → depósito",
    "prop_madrugada_utc": "Prop. madrugada (UTC)", "intervalo_medio_depositos_h": "Intervalo entre depósitos (h)",
    "dias_ativos": "Dias ativos", "taxa_recusa": "Taxa de recusa",
    "divergencia_metodo": "Divergência de método (L1−L2)", "insistencia_pos_recusa": "Insistência pós-recusa",
}


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color=BASELINE)


def titulo(ax_or_fig, t, sub=None, ax=None):
    if ax is None:
        ax_or_fig.suptitle(t, x=0.01, y=0.99, ha="left", va="top", fontsize=11.5, weight="bold", color=INK)
        if sub:
            ax_or_fig.text(0.01, 0.945, sub, fontsize=8, color=MUTED, va="top")
    else:
        ax.set_title(t, loc="left", fontsize=11.5, weight="bold", color=INK, pad=24)
        if sub:
            ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=8, color=MUTED)


def fmt(n):
    return f"{n:,}".replace(",", ".")


# ----------------------------------------------------------------------
def fig04(feat, out):
    attrs = [c for c in feat.columns if c not in ID_COLS]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(4, 7, left=0.13, right=0.97, top=0.90, bottom=0.13, hspace=0.75, wspace=0.35)
    for i, c in enumerate(attrs):
        ax = fig.add_subplot(gs[i // 7 * 2 // 2 if False else i // 7, i % 7])
        x = feat[c].astype(float)
        log = (x.min() >= 0) and (x.max() > 10) and (x.max() > 50 * max(x.median(), 1e-9))
        if log:
            ax.hist(np.log10(x + 1), bins=30, color=BLUE, edgecolor="white", linewidth=0.4)
            ax.set_xlabel("log10(x + 1)", fontsize=7, color=MUTED)
        else:
            ax.hist(x, bins=30, color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_title(NOMES.get(c, c), fontsize=7.6, loc="left", color=INK, pad=4)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=7)
    # correlação (Spearman: robusta às caudas)
    axc = fig.add_subplot(gs[2:4, 0:7])
    corr = feat[attrs].corr(method="spearman")
    im = axc.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    axc.set_xticks(range(len(attrs)))
    axc.set_xticklabels([NOMES.get(a, a) for a in attrs], rotation=35, ha="right", fontsize=7.5)
    axc.set_yticks(range(len(attrs)))
    axc.set_yticklabels([NOMES.get(a, a) for a in attrs], fontsize=7.5)
    for i in range(len(attrs)):
        for j in range(len(attrs)):
            v = corr.values[i, j]
            axc.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                     fontsize=6.3, color="white" if abs(v) > 0.55 else INK)
    for s in ["top", "right", "left", "bottom"]:
        axc.spines[s].set_visible(False)
    axc.tick_params(length=0)
    cb = fig.colorbar(im, ax=axc, fraction=0.02, pad=0.01)
    cb.set_label("correlação de Spearman", fontsize=8, color=INK2)
    cb.outline.set_visible(False)
    titulo(fig, "Distribuição e correlação dos atributos comportamentais",
           f"{fmt(len(feat))} janelas-usuário de 30 dias · histogramas em log10 quando a cauda é longa · correlação de Spearman")
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig05(sel, k_escolhido, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(sel["k"], sel["inercia"], color=BLUE, lw=2, marker="o", markersize=6, markeredgecolor="white")
    a1.set_xlabel("número de clusters (k)")
    a1.set_ylabel("inércia (soma de quadrados intra-cluster)")
    a1.set_title("Método do cotovelo", loc="left", fontsize=9.8, color=INK, pad=8)
    a2.plot(sel["k"], sel["silhueta"], color=BLUE, lw=2, marker="o", markersize=6, markeredgecolor="white")
    a2.set_xlabel("número de clusters (k)")
    a2.set_ylabel("índice de Silhueta")
    a2.set_title("Índice de Silhueta", loc="left", fontsize=9.8, color=INK, pad=8)
    for ax in (a1, a2):
        ax.axvline(k_escolhido, color=MUTED, lw=1.1, linestyle=(0, (5, 3)))
        ax.set_xticks(sel["k"])
        tidy(ax)
    a2.text(k_escolhido + 0.1, sel["silhueta"].max(), f"k = {k_escolhido}", fontsize=8.5, color=INK2, va="top")
    titulo(fig, "Seleção do número de clusters (K-Means)",
           "k = 2 maximiza a silhueta; a inércia cai sem cotovelo nítido, então a silhueta (e a parcimônia) decidem")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig06(df, attrs, out):
    Z = (df[attrs] - df[attrs].mean()) / df[attrs].std(ddof=0)
    med = Z.groupby(df["perfil"]).mean().reindex(PERFIS)
    q1 = Z.groupby(df["perfil"]).quantile(0.25).reindex(PERFIS)
    q3 = Z.groupby(df["perfil"]).quantile(0.75).reindex(PERFIS)
    x = np.arange(len(attrs))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for p in PERFIS:
        ax.fill_between(x, q1.loc[p], q3.loc[p], color=CORES[p], alpha=0.12, linewidth=0)
        ax.plot(x, med.loc[p], color=CORES[p], lw=2.2, marker="o", markersize=6, markeredgecolor="white", label=p)
    ax.axhline(0, color=BASELINE, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([NOMES.get(a, a) for a in attrs], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("média padronizada (z-score)")
    tidy(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    n = df["perfil"].value_counts()
    titulo(None, "Perfil comportamental de cada cluster (K-Means, k = 2)",
           f"linha = média padronizada por cluster · faixa = 1º–3º quartil · "
           f"{n['Baixa intensidade'] / len(df):.0%} das janelas em baixa, {n['Alta intensidade'] / len(df):.0%} em alta", ax=ax)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig07(df, conc, out):
    fig = plt.figure(figsize=(12, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], left=0.06, right=0.98, top=0.82, bottom=0.14, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    s = df["escore_IF"]
    thr = s[df["flag_IF"]].min()
    ax.hist(s[~df["flag_IF"]], bins=60, color=BLUE, edgecolor="white", linewidth=0.3, label="não sinalizada (IF)")
    ax.hist(s[df["flag_IF"]], bins=20, color=CRITICAL, edgecolor="white", linewidth=0.3, label="sinalizada (IF, 5%)")
    ax.axvline(thr, color=INK, lw=1.2, linestyle=(0, (5, 3)))
    ax.text(thr, ax.get_ylim()[1] * 0.95, f"  limiar (contaminação 5%)", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("escore de anomalia do Isolation Forest (maior = mais anômala)")
    ax.set_ylabel("janelas-usuário")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    ax.set_title("Distribuição do escore de anomalia", loc="left", fontsize=9.8, color=INK, pad=8)
    tidy(ax)

    # Venn 3 conjuntos (desenhado à mão)
    axv = fig.add_subplot(gs[1])
    axv.set_xlim(0, 10)
    axv.set_ylim(0, 10)
    axv.axis("off")
    A, B, C = df["flag_IF"], df["flag_LOF"], df["flag_OCSVM"]
    only = lambda a, b, c: int((a & ~b & ~c).sum())
    pair = lambda a, b, c: int((a & b & ~c).sum())
    tri = int((A & B & C).sum())
    centros = {"IF": (4, 6.3), "LOF": (6, 6.3), "OC-SVM": (5, 4.4)}
    cores3 = {"IF": BLUE, "LOF": C_ALTA, "OC-SVM": C3}
    for nome, (cx, cy) in centros.items():
        axv.add_patch(Circle((cx, cy), 2.2, facecolor=cores3[nome], alpha=0.22, edgecolor=cores3[nome], lw=1.4))
    axv.text(2.2, 8.6, f"IF\n{fmt(int(A.sum()))}", ha="center", fontsize=8.5, color=INK2)
    axv.text(7.8, 8.6, f"LOF\n{fmt(int(B.sum()))}", ha="center", fontsize=8.5, color=INK2)
    axv.text(5, 1.3, f"OC-SVM\n{fmt(int(C.sum()))}", ha="center", fontsize=8.5, color=INK2)
    axv.text(3.0, 6.8, fmt(only(A, B, C)), ha="center", fontsize=9, color=INK, weight="bold")
    axv.text(7.0, 6.8, fmt(only(B, A, C)), ha="center", fontsize=9, color=INK, weight="bold")
    axv.text(5.0, 3.2, fmt(only(C, A, B)), ha="center", fontsize=9, color=INK, weight="bold")
    axv.text(5.0, 7.0, fmt(pair(A, B, C)), ha="center", fontsize=9, color=INK, weight="bold")
    axv.text(3.7, 4.9, fmt(pair(A, C, B)), ha="center", fontsize=9, color=INK, weight="bold")
    axv.text(6.3, 4.9, fmt(pair(B, C, A)), ha="center", fontsize=9, color=INK, weight="bold")
    axv.text(5.0, 5.5, fmt(tri), ha="center", fontsize=9, color=INK, weight="bold")
    n2 = int(df["sinalizada"].sum())
    axv.set_title(f"Concordância — ≥ 2 de 3: {fmt(n2)} janelas ({n2 / len(df):.1%})",
                  loc="left", fontsize=9.8, color=INK, pad=8)
    titulo(fig, "Escores de anomalia e concordância entre Isolation Forest, LOF e One-Class SVM",
           f"{fmt(len(df))} janelas-usuário · contaminação declarada a priori = 5% em cada detector")
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig08(df, out, n_users=4):
    d = df.sort_values(["AccountIdentifier", "janela"])
    cnt = d.groupby("AccountIdentifier").size()
    # prioriza usuários com >= 10 janelas, que tiveram desvio do próprio histórico
    # E ao menos uma janela sinalizada contra a população (escalada visível)
    ok = cnt[cnt >= 10].index
    dd = d[d["AccountIdentifier"].isin(ok)]
    score = (dd.groupby("AccountIdentifier")["sinalizada"].sum().clip(upper=3) * 10
             + dd.groupby("AccountIdentifier")["desvio_proprio_historico"].sum())
    cand = score[(dd.groupby("AccountIdentifier")["sinalizada"].sum() >= 1)
                 & (dd.groupby("AccountIdentifier")["desvio_proprio_historico"].sum() >= 1)]
    users = cand.sort_values(ascending=False).index[:n_users]
    if len(users) < n_users:
        users = list(users) + [u for u in cnt[cnt >= 10].sort_values(ascending=False).index if u not in users][: n_users - len(users)]
    fig, axes = plt.subplots(len(users), 1, figsize=(10, 1.9 * len(users) + 1.2), sharex=True)
    for ax, u in zip(np.atleast_1d(axes), users):
        g = d[d["AccountIdentifier"] == u]
        ax.plot(g["janela"], g["escore_IF"], color=BLUE, lw=1.8, marker="o", markersize=5, markeredgecolor="white")
        m = g["desvio_proprio_historico"]
        ax.scatter(g.loc[m, "janela"], g.loc[m, "escore_IF"], s=70, facecolor="none", edgecolor=CRITICAL, linewidths=1.4, zorder=4)
        pop = g["sinalizada"]
        ax.scatter(g.loc[pop, "janela"], g.loc[pop, "escore_IF"], s=28, color=CRITICAL, zorder=5)
        ax.text(0.005, 0.92, f"usuário {u}  ·  {g['perfil'].iloc[-1].lower()} na última janela", transform=ax.transAxes,
                fontsize=8.3, color=INK2, va="top")
        ax.set_ylabel("escore IF", fontsize=8)
        tidy(ax)
    axes[-1].set_xlabel("janela de 30 dias (0 = mar/2019 … 12 = fev/2020)")
    axes[-1].set_xticks(range(13))
    handles = [Line2D([0], [0], color=BLUE, lw=1.8, marker="o", markersize=5, markeredgecolor="white", label="escore de anomalia (IF)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=CRITICAL, markersize=9, label="desvio do próprio histórico (z > 2)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=CRITICAL, markersize=6, label="sinalizada contra a população (≥ 2 de 3)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=3, frameon=False, fontsize=8, labelcolor=INK2)
    titulo(fig, "Evolução temporal do escore de anomalia para usuários exemplares",
           "usuários com ≥ 10 janelas e ao menos um desvio do próprio histórico · identificadores já pseudonimizados na base")
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def _contingencia(ax, tab, xlabel, ylabel, titulo_):
    vals = tab.values
    im = ax.imshow(vals, cmap=SEQ, aspect="auto", vmin=0)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{fmt(int(v))}\n({v / vals.sum():.1%})", ha="center", va="center", fontsize=9,
                    color="white" if v > vals.max() * 0.55 else INK)
    ax.set_xticks(range(vals.shape[1]))
    ax.set_xticklabels([str(c) for c in tab.columns], fontsize=8.5)
    ax.set_yticks(range(vals.shape[0]))
    ax.set_yticklabels([str(r) for r in tab.index], fontsize=8.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo_, loc="left", fontsize=9.8, color=INK, pad=8)
    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def fig09(clus, out):
    from sklearn.metrics import adjusted_rand_score as ari
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    pares = [("cluster_kmeans", "cluster_gmm", "GMM"), ("cluster_kmeans", "cluster_hierarquico", "Hierárquico (Ward)")]
    for ax, (a, b, nb) in zip(axes, pares):
        tab = pd.crosstab(clus[a], clus[b])
        _contingencia(ax, tab, f"cluster {nb}", "cluster K-Means", f"K-Means × {nb} — ARI = {ari(clus[a], clus[b]):.2f}")
    titulo(fig, "Matriz de contingência entre clusters de algoritmos distintos",
           "contagem de janelas-usuário (e % do total) · NÃO é matriz de confusão: não há rótulo verdadeiro")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig10(df, out):
    tab = pd.crosstab(df["perfil"], df["sinalizada"]).reindex(PERFIS)
    tab.columns = ["não sinalizada", "sinalizada (≥ 2 de 3)"]
    taxa = df.groupby("perfil")["sinalizada"].mean().reindex(PERFIS)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    _contingencia(ax, tab, "sinalização de anomalia (concordância)", "perfil (K-Means)",
                  f"{taxa['Alta intensidade']:.1%} das janelas de alta intensidade sinalizadas vs {taxa['Baixa intensidade']:.1%} de baixa "
                  f"— {taxa['Alta intensidade'] / taxa['Baixa intensidade']:.0f}×")
    titulo(fig, "Matriz de contingência: perfil × sinalização de anomalia",
           "as duas técnicas não compartilham entrada nem mecanismo — a concentração é evidência de coerência, não de acurácia")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
def main(features_path):
    base = features_path.replace(".csv", "")
    outdir = os.path.join(os.path.dirname(features_path), "..", "resultados", "figuras")
    os.makedirs(outdir, exist_ok=True)
    feat = pd.read_csv(features_path)
    clus = pd.read_csv(base + "_clusters.csv")
    df = pd.read_csv(base + "_anomalias.csv")
    sel = pd.read_csv(base + "_selecao_k.csv")
    t4 = pd.read_csv(base + "_tabela4.csv")
    attrs = [c for c in feat.columns if c not in ID_COLS]
    k = int(clus["cluster_kmeans"].nunique())

    fig04(feat, os.path.join(outdir, "histogramas_correlacao.png"))
    fig05(sel, k, os.path.join(outdir, "cotovelo_silhueta.png"))
    fig06(df, attrs, os.path.join(outdir, "perfil_clusters.png"))
    fig07(df, None, os.path.join(outdir, "escore_concordancia_detectores.png"))
    fig08(df, os.path.join(outdir, "series_temporais_escore.png"))
    fig09(clus, os.path.join(outdir, "contingencia_algoritmos.png"))
    fig10(df, os.path.join(outdir, "contingencia_cluster_anomalia.png"))

    # Tabela 4 e 5
    t4.round(3).to_csv(os.path.join(outdir, "tabela4_algoritmos.csv"), index=False)
    prof = df.groupby("perfil").agg(
        valor_total_depositado_medio=("valor_total_depositado", "mean"),
        n_depositos_medio=("n_depositos", "mean"),
        taxa_recusa_media=("taxa_recusa", "mean"),
        prop_janelas=("perfil", "size")).reindex(PERFIS)
    prof["prop_janelas"] = prof["prop_janelas"] / len(df)
    prof.round(3).to_csv(os.path.join(outdir, "tabela5_perfis.csv"))
    for extra in ["_kruskal.csv", "_sensibilidade.csv"]:
        p = base + extra
        if os.path.exists(p):
            pd.read_csv(p).to_csv(os.path.join(outdir, extra.strip("_")), index=False)
    print("Tabela 5:\n" + prof.round(2).to_string())
    print(f"\nFiguras e tabelas salvas em {os.path.abspath(outdir)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python 05_graficos_resultados.py <features.csv>")
        sys.exit(1)
    main(sys.argv[1])
