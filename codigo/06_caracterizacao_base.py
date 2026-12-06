"""
06_caracterizacao_base.py

Caracterização descritiva da base:

(a) Contagens exatas de usuários/transações e período coberto (Online_sports_DIB.csv).
(b) Sobreposição sports x casino (todos os clientes do cassino aparecem em esportes?).
(c) Classificação de tendência anual de depósito por usuário:
        crescente / estável / decrescente / histórico insuficiente / sem depósito aprovado
    Unidade: série de valor TOTAL DEPOSITADO E APROVADO por janela de 30 dias,
    para TODOS os 5.685 clientes (não só os 5.654 com tentativa de depósito),
    preenchendo com 0 as janelas sem depósito aprovado.
        - "sem depósito aprovado": soma aprovada no ano == 0 (inclui os que nunca
          tentaram e os que só tiveram tentativas recusadas).
        - "histórico insuficiente": menos de 4 janelas com depósito aprovado > 0
          (não dá para testar tendência com poucos pontos).
        - Caso contrário: correlação de Spearman entre índice da janela e valor
          depositado na janela (teste não paramétrico de tendência monotônica,
          equivalente ao Mann-Kendall). p < 0,05 e rho > 0 -> crescente;
          p < 0,05 e rho < 0 -> decrescente; caso contrário -> estável.
(d) Mann-Whitney U: valor depositado (aprovado) por depósito, Level 1 (cartão/ACH)
    vs Level 2 (débito/crédito direto).

Uso:
    python 06_caracterizacao_base.py ../dados/Online_sports_DIB.csv ../dados/Online_casino_DIB.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

TYPE_MAP = {
    "LOYALTYCARDDEBIT": ("deposit", 2),
    "LOYALTYCARDCREDIT": ("withdrawal", 2),
    "LOYALTYCARDCREDITCL": ("deposit", 1),
    "LOYALTYCARDCREDITACH": ("deposit", 1),
}
INICIO_BASE = pd.Timestamp("2019-03-01", tz="UTC")
JANELA_DIAS = 30


def preparar(df):
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ReqTimeUTC"], utc=True, errors="coerce")
    n_bruto = len(df)
    df = df.dropna(subset=["ts"])
    n_excluidos = n_bruto - len(df)
    tt = df["TransactionType"].astype(str).str.upper().str.strip()
    df["op"] = tt.map(lambda t: TYPE_MAP.get(t, ("other", 0))[0])
    df["level"] = tt.map(lambda t: TYPE_MAP.get(t, ("other", 0))[1])
    df["aprovada"] = df["Status"].astype(str).str.upper().eq("APPROVED")
    df["valor"] = pd.to_numeric(df["TransactionAmount"], errors="coerce").fillna(0.0)
    df["janela"] = ((df["ts"] - INICIO_BASE).dt.days // JANELA_DIAS).astype(int)
    return df, n_bruto, n_excluidos


def classificar_tendencia(serie_por_janela: pd.Series):
    """serie_por_janela: valor aprovado depositado por índice de janela (0..max), já com 0 preenchido."""
    total = serie_por_janela.sum()
    if total == 0:
        return "sem depósito aprovado"
    n_pos = (serie_por_janela > 0).sum()
    if n_pos < 4:
        return "histórico insuficiente"
    idx = serie_por_janela.index.to_numpy()
    val = serie_por_janela.to_numpy()
    if np.std(val) == 0:
        return "estável"
    rho, p = spearmanr(idx, val)
    if p < 0.05 and rho > 0:
        return "crescente"
    if p < 0.05 and rho < 0:
        return "decrescente"
    return "estável"


def _figura_tendencia(contagem, total, n_janelas, sports_path):
    """Gráfico de barras da classificação de tendência anual (resultados/figuras/tendencia_anual.png)."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = ["crescente", "estável", "decrescente", "histórico insuficiente", "sem depósito aprovado"]
    rot = ["Crescente", "Estável", "Decrescente", "Histórico insuficiente", "Sem depósito aprovado"]
    cores = ["#2ca02c", "#7f7f7f", "#d62728", "#c7c7c7", "#222222"]
    vals = [int(contagem.get(c, 0)) for c in cats]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(rot, vals, color=cores, edgecolor="#444444", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + total * 0.01, f"{v:,}".replace(",", ".") + "\n(" + f"{100 * v / total:.1f}".replace(".", ",") + "%)", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("nº de usuários", fontsize=11)
    ax.set_title("Classificação da tendência anual de depósito por usuário\n(" + f"{total:,}".replace(",", ".") + f" usuários, séries de {n_janelas} janelas de 30 dias)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right", fontsize=10)
    plt.tight_layout()
    outdir = os.path.join(os.path.dirname(os.path.abspath(sports_path)), "..", "resultados", "figuras")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, "tendencia_anual.png"), dpi=200)
    plt.close(fig)


def main(sports_path, casino_path):
    print("=" * 70)
    print("(a) Contagens exatas e período — Online_sports_DIB.csv")
    print("=" * 70)
    raw_sports = pd.read_csv(sports_path)
    df, n_bruto, n_excl = preparar(raw_sports)
    n_clientes = df["AccountIdentifier"].nunique()
    n_transacoes = len(raw_sports)
    periodo_ini, periodo_fim = df["ts"].min(), df["ts"].max()
    print(f"  transações brutas no arquivo: {n_transacoes:,}")
    print(f"  transações com timestamp inválido (excluídas): {n_excl:,}")
    print(f"  clientes únicos (AccountIdentifier): {n_clientes:,}")
    print(f"  período coberto: {periodo_ini.date()} a {periodo_fim.date()}")
    tipos_desconhecidos = df.loc[df['op'] == 'other', 'TransactionType'].astype(str).str.upper().str.strip().unique()
    print(f"  TransactionType fora do TYPE_MAP (tratados como 'other', não contam "
          f"como depósito/saque): {list(tipos_desconhecidos) if len(tipos_desconhecidos) else 'nenhum'}")

    print()
    print("=" * 70)
    print("(b) Sobreposição sports x casino")
    print("=" * 70)
    raw_casino = pd.read_csv(casino_path)
    clientes_sports = set(df["AccountIdentifier"].unique())
    clientes_casino = set(raw_casino["AccountIdentifier"].unique())
    dentro = clientes_casino & clientes_sports
    print(f"  clientes cassino: {len(clientes_casino):,}")
    print(f"  clientes cassino também em esportes: {len(dentro):,} "
          f"({len(dentro) / len(clientes_casino):.1%} do cassino, "
          f"{len(dentro) / len(clientes_sports):.1%} da base de esportes)")

    print()
    print("=" * 70)
    print("(c) Tendência anual de depósito por usuário (esportes)")
    print("=" * 70)
    dep_aprov = df[(df["op"] == "deposit") & df["aprovada"]]
    max_janela = int(df["janela"].max())
    janelas_full = list(range(0, max_janela + 1))
    tabela = (dep_aprov.groupby(["AccountIdentifier", "janela"])["valor"].sum()
              .unstack(fill_value=0.0)
              .reindex(columns=janelas_full, fill_value=0.0)
              .reindex(index=sorted(clientes_sports), fill_value=0.0))
    classes = tabela.apply(classificar_tendencia, axis=1)
    contagem = classes.value_counts()
    total_usuarios = len(classes)
    print(f"  {total_usuarios:,} usuários classificados (0..{max_janela} = {max_janela + 1} janelas no ano)")
    for cat in ["crescente", "estável", "decrescente", "histórico insuficiente", "sem depósito aprovado"]:
        n = int(contagem.get(cat, 0))
        print(f"    {cat:24s}: {n:5,} ({n / total_usuarios:.1%})")
    n_hist_suf = total_usuarios - int(contagem.get("histórico insuficiente", 0)) - int(contagem.get("sem depósito aprovado", 0))
    n_estavel = int(contagem.get("estável", 0))
    print(f"  -> entre os {n_hist_suf:,} com histórico suficiente E ao menos 1 depósito aprovado, "
          f"{n_estavel / n_hist_suf:.1%} são 'estável'")
    classes.rename("tendencia").to_csv(sports_path.replace(".csv", "").rsplit("/", 1)[0] + "/sports_tendencia_anual.csv")
    _figura_tendencia(contagem, total_usuarios, max_janela + 1, sports_path)

    print()
    print("=" * 70)
    print("(d) Mann-Whitney: valor depositado Level 1 (cartão/ACH) vs Level 2 (débito/crédito)")
    print("=" * 70)
    l1 = dep_aprov.loc[dep_aprov["level"] == 1, "valor"]
    l2 = dep_aprov.loc[dep_aprov["level"] == 2, "valor"]
    stat, p = mannwhitneyu(l1, l2, alternative="two-sided")
    n1, n2 = len(l1), len(l2)
    # r rank-biserial (tamanho de efeito para Mann-Whitney)
    r_rb = 1 - (2 * stat) / (n1 * n2)
    print(f"  Level 1: n={n1:,}  mediana=US$ {l1.median():.2f}  média=US$ {l1.mean():.2f}")
    print(f"  Level 2: n={n2:,}  mediana=US$ {l2.median():.2f}  média=US$ {l2.mean():.2f}")
    print(f"  U = {stat:.0f}, p = {p:.4g}")
    print(f"  tamanho de efeito (r rank-biserial) = {r_rb:.3f}  "
          f"({'pequeno' if abs(r_rb) < 0.3 else 'moderado' if abs(r_rb) < 0.5 else 'grande'})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python 06_caracterizacao_base.py <Online_sports_DIB.csv> <Online_casino_DIB.csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
