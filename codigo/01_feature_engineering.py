"""
01_feature_engineering.py

Unidade de análise = JANELA-USUÁRIO: o histórico de cada cliente é cortado
em janelas de 30 dias (contadas a partir do início da base, 2019-03-01),
e cada janela em que o cliente teve ao menos uma TENTATIVA de depósito vira
uma linha com os 14 atributos da tabela de atributos.

Mapeamento oficial de TransactionType (data dictionary.docx):
    LOYALTYCARDDEBIT      -> depósito, Level 2
    LOYALTYCARDCREDIT     -> saque,    Level 2
    LOYALTYCARDCREDITCL   -> depósito, Level 1 (cartão)
    LOYALTYCARDCREDITACH  -> depósito, Level 1 (ACH)

Os 14 atributos (nomes usados no texto do artigo):
    Intensidade   valor_total_depositado, ticket_medio
    Frequência    n_depositos, depositos_por_dia_ativo
    Variabilidade desvio_padrao_deposito, coef_variacao_deposito
    Escalada      escalada_deposito  (inclinação da regressão valor x tempo)
    Reposição     horas_saque_para_deposito
    Sazonalidade  prop_madrugada_utc (00h-06h UTC)
    Depósitos     intervalo_medio_depositos_h, dias_ativos*
    Recusa        taxa_recusa
    Divergência   divergencia_metodo (ticket L1 - ticket L2)
    Insistência   insistencia_pos_recusa
  * A linha "Depósitos" da tabela de atributos repete "nº de depósitos"; o 14º atributo
    operacional é dias_ativos (denominador de depositos_por_dia_ativo).

Uso:
    python 01_feature_engineering.py ../dados/Online_sports_DIB.csv ../dados/sports_features.csv [--janela 30]
Saída: CSV com AccountIdentifier, janela, inicio_janela + 14 atributos.
"""
import sys
import numpy as np
import pandas as pd

TYPE_MAP = {
    "LOYALTYCARDDEBIT": ("deposit", 2),
    "LOYALTYCARDCREDIT": ("withdrawal", 2),
    "LOYALTYCARDCREDITCL": ("deposit", 1),
    "LOYALTYCARDCREDITACH": ("deposit", 1),
}

FEATURE_COLUMNS = [
    "valor_total_depositado", "ticket_medio",
    "n_depositos", "depositos_por_dia_ativo",
    "desvio_padrao_deposito", "coef_variacao_deposito",
    "escalada_deposito",
    "horas_saque_para_deposito",
    "prop_madrugada_utc",
    "intervalo_medio_depositos_h", "dias_ativos",
    "taxa_recusa",
    "divergencia_metodo",
    "insistencia_pos_recusa",
]

INICIO_BASE = pd.Timestamp("2019-03-01", tz="UTC")


def preparar(df: pd.DataFrame, janela_dias: int) -> pd.DataFrame:
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ReqTimeUTC"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values(["AccountIdentifier", "ts"])
    tt = df["TransactionType"].astype(str).str.upper().str.strip()
    df["op"] = tt.map(lambda t: TYPE_MAP.get(t, ("other", 0))[0])
    df["level"] = tt.map(lambda t: TYPE_MAP.get(t, ("other", 0))[1])
    df["aprovada"] = df["Status"].astype(str).str.upper().eq("APPROVED")
    df["valor"] = pd.to_numeric(df["TransactionAmount"], errors="coerce").fillna(0.0)
    df["janela"] = ((df["ts"] - INICIO_BASE).dt.days // janela_dias).astype(int)
    df["hora"] = df["ts"].dt.hour
    return df


def atributos_janela(g: pd.DataFrame) -> dict | None:
    """g = todas as transações de UM cliente em UMA janela (ordenadas por ts)."""
    dep_all = g[g["op"] == "deposit"]
    if len(dep_all) == 0:
        return None  # sem tentativa de depósito nesta janela -> fora da análise
    dep = dep_all[dep_all["aprovada"]]
    saq = g[(g["op"] == "withdrawal") & g["aprovada"]]

    n = len(dep)
    valores = dep["valor"].to_numpy()
    total = float(valores.sum())
    ticket = float(valores.mean()) if n else 0.0
    std = float(valores.std(ddof=0)) if n > 1 else 0.0
    cv = std / ticket if ticket > 0 else 0.0
    dias_ativos = int(dep["ts"].dt.date.nunique()) if n else 0

    # escalada: inclinação (USD/dia) da regressão valor ~ tempo dentro da janela
    if n >= 3:
        t = (dep["ts"] - dep["ts"].iloc[0]).dt.total_seconds().to_numpy() / 86400.0
        # exige ao menos 1 dia de span: com segundos de span a inclinação (USD/dia) explode
        if t.max() >= 1.0:
            escalada = float(np.polyfit(t, valores, 1)[0])
        else:
            escalada = 0.0
    else:
        escalada = 0.0

    # reposição: horas entre um saque aprovado e o depósito aprovado seguinte
    horas_sd = np.nan
    if len(saq) and n:
        dts = dep["ts"].to_numpy()
        gaps = []
        for s in saq["ts"].to_numpy():
            nxt = dts[dts > s]
            if len(nxt):
                gaps.append((nxt[0] - s) / np.timedelta64(1, "h"))
        if gaps:
            horas_sd = float(np.mean(gaps))

    prop_madrugada = float(dep["hora"].between(0, 5).mean()) if n else 0.0
    if n >= 2:
        intervalo = float(dep["ts"].diff().dropna().dt.total_seconds().mean() / 3600.0)
    else:
        intervalo = np.nan

    taxa_recusa = float(1.0 - dep_all["aprovada"].mean())

    l1 = dep[dep["level"] == 1]["valor"]
    l2 = dep[dep["level"] == 2]["valor"]
    divergencia = float(l1.mean() - l2.mean()) if len(l1) and len(l2) else 0.0

    # insistência: recusa seguida (na mesma janela) de depósito aprovado por OUTRO level
    rec = dep_all[~dep_all["aprovada"]]
    if len(rec):
        hits = 0
        for _, r in rec.iterrows():
            depois = dep[(dep["ts"] > r["ts"]) & (dep["level"] != r["level"])]
            hits += int(len(depois) > 0)
        insistencia = hits / len(rec)
    else:
        insistencia = 0.0

    return {
        "valor_total_depositado": total, "ticket_medio": ticket,
        "n_depositos": n, "depositos_por_dia_ativo": (n / dias_ativos) if dias_ativos else 0.0,
        "desvio_padrao_deposito": std, "coef_variacao_deposito": cv,
        "escalada_deposito": escalada,
        "horas_saque_para_deposito": horas_sd,
        "prop_madrugada_utc": prop_madrugada,
        "intervalo_medio_depositos_h": intervalo, "dias_ativos": dias_ativos,
        "taxa_recusa": taxa_recusa,
        "divergencia_metodo": divergencia,
        "insistencia_pos_recusa": insistencia,
    }


def build_features(df_raw: pd.DataFrame, janela_dias: int = 30) -> pd.DataFrame:
    df = preparar(df_raw, janela_dias)
    rows = []
    for (acc, j), g in df.groupby(["AccountIdentifier", "janela"], sort=True):
        a = atributos_janela(g)
        if a is None:
            continue
        a.update({"AccountIdentifier": acc, "janela": j,
                  "inicio_janela": (INICIO_BASE + pd.Timedelta(days=int(j) * janela_dias)).date()})
        rows.append(a)
    feat = pd.DataFrame(rows)
    # Imputação documentada: ausência de ciclo saque->depósito
    # e janela com um único depósito recebem o teto da janela (em horas) -- o
    # valor "menos compulsivo" possível, em vez de 0 (que significaria o oposto).
    teto_h = float(janela_dias * 24)
    feat["horas_saque_para_deposito"] = feat["horas_saque_para_deposito"].fillna(teto_h)
    feat["intervalo_medio_depositos_h"] = feat["intervalo_medio_depositos_h"].fillna(teto_h)
    return feat[["AccountIdentifier", "janela", "inicio_janela"] + FEATURE_COLUMNS]


def main():
    if len(sys.argv) < 3:
        print("Uso: python 01_feature_engineering.py <entrada.csv> <saida_features.csv> [--janela 30]")
        sys.exit(1)
    entrada, saida = sys.argv[1], sys.argv[2]
    janela = 30
    if "--janela" in sys.argv:
        janela = int(sys.argv[sys.argv.index("--janela") + 1])

    print(f"Lendo {entrada} ...")
    df = pd.read_csv(entrada)
    print(f"  {len(df):,} transações, {df['AccountIdentifier'].nunique():,} clientes únicos")
    feat = build_features(df, janela)
    feat.to_csv(saida, index=False)
    print(f"  {len(feat):,} janelas-usuário de {janela} dias "
          f"({feat['AccountIdentifier'].nunique():,} clientes com ≥1 tentativa de depósito; "
          f"máx. {feat.groupby('AccountIdentifier').size().max()} janelas/usuário)")
    print(f"Features salvas em {saida} ({len(FEATURE_COLUMNS)} atributos)")


if __name__ == "__main__":
    main()
