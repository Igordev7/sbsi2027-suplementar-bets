# Dados

## Dados brutos (não incluídos)

Ghaharian et al. (2023), *Payments Transaction Data from Online Casino Players and Online Sports Bettors*, Mendeley Data, versão 1.
DOI: [10.17632/9j5gcygnwg.1](https://doi.org/10.17632/9j5gcygnwg.1). Artigo descritor: *Data in Brief*, v. 48, 109077, DOI 10.1016/j.dib.2023.109077.

Baixe o pacote, descompacte e copie para esta pasta os arquivos:

| arquivo | SHA-256 |
|---|---|
| `Online_sports_DIB.csv` | `c8657d2d79da3bf870e9069cb4afe74632613db66ee5d971325f6d7384376fd2` |
| `Online_casino_DIB.csv` | `ad5e9aaf4ccfaec247549cef5c20a294db746b5dceeee054ca59b13bb3720bcb` |

Os dados são públicos e anonimizados pelo provedor (identificadores do tipo `customer123`).

## Tabelas derivadas (incluídas)

- `sports_features.csv` — 26.170 janelas-usuário de 30 dias (5.654 clientes), 14 atributos.
- `casino_features.csv` — 6.523 janelas-usuário (2.349 clientes), mesmos 14 atributos.

Colunas de identificação: `AccountIdentifier`, `janela` (0 = mar/2019 … 12 = fev/2020), `inicio_janela`.
Permitem rodar as etapas 3 a 7 do `run_all.sh` sem os dados brutos.
