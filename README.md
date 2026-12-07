# Perfilamento não supervisionado de apostadores a partir de dados de pagamento

Material suplementar (anonimizado) da submissão ao SBSI 2027. Contém o código completo, as tabelas de atributos derivadas e os resultados usados no artigo.

## Estrutura

```
codigo/      scripts do pipeline (01 a 09)
dados/       tabelas de atributos derivadas; os CSVs brutos devem ser baixados (ver dados/README.md)
resultados/  figuras e tabelas geradas pelos scripts (tabelas/ é uma cópia das saídas que os scripts gravam em dados/)
run_all.sh   executa o pipeline completo
```

## Como reproduzir

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# copie Online_sports_DIB.csv e Online_casino_DIB.csv para dados/ (ver dados/README.md)
bash run_all.sh
```

Tempo aproximado: 10 minutos. Todas as etapas usam semente fixa (42).

Use exatamente as versões de `requirements.txt`. Com scikit-learn 1.8 ou superior, o One-Class SVM (SGD + Nystroem) gera escores diferentes e a concordância 2 de 3 cai de 879 para 801 janelas. Clusterização, Isolation Forest, LOF e as análises de robustez não mudam.

## Correspondência com o artigo

| Resultado no artigo | Script | Valor esperado |
|---|---|---|
| Caracterização da base, Figura 3 (tendência anual), Mann-Whitney | `06_caracterizacao_base.py` | 447.853 transações; 5.685 clientes; crescente 807 (14,2%); Level 1 mediana US$ 39,00 vs Level 2 US$ 33,95 |
| Figura 4 (seleção de k) | `02_clustering.py`, `05_graficos_resultados.py` (`cotovelo_silhueta.png`) | k = 2; silhueta 0,368 |
| Tabela 4 (algoritmos) | `02_clustering.py` | K-Means 0,368 / 1,787 / 5.263,05 / ARI 0,979 ± 0,012; GMM ARI 0,973 ± 0,009; DBSCAN calibrado eps = 1,57, 6 clusters, silhueta 0,383 |
| Figura 5 (contingência entre algoritmos) | `05_graficos_resultados.py` (`contingencia_algoritmos.png`) | ARI K-Means × GMM = 0,44; × Ward = 0,88 |
| Tabela 5 e Figura 6 (perfis) | `05_graficos_resultados.py` (`tabela5_perfis.csv`, `perfil_clusters.png`) | 78,2% / 21,8%; US$ 600,66 vs US$ 4.619,06 por janela |
| Kruskal-Wallis | `04_validation_stats.py` | 12 de 14 atributos com p < 0,05 |
| Figuras 7 a 9 (anomalia) | `03_anomaly_detection.py`, `05_graficos_resultados.py` | 879 janelas (3,4%) na concordância 2 de 3; 12,7% vs 0,8% sinalizadas por perfil |
| Desvio do próprio histórico | `03_anomaly_detection.py` | 15,1% de 15.994 janelas elegíveis |
| Robustez: tamanho de efeito, subamostragem por cliente | `07_robustez_a.py` | ε² por atributo; ARI 0,978 ± 0,013 (200 reamostras) |
| Robustez: teste nulo e log1p | `08_robustez_b.py` | concentração 26,2x real vs 7,4x nulo; silhueta k=2 com log1p = 0,20 |
| Validação sem reutilizar atributos | `09_validacao_holdout.py` | clusterização sem recusa/insistência/divergência: ARI 0,82 com a original; recusa 3,0% vs 1,4%; recusa maior no perfil intenso em 7 de 8 decis de volume |
| Teste nulo com a regra de votação | `10_teste_nulo_votacao.py` | 20 bases nulas (atributos permutados): concentração de alertas no menor cluster 7,4x (IF; máx. 9,1) e 4,3x (votação 2 de 3; máx. 5,6); dados reais 26x e 17x |

## Método em resumo

**Unidade de análise.** Janela-usuário de 30 dias a partir de 01/03/2019 (13 janelas). Entra na análise a janela com ao menos uma tentativa de depósito.

**Atributos (14).** `valor_total_depositado`, `ticket_medio`, `n_depositos`, `depositos_por_dia_ativo`, `desvio_padrao_deposito`, `coef_variacao_deposito`, `escalada_deposito`, `horas_saque_para_deposito`, `prop_madrugada_utc`, `intervalo_medio_depositos_h`, `dias_ativos`, `taxa_recusa`, `divergencia_metodo`, `insistencia_pos_recusa`.

**Tipos de transação** (conforme o dicionário de dados do conjunto): `LOYALTYCARDDEBIT` = depósito Level 2; `LOYALTYCARDCREDIT` = saque Level 2; `LOYALTYCARDCREDITCL` e `LOYALTYCARDCREDITACH` = depósito Level 1.

**Imputação.** Sem ciclo saque→depósito, ou com um único depósito, os atributos medidos em horas recebem o teto da janela (720 h). A escalada (inclinação do valor no tempo) só é calculada com pelo menos 3 depósitos e 1 dia de intervalo.

**Pré-processamento.** Padronização z-score, sem transformação logarítmica. O efeito de aplicar log1p é avaliado em `08_robustez_b.py`.

**Clusterização.**
- K-Means: k de 2 a 8, `n_init=10`; k escolhido como o menor k com silhueta a no máximo 0,02 da máxima.
- Ward: ajustado em subamostra de 6.000 janelas e propagado pelo centroide mais próximo.
- GMM: covariância completa, `n_init=3`.
- DBSCAN: `min_samples=10`, com eps = 0,80 (não calibrado) e eps calibrado no percentil 90 da curva k-distance.
- Davies-Bouldin e Calinski-Harabasz do DBSCAN são calculados sem os pontos de ruído.

**Estabilidade.** ARI entre a partição da base completa e 30 reamostras com 80% dos dados. O script 02 reamostra janelas; o script 07 repete a análise reamostrando clientes.

**Detecção de anomalia.**
- Isolation Forest: 300 árvores.
- LOF: `n_neighbors=30`.
- One-Class SVM: SGD com aproximação de Nystroem (400 componentes, gamma = 1/14).
- Todos com contaminação de 5%. Sinalização populacional: concordância de ao menos 2 dos 3 detectores.
- Sensibilidade: contaminação de 1%, 2%, 5% e 10%.

**Desvio do próprio histórico.** Para usuários com pelo menos 3 janelas, o escore do Isolation Forest de cada janela é comparado à média e ao desvio-padrão das janelas anteriores do mesmo usuário. A janela é sinalizada quando z > 2.

## Observações

- Os 2.361 clientes da base de cassino também estão na base de esportes. As duas bases são recortes por vertical do mesmo provedor e não populações independentes.
- O CSV contém 5.685 clientes de esportes e 2.361 de cassino. A página do conjunto de dados informa 5.580 e 2.286; aqui são usadas as contagens do arquivo.
