#!/usr/bin/env bash
# Reproduz todos os resultados a partir dos CSVs brutos em dados/ (ver dados/README.md).
# Tempo aproximado: 10 minutos em um notebook comum.
set -euo pipefail
cd "$(dirname "$0")/codigo"

# 1) transações -> janelas-usuário de 30 dias com 14 atributos
python 01_feature_engineering.py ../dados/Online_sports_DIB.csv ../dados/sports_features.csv
python 01_feature_engineering.py ../dados/Online_casino_DIB.csv ../dados/casino_features.csv

# 2) caracterização da base (contagens, sobreposição, tendência anual, Mann-Whitney)
python 06_caracterizacao_base.py ../dados/Online_sports_DIB.csv ../dados/Online_casino_DIB.csv

# 3) clusterização: seleção de k, K-Means, Ward, GMM, DBSCAN, bootstrap, contingência
python 02_clustering.py ../dados/sports_features.csv
python 02_clustering.py ../dados/casino_features.csv --k 2

# 4) detecção de anomalia: IF, LOF, One-Class SVM, concordância, próprio histórico, sensibilidade
python 03_anomaly_detection.py ../dados/sports_features.csv ../dados/sports_features_clusters.csv
python 03_anomaly_detection.py ../dados/casino_features.csv ../dados/casino_features_clusters.csv

# 5) Kruskal-Wallis por atributo
python 04_validation_stats.py ../dados/sports_features.csv ../dados/sports_features_clusters.csv

# 6) figuras e tabelas
python 05_graficos_resultados.py ../dados/sports_features.csv

# 7) análises de robustez
python 07_robustez_a.py ../dados
python 08_robustez_b.py ../dados
python 09_validacao_holdout.py ../dados/sports_features.csv
python 10_teste_nulo_votacao.py ../dados
