# Relatório Final — Seleção de Ações via Clustering Não Supervisionado

Gerado automaticamente em 29/11/2026 20:14.

## Resumo executivo (KPIs principais)

| KPI | Valor |
| --- | --- |
| Número de features do modelo final | 2 |
| Número de clusters (k) | 2 |
| Silhouette médio (sweep) | 0.6729 |
| Davies-Bouldin médio (sweep) | 0.6510 |
| Silhouette (fit final) | 0.7487 |
| Davies-Bouldin (fit final) | 0.4804 |
| Valorização média geral no período | 58.95% |
| p-valor ANOVA (valorização entre clusters) | 0.9250 |

## Resultados do sweep (1 a 10 features)

Cada linha representa a média de 10 execuções de KMeans para aquela quantidade de features (ver `src/clustering.py:execution`). A configuração destacada no gráfico foi a escolhida para o modelo final por ter o maior silhouette médio.

| Nº de features | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.6685 | 0.6821 |
| 2 | 0.6729 | 0.6510 |
| 3 | 0.6676 | 0.6853 |
| 4 | 0.6723 | 0.6557 |
| 5 | 0.6729 | 0.6510 |
| 6 | 0.6676 | 0.6853 |
| 7 | 0.6676 | 0.6853 |
| 8 | 0.6693 | 0.6587 |
| 9 | 0.6723 | 0.6557 |
| 10 | 0.6729 | 0.6510 |

![Silhouette e Davies-Bouldin por número de features](figures/silhouette_davies_bouldin.png)

## Modelo final selecionado

- **Features utilizadas:** totalCash, totalDebt
- **Número de clusters (k):** 2
- **Silhouette:** 0.7487
- **Davies-Bouldin:** 0.4804

![Dispersão dos clusters](figures/dispersao_clusters.png)

## Clusters vs. valorização real

| Cluster | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Cluster 0 | 60 | 58.29 | 24.24 | 169.73 |
| Cluster 1 | 9 | 64.96 | 57.79 | 83.78 |

![Valorização real por cluster](figures/valorizacao_por_cluster.png)

![Tamanho de cada cluster](figures/tamanho_clusters.png)

## Ranking de relevância das features (RFE)

Ordem de eliminação do RFE não supervisionado — as últimas da lista são as mais relevantes, por terem sobrevivido até o modelo final.

![Ranking de relevância das features](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 features), a que obteve o melhor silhouette médio usou **2 feature(s)** (silhouette médio de **0.6729**, Davies-Bouldin médio de **0.6510**). O fit final, determinístico, aplicado a essa configuração formou **2 clusters** (silhouette **0.7487**, Davies-Bouldin **0.4804**).

Considerando a valorização real das ações no período analisado, o **Cluster 1** teve a maior valorização média (**64.96%**), enquanto o **Cluster 0** teve a menor (**58.29%**), frente a uma valorização média geral de **58.95%** no período. O p-valor da ANOVA (0.9250) é maior ou igual a 0,05, o que não permite rejeitar a hipótese de que a valorização média é semelhante entre os clusters formados.

> ✏️ **Espaço para complementar:** interprete esses resultados à luz da literatura revisada em `artigos-uteis/` — por exemplo, se a separação por indicadores fundamentalistas realmente se traduziu em desempenho de mercado diferenciado, quais indicadores dominaram a formação dos clusters e por quê, e que direções de pesquisa futura esses resultados sugerem.

## Limitações

- **Amostra pequena:** a base final tem poucas dezenas de ações (após limpeza de linhas/colunas vazias), o que limita a robustez estatística dos clusters e da ANOVA.
- **Aleatoriedade do KMeans:** os valores de silhouette/Davies-Bouldin do sweep (seção acima) são médias de 10 execuções aleatórias por configuração; já o modelo final usado nos gráficos e tabelas deste relatório é um único fit determinístico (`random_state` fixo) para a configuração vencedora, podendo diferir ligeiramente da média do sweep.
- **Qualidade dos dados:** os indicadores fundamentalistas vêm da API do Yahoo Finance (`yfinance`), que pode conter valores desatualizados, ausentes ou inconsistentes entre ativos.
- **Janela fixa de valorização:** a valorização real usada na comparação é calculada para um único intervalo de datas, que pode não representar todos os regimes de mercado.
