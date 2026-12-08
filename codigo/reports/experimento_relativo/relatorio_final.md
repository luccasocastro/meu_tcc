# Relatório Final — Experimento com Indicadores Financeiros Relativos

Gerado automaticamente em 02/12/2026 15:35.

Este experimento utiliza exclusivamente os 13 indicadores financeiros relativos selecionados, mantendo o mesmo pipeline de limpeza, RFE, K-means, repetições e métricas do experimento original.

## Indicadores do experimento

| Indicador | Coluna utilizada | Categoria |
| --- | --- | --- |
| ROE | returnOnEquity | Rentabilidade |
| ROA | returnOnAssets | Rentabilidade |
| Margem líquida | profitMargins | Rentabilidade |
| Margem bruta | grossMargins | Eficiência operacional |
| Margem operacional | operatingMargins | Eficiência operacional |
| Dívida sobre patrimônio | debtToEquity | Endividamento |
| Liquidez corrente | currentRatio | Liquidez |
| Liquidez seca | quickRatio | Liquidez |
| P/L | trailingPE | Precificação |
| P/L projetado | forwardPE | Precificação |
| P/VP | priceToBook | Precificação |
| EV/EBITDA | enterpriseToEbitda | Precificação |
| EV/Receita | enterpriseToRevenue | Precificação |

## Resumo executivo (KPIs principais)

| KPI | Valor |
| --- | --- |
| Número de atributos do modelo final | 6 |
| Número de grupos (k) | 2 |
| Silhouette médio (sweep) | 0.4077 |
| Davies-Bouldin médio (sweep) | 1.0912 |
| Silhouette (ajuste final) | 0.4385 |
| Davies-Bouldin (ajuste final) | 1.1514 |
| Eta-quadrado do ISF | 0.1896 |
| Valorização média geral no período | 58.95% |
| p-valor ANOVA convencional | 0.8666 |
| p-valor ANOVA de Welch | 0.7517 |
| p-valor Kruskal-Wallis | 0.8089 |

## Resultados do sweep (1 a 10 atributos)

| Nº de atributos | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.3886 | 1.2330 |
| 2 | 0.3755 | 1.1506 |
| 3 | 0.3895 | 1.1357 |
| 4 | 0.3947 | 1.1594 |
| 5 | 0.4001 | 1.1718 |
| 6 | 0.4077 | 1.0912 |
| 7 | 0.3894 | 1.1909 |
| 8 | 0.3970 | 1.2778 |
| 9 | 0.3848 | 1.1379 |
| 10 | 0.3869 | 1.2498 |

![Silhouette e Davies-Bouldin por número de atributos](figures/silhouette_davies_bouldin.png)

![Variabilidade das métricas nas dez execuções](figures/variabilidade_execucoes.png)

## Modelo final selecionado

- **Atributos utilizados:** operatingMargins, debtToEquity, currentRatio, quickRatio, trailingPE, enterpriseToRevenue
- **Número de grupos (k):** 2
- **Silhouette:** 0.4385
- **Davies-Bouldin:** 1.1514

- **Grupo 0 (62 ações):** PETR4.SA, ITUB4.SA, VALE3.SA, ABEV3.SA, BBDC4.SA, WEGE3.SA, BPAC11.SA, KLBN11.SA, ITSA4.SA, ELET3.SA, ELET6.SA, BBAS3.SA, B3SA3.SA, EMBR3.SA, BBSE3.SA, SUZB3.SA, TIMS3.SA, EQTL3.SA, RENT3.SA, CPLE6.SA, GGBR4.SA, CMIG4.SA, RADL3.SA, EGIE3.SA, CMIN3.SA, MRFG3.SA, PRIO3.SA, BRFS3.SA, TOTS3.SA, ENGI11.SA, CGAS5.SA, HAPV3.SA, SMFT3.SA, HYPE3.SA, LREN3.SA, MULT3.SA, TAEE11.SA, BPAN4.SA, CSNA3.SA, CSAN3.SA, CYRE3.SA, GOAU3.SA, DIRR3.SA, FLRY3.SA, ALPA4.SA, BEEF3.SA, COGN3.SA, BRKM5.SA, JHSF3.SA, IRBR3.SA, CLSC3.SA, YDUQ3.SA, LIGT3.SA, BMGB4.SA, CAML3.SA, SEER3.SA, AZUL4.SA, AALR3.SA, AMAR3.SA, CRPG5.SA, BRPR3.SA, CTSA3.SA
- **Grupo 1 (7 ações):** IGTI11.SA, BRAP4.SA, USIM5.SA, GRND3.SA, FESA4.SA, EVEN3.SA, DOHL3.SA

![Dispersão dos grupos](figures/dispersao_clusters.png)

![Tamanho de cada grupo](figures/tamanho_clusters.png)

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\eta^2_{\text{ISF}} = 0.1896$.

| Indicador | Grupo 0 | Grupo 1 |
| --- | --- | --- |
| Número de ações | 62 | 7 |
| ROE mediano (%) | 12.86 | 8.21 |
| ROA mediano (%) | 4.71 | 0.39 |
| Margem líquida (%) | 11.11 | 0.00 |
| Margem operacional (%) | 18.09 | 0.94 |
| Liquidez corrente | 1.47 | 4.80 |
| Liquidez seca | 1.24 | 2.68 |
| Dívida/patrimônio (%) | 87.33 | 21.63 |
| P/L mediano | 11.87 | 11.87 |
| P/VP mediano | 1.45 | 0.78 |
| ISF médio | 0.4989 | 0.6628 |
| ISF mediano | 0.5076 | 0.6293 |
| Desvio-padrão do ISF | 0.1051 | 0.0907 |

![Perfil fundamentalista médio por grupo](figures/perfil_fundamentalista.png)

![Boxplot do ISF por grupo](figures/solidez_financeira_isf.png)

## Análise retrospectiva da valorização (2019–2024)

| Grupo | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Grupo 0 | 62 | 60.25 | 26.49 | 171.77 |
| Grupo 1 | 7 | 49.12 | 15.95 | 67.23 |

### Verificação dos pressupostos e testes estatísticos

| Teste | Estatística | p-valor |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (n=53) | 0.6013 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (n=7) | 0.6965 | 0.0034 |
| Levene (centrado na mediana) | 0.8030 | 0.3739 |
| ANOVA convencional | 0.0285 | 0.8666 |
| ANOVA de Welch | 0.1030 | 0.7517 |
| Kruskal-Wallis | 0.0585 | 0.8089 |

- **Contraste (Cluster 1 - Cluster 0):** diferença de médias = **-11.13 p.p.** (IC 95% Welch: [-83.66, 61.40]), Hedges' $g$ = **-0.0670**, $\eta^2$ (valorização) = **0.0005**.

![Valorização real por grupo](figures/valorizacao_por_cluster.png)

![Gráfico Q-Q da valorização por grupo](figures/qq_valorizacao.png)

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou **6 atributo(s)** (silhouette médio de **0.4077**, Davies-Bouldin médio de **1.0912**). O ajuste final, determinístico, aplicado a essa configuração formou **2 grupos** (silhouette **0.4385**, Davies-Bouldin **1.1514**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou **18.96%** da variabilidade do ISF ($\eta^2_{\text{ISF}} = 0.1896$). Considerando a valorização histórica das ações no período analisado, o **Grupo 0** teve a maior valorização média (**60.25%**), enquanto o **Grupo 1** teve a menor (**49.12%**), frente a uma valorização média geral de **58.95%** no período. Os testes estatísticos não indicaram diferença significativa na valorização entre os grupos (ANOVA p=0.8666; Welch p=0.7517; Kruskal-Wallis p=0.8089).

## Limitações

- **Amostra pequena:** a base final tem 69 ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Dependência entre observações:** a presença de duas classes de ações da Eletrobras (`ELET3.SA` e `ELET6.SA`) e a exposição comum a fatores macroeconômicos violam parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
