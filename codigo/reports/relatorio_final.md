# Relatório Final — Seleção de Ações via Clustering Não Supervisionado

Gerado automaticamente em 02/12/2026 15:35.

## Resumo executivo (KPIs principais)

| KPI | Valor |
| --- | --- |
| Número de atributos do modelo final | 2 |
| Número de grupos (k) | 2 |
| Silhouette médio (sweep) | 0.6729 |
| Davies-Bouldin médio (sweep) | 0.6510 |
| Silhouette (ajuste final) | 0.7487 |
| Davies-Bouldin (ajuste final) | 0.4804 |
| Eta-quadrado do ISF | 0.0048 |
| Valorização média geral no período | 58.95% |
| p-valor ANOVA convencional | 0.9250 |
| p-valor ANOVA de Welch | 0.8746 |
| p-valor Kruskal-Wallis | 0.4449 |

## Resultados do sweep (1 a 10 atributos)

| Nº de atributos | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.6691 | 0.6774 |
| 2 | 0.6729 | 0.6510 |
| 3 | 0.6729 | 0.6510 |
| 4 | 0.6729 | 0.6510 |
| 5 | 0.6723 | 0.6557 |
| 6 | 0.6723 | 0.6557 |
| 7 | 0.6682 | 0.6806 |
| 8 | 0.6729 | 0.6510 |
| 9 | 0.6723 | 0.6557 |
| 10 | 0.6729 | 0.6510 |

![Silhouette e Davies-Bouldin por número de atributos](figures/silhouette_davies_bouldin.png)

![Variabilidade das métricas nas dez execuções](figures/variabilidade_execucoes.png)

## Modelo final selecionado

- **Atributos utilizados:** totalCash, totalDebt
- **Número de grupos (k):** 2
- **Silhouette:** 0.7487
- **Davies-Bouldin:** 0.4804

- **Grupo 0 (60 ações):** PETR4.SA, ABEV3.SA, WEGE3.SA, KLBN11.SA, ITSA4.SA, B3SA3.SA, EMBR3.SA, BBSE3.SA, TIMS3.SA, EQTL3.SA, RENT3.SA, CPLE6.SA, GGBR4.SA, CMIG4.SA, RADL3.SA, EGIE3.SA, CMIN3.SA, PRIO3.SA, BRFS3.SA, TOTS3.SA, ENGI11.SA, CGAS5.SA, HAPV3.SA, SMFT3.SA, HYPE3.SA, IGTI11.SA, LREN3.SA, MULT3.SA, TAEE11.SA, BPAN4.SA, CSNA3.SA, CSAN3.SA, CYRE3.SA, GOAU3.SA, DIRR3.SA, FLRY3.SA, ALPA4.SA, BEEF3.SA, BRAP4.SA, COGN3.SA, USIM5.SA, BRKM5.SA, GRND3.SA, JHSF3.SA, IRBR3.SA, CLSC3.SA, YDUQ3.SA, FESA4.SA, LIGT3.SA, BMGB4.SA, CAML3.SA, EVEN3.SA, SEER3.SA, AZUL4.SA, AALR3.SA, AMAR3.SA, DOHL3.SA, CRPG5.SA, BRPR3.SA, CTSA3.SA
- **Grupo 1 (9 ações):** ITUB4.SA, VALE3.SA, BBDC4.SA, BPAC11.SA, ELET3.SA, ELET6.SA, BBAS3.SA, SUZB3.SA, MRFG3.SA

![Dispersão dos grupos](figures/dispersao_clusters.png)

![Tamanho de cada grupo](figures/tamanho_clusters.png)

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\eta^2_{\text{ISF}} = 0.0048$.

| Indicador | Grupo 0 | Grupo 1 |
| --- | --- | --- |
| Número de ações | 60 | 9 |
| ROE mediano (%) | 12.86 | 12.84 |
| ROA mediano (%) | 4.84 | 2.34 |
| Margem líquida (%) | 9.44 | 15.26 |
| Margem operacional (%) | 17.40 | 23.69 |
| Liquidez corrente | 1.48 | 1.48 |
| Liquidez seca | 1.24 | 1.24 |
| Dívida/patrimônio (%) | 87.33 | 87.33 |
| P/L mediano | 11.87 | 9.72 |
| P/VP mediano | 1.40 | 1.23 |
| ISF médio | 0.5186 | 0.4951 |
| ISF mediano | 0.5136 | 0.5177 |
| Desvio-padrão do ISF | 0.1189 | 0.0814 |

![Perfil fundamentalista médio por grupo](figures/perfil_fundamentalista.png)

![Boxplot do ISF por grupo](figures/solidez_financeira_isf.png)

## Análise retrospectiva da valorização (2019–2024)

| Grupo | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Grupo 0 | 60 | 58.29 | 24.24 | 169.73 |
| Grupo 1 | 9 | 64.96 | 57.79 | 83.78 |

### Verificação dos pressupostos e testes estatísticos

| Teste | Estatística | p-valor |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (n=54) | 0.5904 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (n=6) | 0.9595 | 0.8159 |
| Levene (centrado na mediana) | 0.2084 | 0.6497 |
| ANOVA convencional | 0.0089 | 0.9250 |
| ANOVA de Welch | 0.0262 | 0.8746 |
| Kruskal-Wallis | 0.5835 | 0.4449 |

- **Contraste (Cluster 1 - Cluster 0):** diferença de médias = **+6.68 p.p.** (IC 95% Welch: [-84.81, 98.16]), Hedges' $g$ = **0.0402**, $\eta^2$ (valorização) = **0.0002**.

![Valorização real por grupo](figures/valorizacao_por_cluster.png)

![Gráfico Q-Q da valorização por grupo](figures/qq_valorizacao.png)

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou **2 atributo(s)** (silhouette médio de **0.6729**, Davies-Bouldin médio de **0.6510**). O ajuste final, determinístico, aplicado a essa configuração formou **2 grupos** (silhouette **0.7487**, Davies-Bouldin **0.4804**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou **0.48%** da variabilidade do ISF ($\eta^2_{\text{ISF}} = 0.0048$). Considerando a valorização histórica das ações no período analisado, o **Grupo 1** teve a maior valorização média (**64.96%**), enquanto o **Grupo 0** teve a menor (**58.29%**), frente a uma valorização média geral de **58.95%** no período. Os testes estatísticos não indicaram diferença significativa na valorização entre os grupos (ANOVA p=0.9250; Welch p=0.8746; Kruskal-Wallis p=0.4449).

## Limitações

- **Amostra pequena:** a base final tem 69 ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Dependência entre observações:** a presença de duas classes de ações da Eletrobras (`ELET3.SA` e `ELET6.SA`) e a exposição comum a fatores macroeconômicos violam parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
