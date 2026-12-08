# Relatório Final — Experimento com Indicadores Financeiros Relativos

Gerado automaticamente em 08/12/2026 09:50.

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
| Número de atributos do modelo final | 1 |
| Número de grupos (k) | 2 |
| Silhouette médio (sweep) | 0.7092 |
| Davies-Bouldin médio (sweep) | 0.4902 |
| Silhouette (ajuste final) | 0.7110 |
| Davies-Bouldin (ajuste final) | 0.4852 |
| Eta-quadrado do ISF | 0.1960 |
| Valorização média geral no período | 58.95% |
| p-valor ANOVA convencional | 0.5959 |
| p-valor ANOVA de Welch | 0.4117 |
| p-valor Kruskal-Wallis | 0.0760 |

## Resultados do sweep (1 a 10 atributos)

| Nº de atributos | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.7092 | 0.4902 |
| 2 | 0.6515 | 0.5634 |
| 3 | 0.5080 | 0.8685 |
| 4 | 0.3617 | 1.1213 |
| 5 | 0.3206 | 1.2317 |
| 6 | 0.2993 | 1.2730 |
| 7 | 0.2765 | 1.4824 |
| 8 | 0.2706 | 1.4969 |
| 9 | 0.2426 | 1.6549 |
| 10 | 0.2741 | 1.6159 |

![Silhouette e Davies-Bouldin por número de atributos](figures/silhouette_davies_bouldin.png)

![Variabilidade das métricas nas dez execuções](figures/variabilidade_execucoes.png)

## Modelo final selecionado

- **Atributos utilizados:** currentRatio
- **Número de grupos (k):** 2
- **Silhouette:** 0.7110
- **Davies-Bouldin:** 0.4852

- **Grupo 0 (57 ações):** PETR4.SA, ITUB4.SA, VALE3.SA, ABEV3.SA, BBDC4.SA, WEGE3.SA, BPAC11.SA, KLBN11.SA, ITSA4.SA, ELET3.SA, ELET6.SA, BBAS3.SA, B3SA3.SA, EMBR3.SA, BBSE3.SA, TIMS3.SA, EQTL3.SA, RENT3.SA, CPLE6.SA, CMIG4.SA, RADL3.SA, EGIE3.SA, CMIN3.SA, MRFG3.SA, PRIO3.SA, BRFS3.SA, TOTS3.SA, ENGI11.SA, CGAS5.SA, HAPV3.SA, SMFT3.SA, HYPE3.SA, LREN3.SA, MULT3.SA, TAEE11.SA, BPAN4.SA, CSNA3.SA, CSAN3.SA, FLRY3.SA, ALPA4.SA, BEEF3.SA, COGN3.SA, BRKM5.SA, JHSF3.SA, IRBR3.SA, CLSC3.SA, YDUQ3.SA, LIGT3.SA, BMGB4.SA, CAML3.SA, SEER3.SA, AZUL4.SA, AALR3.SA, AMAR3.SA, CRPG5.SA, BRPR3.SA, CTSA3.SA
- **Grupo 1 (12 ações):** SUZB3.SA, GGBR4.SA, IGTI11.SA, CYRE3.SA, GOAU3.SA, DIRR3.SA, BRAP4.SA, USIM5.SA, GRND3.SA, FESA4.SA, EVEN3.SA, DOHL3.SA

![Dispersão dos grupos](figures/dispersao_clusters.png)

![Tamanho de cada grupo](figures/tamanho_clusters.png)

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\eta^2_{\text{ISF}} = 0.1960$.

| Indicador | Grupo 0 | Grupo 1 |
| --- | --- | --- |
| Número de ações | 57 | 12 |
| ROE mediano (%) | 12.86 | 10.55 |
| ROA mediano (%) | 4.93 | 4.18 |
| Margem líquida (%) | 11.07 | 8.06 |
| Margem operacional (%) | 18.59 | 8.32 |
| Liquidez corrente | 1.41 | 3.57 |
| Liquidez seca | 1.21 | 2.37 |
| Dívida/patrimônio (%) | 87.33 | 35.39 |
| P/L mediano | 11.87 | 10.31 |
| P/VP mediano | 1.55 | 0.80 |
| ISF médio | 0.4924 | 0.6252 |
| ISF mediano | 0.5001 | 0.6093 |
| Desvio-padrão do ISF | 0.1067 | 0.0849 |

![Perfil fundamentalista médio por grupo](figures/perfil_fundamentalista.png)

![Boxplot do ISF por grupo](figures/solidez_financeira_isf.png)

## Análise retrospectiva da valorização (2019–2024)

| Grupo | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Grupo 0 | 57 | 53.32 | 20.42 | 178.00 |
| Grupo 1 | 12 | 81.50 | 57.50 | 77.07 |

### Verificação dos pressupostos e testes estatísticos

| Teste | Estatística | p-valor |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (n=48) | 0.5685 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (n=12) | 0.8601 | 0.0491 |
| Levene (centrado na mediana) | 0.3387 | 0.5628 |
| ANOVA convencional | 0.2844 | 0.5959 |
| ANOVA de Welch | 0.6874 | 0.4117 |
| Kruskal-Wallis | 3.1475 | 0.0760 |

- **Contraste (Cluster 1 - Cluster 0):** diferença de médias = **+28.18 p.p.** (IC 95% Welch: [-40.40, 96.75]), Hedges' $g$ = **0.1699**, $\eta^2$ (valorização) = **0.0049**.

![Valorização real por grupo](figures/valorizacao_por_cluster.png)

![Gráfico Q-Q da valorização por grupo](figures/qq_valorizacao.png)

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou **1 atributo(s)** (silhouette médio de **0.7092**, Davies-Bouldin médio de **0.4902**). O ajuste final, determinístico, aplicado a essa configuração formou **2 grupos** (silhouette **0.7110**, Davies-Bouldin **0.4852**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou **19.60%** da variabilidade do ISF ($\eta^2_{\text{ISF}} = 0.1960$). Considerando a valorização histórica das ações no período analisado, o **Grupo 1** teve a maior valorização média (**81.50%**), enquanto o **Grupo 0** teve a menor (**53.32%**), frente a uma valorização média geral de **58.95%** no período. Os testes estatísticos não indicaram diferença significativa na valorização entre os grupos (ANOVA p=0.5959; Welch p=0.4117; Kruskal-Wallis p=0.0760).

## Limitações

- **Amostra pequena:** a base final tem 69 ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Dependência entre observações:** a presença de duas classes de ações da Eletrobras (`ELET3.SA` e `ELET6.SA`) e a exposição comum a fatores macroeconômicos violam parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
- **Caráter exploratório do ISF:** a atribuição de pesos iguais às quatro dimensões pode influenciar os resultados e, por utilizar indicadores presentes na própria base, o ISF não configura uma validação externa independente.
