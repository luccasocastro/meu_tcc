# Relatório Final — Experimento com Indicadores Financeiros Relativos

Gerado automaticamente em 08/12/2026 10:14.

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
| Silhouette médio (sweep) | 0.7489 |
| Davies-Bouldin médio (sweep) | 0.4317 |
| Silhouette (ajuste final) | 0.7530 |
| Davies-Bouldin (ajuste final) | 0.4379 |
| Eta-quadrado do ISF | 0.0085 |
| Valorização média geral no período | 58.95% |
| p-valor ANOVA convencional | 0.5899 |
| p-valor ANOVA de Welch | 0.4790 |
| p-valor Kruskal-Wallis | 0.1780 |

## Resultados do sweep (1 a 10 atributos)

| Nº de atributos | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.7489 | 0.4317 |
| 2 | 0.6194 | 0.6655 |
| 3 | 0.5592 | 0.8533 |
| 4 | 0.5015 | 0.9633 |
| 5 | 0.4575 | 1.1123 |
| 6 | 0.3991 | 1.2326 |
| 7 | 0.3795 | 1.2849 |
| 8 | 0.3447 | 1.3072 |
| 9 | 0.3354 | 1.4183 |
| 10 | 0.3065 | 1.4315 |

![Silhouette e Davies-Bouldin por número de atributos](figures/silhouette_davies_bouldin.png)

![Variabilidade das métricas nas dez execuções](figures/variabilidade_execucoes.png)

## Modelo final selecionado

- **Atributos utilizados:** trailingPE (selecionados em 8 de 10 repetições)
- **Número de grupos (k):** 2
- **Silhouette:** 0.7530
- **Davies-Bouldin:** 0.4379

- **Grupo 0 (57 ações):** PETR4.SA, ITUB4.SA, VALE3.SA, ABEV3.SA, BBDC4.SA, ITSA4.SA, ELET3.SA, ELET6.SA, BBAS3.SA, B3SA3.SA, BBSE3.SA, SUZB3.SA, TIMS3.SA, EQTL3.SA, RENT3.SA, CPLE6.SA, GGBR4.SA, CMIG4.SA, EGIE3.SA, CMIN3.SA, MRFG3.SA, PRIO3.SA, BRFS3.SA, CGAS5.SA, HAPV3.SA, HYPE3.SA, LREN3.SA, MULT3.SA, BPAN4.SA, CSNA3.SA, CSAN3.SA, CYRE3.SA, GOAU3.SA, DIRR3.SA, FLRY3.SA, BEEF3.SA, BRAP4.SA, COGN3.SA, USIM5.SA, BRKM5.SA, GRND3.SA, JHSF3.SA, IRBR3.SA, CLSC3.SA, YDUQ3.SA, FESA4.SA, LIGT3.SA, BMGB4.SA, CAML3.SA, SEER3.SA, AZUL4.SA, AALR3.SA, AMAR3.SA, DOHL3.SA, CRPG5.SA, BRPR3.SA, CTSA3.SA
- **Grupo 1 (12 ações):** WEGE3.SA, BPAC11.SA, KLBN11.SA, EMBR3.SA, RADL3.SA, TOTS3.SA, ENGI11.SA, SMFT3.SA, IGTI11.SA, TAEE11.SA, ALPA4.SA, EVEN3.SA

![Dispersão dos grupos](figures/dispersao_clusters.png)

## Estabilidade da seleção de atributos e análise de sensibilidade

Nas 10 repetições da configuração escolhida, o RFE produziu as seleções
abaixo. O modelo final usa a seleção mais frequente; as demais foram ajustadas da mesma forma
como análise de sensibilidade.

| Atributos | Frequência | k | Tamanhos dos grupos | Silhouette | Davies-Bouldin | Eta² do ISF | Kruskal-Wallis (p) | Modelo final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| trailingPE | 8/10 | 2 | 57 / 12 | 0.7530 | 0.4379 | 0.0085 | 0.1780 | sim |
| currentRatio | 1/10 | 2 | 55 / 14 | 0.7047 | 0.5042 | 0.2245 | 0.0968 |  |
| returnOnEquity | 1/10 | 3 | 4 / 61 / 4 | 0.7609 | 0.3100 | 0.3187 | 0.1037 |  |

![Tamanho de cada grupo](figures/tamanho_clusters.png)

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\eta^2_{\text{ISF}} = 0.0085$.

| Indicador | Grupo 0 | Grupo 1 |
| --- | --- | --- |
| Número de ações | 57 | 12 |
| ROE mediano (%) | 12.84 | 17.86 |
| ROA mediano (%) | 4.54 | 5.44 |
| Margem líquida (%) | 11.15 | 9.99 |
| Margem operacional (%) | 17.50 | 18.73 |
| Liquidez corrente | 1.48 | 1.63 |
| Liquidez seca | 1.24 | 1.34 |
| Dívida/patrimônio (%) | 87.33 | 89.05 |
| P/L mediano | 11.87 | 30.28 |
| P/VP mediano | 1.15 | 4.29 |
| ISF médio | 0.5107 | 0.5383 |
| ISF mediano | 0.5164 | 0.5513 |
| Desvio-padrão do ISF | 0.1182 | 0.0960 |

![Perfil fundamentalista médio por grupo](figures/perfil_fundamentalista.png)

![Boxplot do ISF por grupo](figures/solidez_financeira_isf.png)

## Análise retrospectiva da valorização (2019–2024)

| Grupo | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Grupo 0 | 57 | 53.53 | 22.79 | 172.92 |
| Grupo 1 | 12 | 83.13 | 73.58 | 109.06 |

### Verificação dos pressupostos e testes estatísticos

| Teste | Estatística | p-valor |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (n=49) | 0.5566 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (n=11) | 0.9124 | 0.2606 |
| Levene (centrado na mediana) | 0.0072 | 0.9327 |
| ANOVA convencional | 0.2937 | 0.5899 |
| ANOVA de Welch | 0.5180 | 0.4790 |
| Kruskal-Wallis | 1.8140 | 0.1780 |

- **Contraste (Cluster 1 - Cluster 0):** diferença de médias = **+29.60 p.p.** (IC 95% Welch: [-55.49, 114.69]), Hedges' $g$ = **0.1785**, $\eta^2$ (valorização) = **0.0050**.

![Valorização real por grupo](figures/valorizacao_por_cluster.png)

![Gráfico Q-Q da valorização por grupo](figures/qq_valorizacao.png)

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou **1 atributo(s)** (silhouette médio de **0.7489**, Davies-Bouldin médio de **0.4317**). O ajuste final, determinístico, aplicado a essa configuração formou **2 grupos** (silhouette **0.7530**, Davies-Bouldin **0.4379**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou **0.85%** da variabilidade do ISF ($\eta^2_{\text{ISF}} = 0.0085$). Considerando a valorização histórica das ações no período analisado, o **Grupo 1** teve a maior valorização média (**83.13%**), enquanto o **Grupo 0** teve a menor (**53.53%**), frente a uma valorização média geral de **58.95%** no período. Os testes estatísticos não indicaram diferença significativa na valorização entre os grupos (ANOVA p=0.5899; Welch p=0.4790; Kruskal-Wallis p=0.1780).

## Limitações

- **Amostra pequena:** a base final tem 69 ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Dependência entre observações:** a presença de duas classes de ações da Eletrobras (`ELET3.SA` e `ELET6.SA`) e a exposição comum a fatores macroeconômicos violam parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
- **Caráter exploratório do ISF:** a atribuição de pesos iguais às quatro dimensões pode influenciar os resultados e, por utilizar indicadores presentes na própria base, o ISF não configura uma validação externa independente.
