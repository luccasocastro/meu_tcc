# Relatório Final — Experimento com Indicadores Financeiros Relativos

Gerado automaticamente em 09/12/2026 12:31.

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
| Silhouette médio (sweep) | 0.6480 |
| Davies-Bouldin médio (sweep) | 0.5426 |
| Silhouette (ajuste final) | 0.6324 |
| Davies-Bouldin (ajuste final) | 0.5938 |
| Eta-quadrado do ISF | 0.2439 |
| Valorização média geral no período | 33.43% |
| p-valor ANOVA convencional | 0.4930 |
| p-valor ANOVA de Welch | 0.4938 |
| p-valor Kruskal-Wallis | 0.6530 |

## Resultados do sweep (1 a 10 atributos)

| Nº de atributos | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.6480 | 0.5426 |
| 2 | 0.5731 | 0.6856 |
| 3 | 0.4753 | 0.8283 |
| 4 | 0.5361 | 0.6000 |
| 5 | 0.4948 | 0.7219 |
| 6 | 0.4813 | 0.7948 |
| 7 | 0.4095 | 0.9198 |
| 8 | 0.4131 | 0.9294 |
| 9 | 0.3852 | 0.9769 |
| 10 | 0.3855 | 1.0070 |

![Silhouette e Davies-Bouldin por número de atributos](figures/silhouette_davies_bouldin.png)

![Variabilidade das métricas nas dez execuções](figures/variabilidade_execucoes.png)

## Modelo final selecionado

- **Atributos utilizados:** operatingMargins (selecionados em 9 de 10 repetições)
- **Número de grupos (k):** 2
- **Silhouette:** 0.6324
- **Davies-Bouldin:** 0.5938

- **Grupo 0 (11 ações):** PETR4.SA, ITUB4.SA, SANB11.SA, AXIA3.SA, B3SA3.SA, BBSE3.SA, TAEE11.SA, EGIE3.SA, RAIL3.SA, MULT3.SA, IGTI3.SA
- **Grupo 1 (42 ações):** VALE3.SA, ABEV3.SA, WEGE3.SA, BBDC4.SA, ITSA4.SA, VIVT3.SA, KLBN11.SA, SBSP3.SA, BBAS3.SA, EMBJ3.SA, SUZB3.SA, TIMS3.SA, GGBR4.SA, EQTL3.SA, VBBR3.SA, UGPA3.SA, MOTV3.SA, CMIG4.SA, RENT3.SA, RADL3.SA, MBRF3.SA, HYPE3.SA, GOAU4.SA, CSAN3.SA, FLRY3.SA, LREN3.SA, CYRE3.SA, MGLU3.SA, BRAP4.SA, USIM5.SA, IRBR3.SA, ECOR3.SA, CSNA3.SA, COGN3.SA, MRVE3.SA, YDUQ3.SA, PCAR3.SA, BRKM5.SA, AMER3.SA, BHIA3.SA, QUAL3.SA, CVCB3.SA

![Dispersão dos grupos](figures/dispersao_clusters.png)

## Estabilidade da seleção de atributos e análise de sensibilidade

Nas 10 repetições da configuração escolhida, o RFE produziu as seleções
abaixo. O modelo final usa a seleção mais frequente; as demais foram ajustadas da mesma forma
como análise de sensibilidade.

| Atributos | Frequência | k | Tamanhos dos grupos | Silhouette | Davies-Bouldin | Eta² do ISF | Kruskal-Wallis (p) | Modelo final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| operatingMargins | 9/10 | 2 | 11 / 42 | 0.6324 | 0.5938 | 0.2439 | 0.6530 | sim |
| trailingPE | 1/10 | 2 | 47 / 6 | 0.7978 | 0.3060 | 0.0055 | 0.0024 |  |

![Tamanho de cada grupo](figures/tamanho_clusters.png)

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\eta^2_{\text{ISF}} = 0.2439$.

| Indicador | Grupo 0 | Grupo 1 |
| --- | --- | --- |
| Número de ações | 11 | 42 |
| ROE mediano (%) | 20.95 | 10.67 |
| ROA mediano (%) | 6.83 | 5.51 |
| Margem líquida (%) | 41.11 | 3.60 |
| Margem operacional (%) | 43.10 | 14.76 |
| Liquidez corrente | 1.81 | 1.55 |
| Liquidez seca | 1.28 | 1.17 |
| Dívida/patrimônio (%) | 82.82 | 82.82 |
| P/L mediano | 9.34 | 11.65 |
| P/VP mediano | 1.71 | 1.08 |
| ISF médio | 0.5920 | 0.4298 |
| ISF mediano | 0.5602 | 0.4597 |
| Desvio-padrão do ISF | 0.1241 | 0.1165 |

![Perfil fundamentalista médio por grupo](figures/perfil_fundamentalista.png)

![Boxplot do ISF por grupo](figures/solidez_financeira_isf.png)

## Análise retrospectiva da valorização (2019–2024)

| Grupo | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Grupo 0 | 11 | 50.85 | 16.60 | 92.21 |
| Grupo 1 | 42 | 28.86 | 20.42 | 94.44 |

### Verificação dos pressupostos e testes estatísticos

| Teste | Estatística | p-valor |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (n=11) | 0.6354 | 0.0001 |
| Shapiro-Wilk — Grupo 1 (n=42) | 0.9447 | 0.0417 |
| Levene (centrado na mediana) | 1.6037 | 0.2111 |
| ANOVA convencional | 0.4768 | 0.4930 |
| ANOVA de Welch | 0.4905 | 0.4938 |
| Kruskal-Wallis | 0.2021 | 0.6530 |

- **Contraste (Cluster 1 - Cluster 0):** diferença de médias = **-21.99 p.p.** (IC 95% Welch: [-88.55, 44.57]), Hedges' $g$ = **-0.2304**, $\eta^2$ (valorização) = **0.0093**.

![Valorização real por grupo](figures/valorizacao_por_cluster.png)

![Gráfico Q-Q da valorização por grupo](figures/qq_valorizacao.png)

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou **1 atributo(s)** (silhouette médio de **0.6480**, Davies-Bouldin médio de **0.5426**). O ajuste final, determinístico, aplicado a essa configuração formou **2 grupos** (silhouette **0.6324**, Davies-Bouldin **0.5938**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou **24.39%** da variabilidade do ISF ($\eta^2_{\text{ISF}} = 0.2439$). Considerando a valorização histórica das ações no período analisado, o **Grupo 0** teve a maior valorização média (**50.85%**), enquanto o **Grupo 1** teve a menor (**28.86%**), frente a uma valorização média geral de **33.43%** no período. Os testes estatísticos não indicaram diferença significativa na valorização entre os grupos (ANOVA p=0.4930; Welch p=0.4938; Kruskal-Wallis p=0.6530).

## Limitações

- **Amostra pequena:** a base final tem 53 ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Viés de sobrevivência:** a amostra parte da carteira teórica do Ibovespa de maio a agosto de 2019, mas ações que deixaram de ser negociadas ou foram incorporadas até a coleta não têm dados no Yahoo Finance e ficaram de fora.
- **Dependência entre observações:** a exposição comum das ações a fatores macroeconômicos viola parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
- **Caráter exploratório do ISF:** a atribuição de pesos iguais às quatro dimensões pode influenciar os resultados e, por utilizar indicadores presentes na própria base, o ISF não configura uma validação externa independente.
