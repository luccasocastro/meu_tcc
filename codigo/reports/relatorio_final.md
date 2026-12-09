# Relatório Final — Seleção de Ações via Clustering Não Supervisionado

Gerado automaticamente em 09/12/2026 12:31.

## Resumo executivo (KPIs principais)

| KPI | Valor |
| --- | --- |
| Número de atributos do modelo final | 1 |
| Número de grupos (k) | 2 |
| Silhouette médio (sweep) | 0.9140 |
| Davies-Bouldin médio (sweep) | 0.0885 |
| Silhouette (ajuste final) | 0.9140 |
| Davies-Bouldin (ajuste final) | 0.0885 |
| Eta-quadrado do ISF | 0.0053 |
| Valorização média geral no período | 33.43% |
| p-valor ANOVA convencional | 0.4615 |
| p-valor ANOVA de Welch | 0.6367 |
| p-valor Kruskal-Wallis | 0.9031 |

## Resultados do sweep (1 a 10 atributos)

| Nº de atributos | Silhouette (médio) | Davies-Bouldin (médio) |
| --- | --- | --- |
| 1 | 0.9140 | 0.0885 |
| 2 | 0.8992 | 0.1611 |
| 3 | 0.8621 | 0.2327 |
| 4 | 0.8039 | 0.3042 |
| 5 | 0.7592 | 0.3527 |
| 6 | 0.7224 | 0.4165 |
| 7 | 0.6897 | 0.4754 |
| 8 | 0.6547 | 0.6366 |
| 9 | 0.6322 | 0.6868 |
| 10 | 0.6104 | 0.7087 |

![Silhouette e Davies-Bouldin por número de atributos](figures/silhouette_davies_bouldin.png)

![Variabilidade das métricas nas dez execuções](figures/variabilidade_execucoes.png)

## Modelo final selecionado

- **Atributos utilizados:** totalDebt (selecionados em 10 de 10 repetições)
- **Número de grupos (k):** 2
- **Silhouette:** 0.9140
- **Davies-Bouldin:** 0.0885

- **Grupo 0 (5 ações):** PETR4.SA, ITUB4.SA, BBDC4.SA, SANB11.SA, BBAS3.SA
- **Grupo 1 (48 ações):** VALE3.SA, ABEV3.SA, WEGE3.SA, ITSA4.SA, AXIA3.SA, VIVT3.SA, KLBN11.SA, SBSP3.SA, EMBJ3.SA, B3SA3.SA, BBSE3.SA, SUZB3.SA, TIMS3.SA, GGBR4.SA, EQTL3.SA, TAEE11.SA, VBBR3.SA, EGIE3.SA, UGPA3.SA, MOTV3.SA, CMIG4.SA, RENT3.SA, RAIL3.SA, RADL3.SA, MBRF3.SA, HYPE3.SA, GOAU4.SA, MULT3.SA, CSAN3.SA, FLRY3.SA, LREN3.SA, CYRE3.SA, MGLU3.SA, BRAP4.SA, USIM5.SA, IRBR3.SA, ECOR3.SA, CSNA3.SA, COGN3.SA, IGTI3.SA, MRVE3.SA, YDUQ3.SA, PCAR3.SA, BRKM5.SA, AMER3.SA, BHIA3.SA, QUAL3.SA, CVCB3.SA

![Dispersão dos grupos](figures/dispersao_clusters.png)

## Estabilidade da seleção de atributos e análise de sensibilidade

Nas 10 repetições da configuração escolhida, o RFE produziu as seleções
abaixo. O modelo final usa a seleção mais frequente; as demais foram ajustadas da mesma forma
como análise de sensibilidade.

| Atributos | Frequência | k | Tamanhos dos grupos | Silhouette | Davies-Bouldin | Eta² do ISF | Kruskal-Wallis (p) | Modelo final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| totalDebt | 10/10 | 2 | 5 / 48 | 0.9140 | 0.0885 | 0.0053 | 0.9031 | sim |

![Tamanho de cada grupo](figures/tamanho_clusters.png)

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\eta^2_{\text{ISF}} = 0.0053$.

| Indicador | Grupo 0 | Grupo 1 |
| --- | --- | --- |
| Número de ações | 5 | 48 |
| ROE mediano (%) | 14.19 | 13.57 |
| ROA mediano (%) | 1.54 | 6.03 |
| Margem líquida (%) | 27.27 | 5.26 |
| Margem operacional (%) | 36.56 | 16.37 |
| Liquidez corrente | 1.56 | 1.62 |
| Liquidez seca | 1.20 | 1.23 |
| Dívida/patrimônio (%) | 82.82 | 82.82 |
| P/L mediano | 8.21 | 11.65 |
| P/VP mediano | 0.81 | 1.25 |
| ISF médio | 0.4935 | 0.4603 |
| ISF mediano | 0.4808 | 0.4732 |
| Desvio-padrão do ISF | 0.0239 | 0.1409 |

![Perfil fundamentalista médio por grupo](figures/perfil_fundamentalista.png)

![Boxplot do ISF por grupo](figures/solidez_financeira_isf.png)

## Análise retrospectiva da valorização (2019–2024)

| Grupo | Nº de ações | Valorização média (%) | Valorização mediana (%) | Desvio-padrão (%) |
| --- | --- | --- | --- | --- |
| Grupo 0 | 5 | 63.09 | 14.38 | 141.50 |
| Grupo 1 | 48 | 30.34 | 20.42 | 88.72 |

### Verificação dos pressupostos e testes estatísticos

| Teste | Estatística | p-valor |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (n=5) | 0.7642 | 0.0401 |
| Shapiro-Wilk — Grupo 1 (n=48) | 0.9476 | 0.0320 |
| Levene (centrado na mediana) | 0.2406 | 0.6258 |
| ANOVA convencional | 0.5505 | 0.4615 |
| ANOVA de Welch | 0.2574 | 0.6367 |
| Kruskal-Wallis | 0.0148 | 0.9031 |

- **Contraste (Cluster 1 - Cluster 0):** diferença de médias = **-32.75 p.p.** (IC 95% Welch: [-206.69, 141.19]), Hedges' $g$ = **-0.3435**, $\eta^2$ (valorização) = **0.0107**.

![Valorização real por grupo](figures/valorizacao_por_cluster.png)

![Gráfico Q-Q da valorização por grupo](figures/qq_valorizacao.png)

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos](figures/ranking_features.png)

## Considerações finais

Com base na execução do pipeline, entre as 10 configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou **1 atributo(s)** (silhouette médio de **0.9140**, Davies-Bouldin médio de **0.0885**). O ajuste final, determinístico, aplicado a essa configuração formou **2 grupos** (silhouette **0.9140**, Davies-Bouldin **0.0885**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou **0.53%** da variabilidade do ISF ($\eta^2_{\text{ISF}} = 0.0053$). Considerando a valorização histórica das ações no período analisado, o **Grupo 0** teve a maior valorização média (**63.09%**), enquanto o **Grupo 1** teve a menor (**30.34%**), frente a uma valorização média geral de **33.43%** no período. Os testes estatísticos não indicaram diferença significativa na valorização entre os grupos (ANOVA p=0.4615; Welch p=0.6367; Kruskal-Wallis p=0.9031).

## Limitações

- **Amostra pequena:** a base final tem 53 ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Viés de sobrevivência:** a amostra parte da carteira teórica do Ibovespa de maio a agosto de 2019, mas ações que deixaram de ser negociadas ou foram incorporadas até a coleta não têm dados no Yahoo Finance e ficaram de fora.
- **Dependência entre observações:** a exposição comum das ações a fatores macroeconômicos viola parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
- **Caráter exploratório do ISF:** a atribuição de pesos iguais às quatro dimensões pode influenciar os resultados e, por utilizar indicadores presentes na própria base, o ISF não configura uma validação externa independente.
