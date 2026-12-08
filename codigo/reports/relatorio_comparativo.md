# Comparação dos experimentos de clustering

Gerado automaticamente em 08/12/2026 09:50.

## Melhores configurações

| Experimento | Nº de atributos | Silhouette médio | Davies-Bouldin médio |
| --- | --- | --- | --- |
| Experimento original | 1 | 0.7938 | 0.2864 |
| Indicadores relativos | 1 | 0.7092 | 0.4902 |
| Diferença (relativo - original) | - | -0.0846 | +0.2038 |

## Comparação do sweep completo

| Nº de atributos | Silhouette original | Davies-Bouldin original | Silhouette relativo | Davies-Bouldin relativo |
| --- | --- | --- | --- | --- |
| 1 | 0.7938 | 0.2864 | 0.7092 | 0.4902 |
| 2 | 0.7440 | 0.4843 | 0.6515 | 0.5634 |
| 3 | 0.7282 | 0.5140 | 0.5080 | 0.8685 |
| 4 | 0.7070 | 0.5559 | 0.3617 | 1.1213 |
| 5 | 0.6840 | 0.6595 | 0.3206 | 1.2317 |
| 6 | 0.6644 | 0.7504 | 0.2993 | 1.2730 |
| 7 | 0.6353 | 0.7839 | 0.2765 | 1.4824 |
| 8 | 0.6101 | 0.8199 | 0.2706 | 1.4969 |
| 9 | 0.5859 | 0.8448 | 0.2426 | 1.6549 |
| 10 | 0.5657 | 0.8807 | 0.2741 | 1.6159 |

![Comparação das métricas no sweep](figures/comparacao_metricas_sweep.png)

## Caracterização financeira dos grupos (Original vs. Relativo)

| Indicador | Orig. G0 | Orig. G1 | Rel. G0 | Rel. G1 |
| --- | --- | --- | --- | --- |
| Número de ações | 63 | 6 | 57 | 12 |
| ROE mediano (%) | 12.86 | 17.16 | 12.86 | 10.55 |
| ROA mediano (%) | 4.69 | 1.82 | 4.93 | 4.18 |
| Margem líquida (%) | 9.73 | 26.78 | 11.07 | 8.06 |
| Margem operacional (%) | 16.84 | 26.02 | 18.59 | 8.32 |
| Liquidez corrente | 1.48 | 1.48 | 1.41 | 3.57 |
| Liquidez seca | 1.24 | 1.24 | 1.21 | 2.37 |
| Dívida/patrimônio (%) | 87.33 | 87.33 | 87.33 | 35.39 |
| ISF médio | 0.5144 | 0.5266 | 0.4924 | 0.6252 |
| ISF mediano | 0.5076 | 0.5241 | 0.5001 | 0.6093 |
| Desvio-padrão do ISF | 0.1198 | 0.0120 | 0.1067 | 0.0849 |

## Síntese geométrica e financeira (ISF)

| Métrica | Original | Relativos |
| --- | --- | --- |
| Silhueta média (sweep) | 0.7938 | 0.7092 |
| Davies-Bouldin médio (sweep) | 0.2864 | 0.4902 |
| Silhueta (ajuste final) | 0.7767 | 0.7110 |
| Davies-Bouldin (ajuste final) | 0.3030 | 0.4852 |
| Número de atributos | 1 | 1 |
| Número de grupos | 2 | 2 |
| Maior ISF médio entre grupos | 0.5266 | 0.6252 |
| Menor ISF médio entre grupos | 0.5144 | 0.4924 |
| Eta-quadrado do ISF | 0.0009 | 0.1960 |

![Comparação do ISF por grupo](figures/comparacao_isf_clusters.png)

![Comparação das dimensões do ISF por grupo](figures/comparacao_dimensoes_isf.png)

## Comparação dos testes estatísticos da valorização

| Teste | Original | Relativos |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (p) | 0.0000 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (p) | 0.8159 | 0.0491 |
| Levene (p) | 0.6497 | 0.5628 |
| ANOVA convencional (p) | 0.9250 | 0.5959 |
| ANOVA de Welch (p) | 0.8746 | 0.4117 |
| Kruskal-Wallis (p) | 0.4449 | 0.0760 |
| Eta-quadrado da valorização | 0.0002 | 0.0049 |

Silhouette maior indica melhor separação dos grupos; Davies-Bouldin menor indica
grupos mais compactos e separados. A linha de diferença é calculada como
**indicadores relativos menos experimento original**.

- [Relatório do experimento original](./relatorio_final.md)
- [Relatório do experimento com indicadores relativos](./experimento_relativo/relatorio_final.md)
