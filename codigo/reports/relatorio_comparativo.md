# Comparação dos experimentos de clustering

Gerado automaticamente em 02/12/2026 15:35.

## Melhores configurações

| Experimento | Nº de atributos | Silhouette médio | Davies-Bouldin médio |
| --- | --- | --- | --- |
| Experimento original | 2 | 0.6729 | 0.6510 |
| Indicadores relativos | 6 | 0.4077 | 1.0912 |
| Diferença (relativo - original) | - | -0.2651 | +0.4403 |

## Comparação do sweep completo

| Nº de atributos | Silhouette original | Davies-Bouldin original | Silhouette relativo | Davies-Bouldin relativo |
| --- | --- | --- | --- | --- |
| 1 | 0.6691 | 0.6774 | 0.3886 | 1.2330 |
| 2 | 0.6729 | 0.6510 | 0.3755 | 1.1506 |
| 3 | 0.6729 | 0.6510 | 0.3895 | 1.1357 |
| 4 | 0.6729 | 0.6510 | 0.3947 | 1.1594 |
| 5 | 0.6723 | 0.6557 | 0.4001 | 1.1718 |
| 6 | 0.6723 | 0.6557 | 0.4077 | 1.0912 |
| 7 | 0.6682 | 0.6806 | 0.3894 | 1.1909 |
| 8 | 0.6729 | 0.6510 | 0.3970 | 1.2778 |
| 9 | 0.6723 | 0.6557 | 0.3848 | 1.1379 |
| 10 | 0.6729 | 0.6510 | 0.3869 | 1.2498 |

![Comparação das métricas no sweep](figures/comparacao_metricas_sweep.png)

## Caracterização financeira dos grupos (Original vs. Relativo)

| Indicador | Orig. G0 | Orig. G1 | Rel. G0 | Rel. G1 |
| --- | --- | --- | --- | --- |
| Número de ações | 60 | 9 | 62 | 7 |
| ROE mediano (%) | 12.86 | 12.84 | 12.86 | 8.21 |
| ROA mediano (%) | 4.84 | 2.34 | 4.71 | 0.39 |
| Margem líquida (%) | 9.44 | 15.26 | 11.11 | 0.00 |
| Margem operacional (%) | 17.40 | 23.69 | 18.09 | 0.94 |
| Liquidez corrente | 1.48 | 1.48 | 1.47 | 4.80 |
| Liquidez seca | 1.24 | 1.24 | 1.24 | 2.68 |
| Dívida/patrimônio (%) | 87.33 | 87.33 | 87.33 | 21.63 |
| ISF médio | 0.5186 | 0.4951 | 0.4989 | 0.6628 |
| ISF mediano | 0.5136 | 0.5177 | 0.5076 | 0.6293 |
| Desvio-padrão do ISF | 0.1189 | 0.0814 | 0.1051 | 0.0907 |

## Síntese geométrica e financeira (ISF)

| Métrica | Original | Relativos |
| --- | --- | --- |
| Silhueta média (sweep) | 0.6729 | 0.4077 |
| Davies-Bouldin médio (sweep) | 0.6510 | 1.0912 |
| Silhueta (ajuste final) | 0.7487 | 0.4385 |
| Davies-Bouldin (ajuste final) | 0.4804 | 1.1514 |
| Número de atributos | 2 | 6 |
| Número de grupos | 2 | 2 |
| Maior ISF médio entre grupos | 0.5186 | 0.6628 |
| Menor ISF médio entre grupos | 0.4951 | 0.4989 |
| Eta-quadrado do ISF | 0.0048 | 0.1896 |

![Comparação do ISF por grupo](figures/comparacao_isf_clusters.png)

![Comparação das dimensões do ISF por grupo](figures/comparacao_dimensoes_isf.png)

## Comparação dos testes estatísticos da valorização

| Teste | Original | Relativos |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (p) | 0.0000 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (p) | 0.8159 | 0.0034 |
| Levene (p) | 0.6497 | 0.3739 |
| ANOVA convencional (p) | 0.9250 | 0.8666 |
| ANOVA de Welch (p) | 0.8746 | 0.7517 |
| Kruskal-Wallis (p) | 0.4449 | 0.8089 |
| Eta-quadrado da valorização | 0.0002 | 0.0005 |

Silhouette maior indica melhor separação dos grupos; Davies-Bouldin menor indica
grupos mais compactos e separados. A linha de diferença é calculada como
**indicadores relativos menos experimento original**.

- [Relatório do experimento original](./relatorio_final.md)
- [Relatório do experimento com indicadores relativos](./experimento_relativo/relatorio_final.md)
