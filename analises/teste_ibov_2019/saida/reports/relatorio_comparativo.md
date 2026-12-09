# Comparação dos experimentos de clustering

Gerado automaticamente em 09/12/2026 12:09.

## Melhores configurações

| Experimento | Nº de atributos | Silhouette médio | Davies-Bouldin médio |
| --- | --- | --- | --- |
| Experimento original | 1 | 0.9140 | 0.0885 |
| Indicadores relativos | 1 | 0.6480 | 0.5426 |
| Diferença (relativo - original) | - | -0.2660 | +0.4541 |

## Comparação do sweep completo

| Nº de atributos | Silhouette original | Davies-Bouldin original | Silhouette relativo | Davies-Bouldin relativo |
| --- | --- | --- | --- | --- |
| 1 | 0.9140 | 0.0885 | 0.6480 | 0.5426 |
| 2 | 0.8992 | 0.1611 | 0.5731 | 0.6856 |
| 3 | 0.8621 | 0.2327 | 0.4753 | 0.8283 |
| 4 | 0.8039 | 0.3042 | 0.5361 | 0.6000 |
| 5 | 0.7592 | 0.3527 | 0.4948 | 0.7219 |
| 6 | 0.7224 | 0.4165 | 0.4813 | 0.7948 |
| 7 | 0.6897 | 0.4754 | 0.4095 | 0.9198 |
| 8 | 0.6547 | 0.6366 | 0.4131 | 0.9294 |
| 9 | 0.6322 | 0.6868 | 0.3852 | 0.9769 |
| 10 | 0.6104 | 0.7087 | 0.3855 | 1.0070 |

![Comparação das métricas no sweep](figures/comparacao_metricas_sweep.png)

## Caracterização financeira dos grupos (Original vs. Relativo)

| Indicador | Orig. G0 | Orig. G1 | Rel. G0 | Rel. G1 |
| --- | --- | --- | --- | --- |
| Número de ações | 5 | 48 | 11 | 42 |
| ROE mediano (%) | 14.19 | 13.57 | 20.95 | 10.67 |
| ROA mediano (%) | 1.54 | 6.03 | 6.83 | 5.51 |
| Margem líquida (%) | 27.27 | 5.26 | 41.11 | 3.60 |
| Margem operacional (%) | 36.56 | 16.37 | 43.10 | 14.76 |
| Liquidez corrente | 1.56 | 1.62 | 1.81 | 1.55 |
| Liquidez seca | 1.20 | 1.23 | 1.28 | 1.17 |
| Dívida/patrimônio (%) | 82.82 | 82.82 | 82.82 | 82.82 |
| ISF médio | 0.4935 | 0.4603 | 0.5920 | 0.4298 |
| ISF mediano | 0.4808 | 0.4732 | 0.5602 | 0.4597 |
| Desvio-padrão do ISF | 0.0239 | 0.1409 | 0.1241 | 0.1165 |

## Síntese geométrica e financeira (ISF)

| Métrica | Original | Relativos |
| --- | --- | --- |
| Silhueta média (sweep) | 0.9140 | 0.6480 |
| Davies-Bouldin médio (sweep) | 0.0885 | 0.5426 |
| Silhueta (ajuste final) | 0.9140 | 0.6324 |
| Davies-Bouldin (ajuste final) | 0.0885 | 0.5938 |
| Número de atributos | 1 | 1 |
| Atributos do modelo final | totalDebt | operatingMargins |
| Frequência da seleção nas repetições | 10/10 | 9/10 |
| Número de grupos | 2 | 2 |
| Maior ISF médio entre grupos | 0.4935 | 0.5920 |
| Menor ISF médio entre grupos | 0.4603 | 0.4298 |
| Eta-quadrado do ISF | 0.0053 | 0.2439 |

![Comparação do ISF por grupo](figures/comparacao_isf_clusters.png)

![Comparação das dimensões do ISF por grupo](figures/comparacao_dimensoes_isf.png)

## Comparação dos testes estatísticos da valorização

| Teste | Original | Relativos |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (p) | 0.0401 | 0.0001 |
| Shapiro-Wilk — Grupo 1 (p) | 0.0320 | 0.0417 |
| Levene (p) | 0.6258 | 0.2111 |
| ANOVA convencional (p) | 0.4615 | 0.4930 |
| ANOVA de Welch (p) | 0.6367 | 0.4938 |
| Kruskal-Wallis (p) | 0.9031 | 0.6530 |
| Eta-quadrado da valorização | 0.0107 | 0.0093 |

Silhouette maior indica melhor separação dos grupos; Davies-Bouldin menor indica
grupos mais compactos e separados. A linha de diferença é calculada como
**indicadores relativos menos experimento original**.

- [Relatório do experimento original](./relatorio_final.md)
- [Relatório do experimento com indicadores relativos](./experimento_relativo/relatorio_final.md)
