# Comparação dos experimentos de clustering

Gerado automaticamente em 08/12/2026 10:14.

## Melhores configurações

| Experimento | Nº de atributos | Silhouette médio | Davies-Bouldin médio |
| --- | --- | --- | --- |
| Experimento original | 1 | 0.7697 | 0.4442 |
| Indicadores relativos | 1 | 0.7489 | 0.4317 |
| Diferença (relativo - original) | - | -0.0208 | -0.0125 |

## Comparação do sweep completo

| Nº de atributos | Silhouette original | Davies-Bouldin original | Silhouette relativo | Davies-Bouldin relativo |
| --- | --- | --- | --- | --- |
| 1 | 0.7697 | 0.4442 | 0.7489 | 0.4317 |
| 2 | 0.7487 | 0.4804 | 0.6194 | 0.6655 |
| 3 | 0.7332 | 0.5330 | 0.5592 | 0.8533 |
| 4 | 0.7065 | 0.6021 | 0.5015 | 0.9633 |
| 5 | 0.6872 | 0.6724 | 0.4575 | 1.1123 |
| 6 | 0.6676 | 0.7624 | 0.3991 | 1.2326 |
| 7 | 0.6377 | 0.7964 | 0.3795 | 1.2849 |
| 8 | 0.6118 | 0.8326 | 0.3447 | 1.3072 |
| 9 | 0.5870 | 0.8581 | 0.3354 | 1.4183 |
| 10 | 0.5666 | 0.8942 | 0.3065 | 1.4315 |

![Comparação das métricas no sweep](figures/comparacao_metricas_sweep.png)

## Caracterização financeira dos grupos (Original vs. Relativo)

| Indicador | Orig. G0 | Orig. G1 | Rel. G0 | Rel. G1 |
| --- | --- | --- | --- | --- |
| Número de ações | 61 | 8 | 57 | 12 |
| ROE mediano (%) | 12.86 | 12.59 | 12.84 | 17.86 |
| ROA mediano (%) | 4.93 | 2.20 | 4.54 | 5.44 |
| Margem líquida (%) | 9.73 | 19.36 | 11.15 | 9.99 |
| Margem operacional (%) | 17.50 | 24.39 | 17.50 | 18.73 |
| Liquidez corrente | 1.48 | 1.48 | 1.48 | 1.63 |
| Liquidez seca | 1.24 | 1.24 | 1.24 | 1.34 |
| Dívida/patrimônio (%) | 87.33 | 87.33 | 87.33 | 89.05 |
| ISF médio | 0.5185 | 0.4924 | 0.5107 | 0.5383 |
| ISF mediano | 0.5164 | 0.5179 | 0.5164 | 0.5513 |
| Desvio-padrão do ISF | 0.1179 | 0.0866 | 0.1182 | 0.0960 |

## Síntese geométrica e financeira (ISF)

| Métrica | Original | Relativos |
| --- | --- | --- |
| Silhueta média (sweep) | 0.7697 | 0.7489 |
| Davies-Bouldin médio (sweep) | 0.4442 | 0.4317 |
| Silhueta (ajuste final) | 0.7697 | 0.7530 |
| Davies-Bouldin (ajuste final) | 0.4442 | 0.4379 |
| Número de atributos | 1 | 1 |
| Atributos do modelo final | totalCash | trailingPE |
| Frequência da seleção nas repetições | 10/10 | 8/10 |
| Número de grupos | 2 | 2 |
| Maior ISF médio entre grupos | 0.5185 | 0.5383 |
| Menor ISF médio entre grupos | 0.4924 | 0.5107 |
| Eta-quadrado do ISF | 0.0054 | 0.0085 |

![Comparação do ISF por grupo](figures/comparacao_isf_clusters.png)

![Comparação das dimensões do ISF por grupo](figures/comparacao_dimensoes_isf.png)

## Comparação dos testes estatísticos da valorização

| Teste | Original | Relativos |
| --- | --- | --- |
| Shapiro-Wilk — Grupo 0 (p) | 0.0000 | 0.0000 |
| Shapiro-Wilk — Grupo 1 (p) | 0.8283 | 0.2606 |
| Levene (p) | 0.7630 | 0.9327 |
| ANOVA convencional (p) | 0.9413 | 0.5899 |
| ANOVA de Welch (p) | 0.9088 | 0.4790 |
| Kruskal-Wallis (p) | 0.5653 | 0.1780 |
| Eta-quadrado da valorização | 0.0001 | 0.0050 |

Silhouette maior indica melhor separação dos grupos; Davies-Bouldin menor indica
grupos mais compactos e separados. A linha de diferença é calculada como
**indicadores relativos menos experimento original**.

- [Relatório do experimento original](./relatorio_final.md)
- [Relatório do experimento com indicadores relativos](./experimento_relativo/relatorio_final.md)
