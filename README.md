# MEU TCC — Seleção de Ações via Clustering Não Supervisionado

Projeto de Trabalho de Conclusão de Curso que aplica aprendizado de máquina não supervisionado
(clustering) sobre dados fundamentalistas de ações da B3 (iBovespa), com o objetivo de agrupar
ativos com perfis financeiros semelhantes e, em seguida, verificar se esses agrupamentos se
relacionam com a valorização real que cada ação teve no período histórico analisado.

## Objetivo

Investigar se indicadores fundamentalistas (P/L, P/VP, ROE, margens, endividamento, etc.) são
suficientes para agrupar ações da B3 em clusters coerentes via KMeans, e comparar esses
agrupamentos com a valorização percentual real de cada ação ao longo de um período histórico —
como forma de avaliar se a análise fundamentalista, isoladamente, ajuda a antecipar desempenho.

## Estrutura do projeto

```
meu_tcc/
├── codigo/
│   ├── main.py              # ponto de entrada: executa o pipeline completo
│   ├── requirements.txt     # dependências Python
│   ├── data/
│   │   ├── dados_completos_e_limpos.csv                  # base fundamentalista já tratada
│   │   └── dados_completos_e_limpos_com_valorizacao.csv  # base + valorização real (saída)
│   ├── reports/
│   │   ├── relatorio_final.md         # relatório do experimento original
│   │   ├── relatorio_comparativo.md   # comparação original × indicadores relativos
│   │   ├── figures/                   # gráficos do experimento original e da comparação
│   │   └── experimento_relativo/      # relatório e gráficos do experimento relativo
│   └── src/
│       ├── config.py           # tickers (iBovespa) e os 13 indicadores relativos
│       ├── data_collection.py  # coleta de dados via yfinance
│       ├── cleaning.py         # limpeza, tratamento de outliers e normalização
│       ├── features.py         # seleção de features (RFE não supervisionado)
│       ├── clustering.py       # busca de clusters com KMeans e avaliação
│       ├── reporting.py        # gera o relatório final (KPIs, gráficos, considerações)
│       └── pipeline.py         # orquestra todas as etapas acima
├── TCC2_latex/               # texto do TCC em LaTeX (tcc.tex, figuras, referências, PDF)
├── artigos-uteis/            # artigos acadêmicos usados como referência teórica
└── LICENSE
```

## Requisitos e instalação

```bash
cd codigo
python -m venv ../venv
source ../venv/bin/activate
pip install -r requirements.txt
```

## Como executar

```bash
cd codigo
python main.py
```

Por padrão o pipeline **não** consulta a API do Yahoo Finance a cada execução — ele lê a base já
coletada e tratada em `codigo/data/dados_completos_e_limpos.csv`. Para buscar dados novos (mais
lento e sujeito a falhas/limite de requisições), edite a chamada em `main.py` para
`run(buscar_on_yf=True)`.

## Como o código funciona, etapa por etapa

O pipeline é executado por `src/pipeline.py:run()` e passa pelas seguintes etapas, nesta ordem:

### 1. Coleta de dados fundamentalistas (`src/data_collection.py`)

- **`get_fundamental_data1()`** — para cada ticker em `src/config.py` (ações do iBovespa),
  consulta a API do Yahoo Finance (`yfinance`) e extrai indicadores fundamentalistas: valor de
  mercado, P/L, P/VP, margens, ROE, ROA, endividamento, caixa, dívida, fluxo de caixa livre, entre
  outros. Cada ticker é consultado individualmente com uma pausa de 1 segundo entre requisições
  para evitar bloqueio pela API, e falhas em tickers específicos são capturadas e ignoradas
  (o ticker simplesmente fica de fora do resultado).
- **`calcular_valorizacao(acoes, data_inicio, data_fim)`** — dado um intervalo de datas, baixa o
  preço de fechamento histórico de cada ação e calcula a valorização percentual entre o preço
  inicial e o final do período. É usada ao final do pipeline para validar os clusters encontrados
  contra o desempenho real das ações.

### 2. Limpeza e tratamento dos dados (`src/cleaning.py`)

- **`remove_nan_records`** — remove linhas com valores ausentes.
- **`remove_infinity_records`** — remove linhas com valores infinitos (que podem surgir de
  divisões por zero em indicadores como dívida/patrimônio).
- **`remove_empty_rows_and_columns`** — remove linhas totalmente vazias (exceto a coluna de
  ticker) e colunas totalmente vazias.
- **`ajustar_outliers`** — aplica winsorização iterativa (até 10 rodadas): valores além de 3
  desvios-padrão da média são "achatados" para o limite de 3 desvios, reduzindo o impacto de
  outliers extremos sem descartar as linhas.
- **`normalize_data`** — normaliza todas as colunas numéricas para o intervalo [0, 1] via
  Min-Max Scaling (`MinMaxScaler`), preservando colunas não numéricas (como o ticker) sem
  alteração. Necessário porque KMeans é sensível à escala das variáveis.

### 3. Seleção de features — RFE não supervisionado (`src/features.py`)

- **`unsupervised_rfe(df, n_features_to_select, step)`** — adaptação do método RFE (Recursive
  Feature Elimination) para um cenário não supervisionado, já que RFE tradicional depende de um
  alvo (y) que não existe em clustering. A cada iteração:
  1. Encontra o melhor número de clusters `k` (entre 2 e 9) para o conjunto de features atual,
     usando o silhouette score como critério.
  2. Testa remover cada feature, uma de cada vez, e mede o silhouette score resultante.
  3. Remove a(s) feature(s) cuja ausência resulta no melhor score — ou seja, mantém as features
     mais relevantes para a separação dos clusters.
  4. Repete até restar `n_features_to_select` features.

### 4. Busca e avaliação de clusters (`src/clustering.py`)

- **`execution(df, numeric_columns, step, return_details=False)`** — uma repetição do sweep. Aplica
  o ajuste de outliers e a normalização **uma única vez, sobre uma cópia** do `df` (o `df` recebido
  não é alterado) e, para cada quantidade de features `i` de 1 a 10:
  1. Seleciona as melhores features via `unsupervised_rfe`.
  2. Testa KMeans com `k` de 2 a 9 sobre essas features, escolhendo o `k` com melhor silhouette
     score e registrando também o índice Davies-Bouldin correspondente.

  O RFE e o KMeans usam a semente `42 + step * 10 + i`, de modo que cada execução é reprodutível e
  as dez repetições (`step` de 1 a 10) diferem entre si apenas pela semente. O KMeans usa 10
  inicializações (`n_init`) no sweep e no RFE; o padrão do scikit-learn (uma única inicialização)
  deixava o resultado preso a ótimos locais dependentes da semente. Com `return_details=True`,
  devolve as métricas, o `k`, os atributos selecionados e a semente de cada quantidade de features.
- **`fit_best_model(df, numeric_columns, n_features, random_state=42)`** — ajuste único (RFE +
  KMeans com 50 inicializações) usado pelo relatório para associar cada ação a um cluster.

### 5. Orquestração e validação final (`src/pipeline.py`)

- **`processar_dados(buscar_on_yf)`** — carrega os dados (da API ou do CSV em cache), aplica
  `remove_empty_rows_and_columns` e salva o resultado de volta no CSV de cache.
- **`run(buscar_on_yf=False)`** — função principal:
  1. Chama `processar_dados` para obter a base já limpa.
  2. Preenche valores numéricos ausentes com a mediana da coluna (em vez de descartar a linha).
  3. Remove registros com valores infinitos remanescentes e valida a presença das colunas
     necessárias ao ISF.
  4. Monta, a partir de uma cópia da base, o conjunto do experimento com os 13 indicadores
     relativos (`_preparar_dados_relativos`), falhando explicitamente se algum estiver ausente.
  5. Roda o sweep (`_executar_sweep`, que chama `execution` com `step` de 1 a 10) para os dois
     experimentos. O resultado de cada configuração do sweep é a média, nas 10 repetições, do
     silhouette e do Davies-Bouldin obtidos com aquela quantidade de atributos.
  6. Chama `obter_dados_completos`, que obtém a valorização real de cada ticker no período de
     2019-06-06 a 2024-06-06 e faz o merge com a base de dados, salvando o resultado em
     `codigo/data/dados_completos_e_limpos_com_valorizacao.csv`. Quando `buscar_on_yf=False` e esse
     CSV já contém a valorização de todos os tickers, ela é reaproveitada sem consultar a API;
     caso contrário, é recalculada via `calcular_valorizacao`.
  7. Calcula o ISF uma única vez (`reporting.calcular_tabela_isf`) e gera o relatório de cada
     experimento e o relatório comparativo.

### 6. Relatório final (`src/reporting.py`)

Ao final de `run()`, `reporting.generate_report()` monta um relatório em `codigo/reports/`:

1. Entre as 10 configurações testadas no sweep (1 a 10 atributos), escolhe a de **maior silhouette
   médio**; em caso de empate (quatro casas decimais), fica a de menos atributos.
2. Entre as 10 repetições dessa configuração, identifica a **seleção de atributos mais frequente**
   e a reajusta com **`clustering.fit_best_model()`**, usando a semente da sua primeira ocorrência,
   para associar cada ação a um cluster. As demais seleções observadas são ajustadas da mesma
   forma e reportadas numa tabela de **estabilidade e análise de sensibilidade** (frequência,
   tamanhos dos grupos, silhouette, η² do ISF e Kruskal-Wallis).
3. Junta os clusters resultantes com a valorização real de cada ação e calcula KPIs: tamanho de
   cada cluster, valorização média/mediana/desvio-padrão por cluster e valorização média geral.
   A comparação da valorização entre clusters inclui Shapiro-Wilk por grupo, Levene, ANOVA
   convencional, ANOVA de Welch, Kruskal-Wallis, IC 95% (Welch) da diferença de médias, g de Hedges
   e η².
4. Caracteriza financeiramente os grupos (medianas de ROE, ROA, margens, liquidez e
   dívida/patrimônio) e calcula o ISF de cada grupo e o η² do ISF (ver seção sobre o ISF abaixo).
5. Gera os gráficos do sweep, dispersão dos clusters (PCA 2D), perfil fundamentalista médio por
   cluster (mapa de calor), valorização e ISF por cluster (boxplots), gráfico Q-Q da valorização, variabilidade das métricas
   nas dez execuções (média ± desvio-padrão), tamanho dos clusters e ranking de relevância das
   features do RFE.
6. Escreve `codigo/reports/relatorio_final.md` com os KPIs, os gráficos, um rascunho textual
   objetivo de **considerações finais** (com marcações `✏️` indicando onde complementar com
   interpretação acadêmica) e uma seção fixa de **limitações** (tamanho da amostra, aleatoriedade
   do KMeans, qualidade dos dados do `yfinance`, janela fixa de valorização).

### 7. Experimento complementar com indicadores relativos

Além do experimento original, `run()` executa um segundo experimento usando somente estes 13
indicadores:

| Indicador | Categoria | Coluna do Yahoo Finance |
| --- | --- | --- |
| ROE | Rentabilidade | `returnOnEquity` |
| ROA | Rentabilidade | `returnOnAssets` |
| Margem líquida | Rentabilidade | `profitMargins` |
| Margem bruta | Eficiência operacional | `grossMargins` |
| Margem operacional | Eficiência operacional | `operatingMargins` |
| Dívida sobre patrimônio | Endividamento | `debtToEquity` |
| Liquidez corrente | Liquidez | `currentRatio` |
| Liquidez seca | Liquidez | `quickRatio` |
| P/L | Precificação | `trailingPE` |
| P/L projetado | Precificação | `forwardPE` |
| P/VP | Precificação | `priceToBook` |
| EV/EBITDA | Precificação | `enterpriseToEbitda` |
| EV/Receita | Precificação | `enterpriseToRevenue` |

O experimento usa uma cópia independente dos dados e mantém o pré-processamento, a seleção RFE,
o K-means, as repetições e as métricas do pipeline original. As variáveis absolutas não entram
no modelo complementar. Os resultados são gravados separadamente em
`codigo/reports/experimento_relativo/`, e a comparação dos melhores resultados dos dois
experimentos em `codigo/reports/relatorio_comparativo.md`; o relatório original permanece em
`codigo/reports/relatorio_final.md`.

O cache atual precisa conter os 13 indicadores. Se a execução informar que `forwardPE` (ou outro
indicador) está ausente ou sem valores, atualize a base buscando dados no Yahoo Finance e rode o
pipeline com `run(buscar_on_yf=True)`. O experimento falha explicitamente em vez de comparar
silenciosamente um conjunto incompleto de variáveis.

O relatório comparativo traz as melhores configurações de cada experimento, o sweep completo lado
a lado, a caracterização financeira e o ISF dos grupos dos dois experimentos, e os testes
estatísticos da valorização, com os gráficos `comparacao_metricas_sweep.png`,
`comparacao_isf_clusters.png` e `comparacao_dimensoes_isf.png` em `codigo/reports/figures/`.

### Índice de Solidez Financeira (ISF)

O ISF (`reporting.calcular_tabela_isf`) é um índice composto exploratório, proposto neste
trabalho, que avalia a relevância financeira dos agrupamentos. Ele é calculado sobre os 7
indicadores abaixo depois do ajuste de outliers e da normalização Min-Max para [0, 1], feitos uma
única vez sobre toda a amostra para que os dois experimentos usem a mesma escala:

| Dimensão | Fórmula (indicadores normalizados) |
| --- | --- |
| Rentabilidade (R) | média de ROE e ROA |
| Eficiência operacional (E) | média de margem líquida e margem operacional |
| Liquidez (L) | média de liquidez corrente e liquidez seca |
| Endividamento (D) | 1 − dívida/patrimônio |

**ISF = (R + E + L + D) / 4**, com pesos iguais e resultado em [0, 1]. O ISF não é uma variável
de clustering: serve só para caracterizar os grupos depois do agrupamento, e o η² do ISF mede
quanto da variabilidade do índice é explicada pelos grupos. Como usa indicadores que também estão
na base de clustering, não é uma validação externa independente.

## Dados

- `codigo/data/dados_completos_e_limpos.csv` — base fundamentalista já coletada e limpa, usada
  como entrada padrão (evita reconsultar a API a cada execução).
- `codigo/data/dados_completos_e_limpos_com_valorizacao.csv` — saída do pipeline: a mesma base
  acrescida da valorização percentual real de cada ação no período analisado.
- `codigo/reports/relatorio_final.md` e `codigo/reports/figures/` — relatório final com KPIs,
  gráficos e considerações, gerado automaticamente a cada execução de `python main.py`.
- `codigo/reports/experimento_relativo/` e `codigo/reports/relatorio_comparativo.md` — relatório,
  gráficos e comparação gerados para o experimento complementar.
- `codigo/reports/figures/perfil_fundamentalista.png`,
  `codigo/reports/figures/variabilidade_execucoes.png` e
  `codigo/reports/figures/solidez_financeira_isf.png` — figuras complementares do experimento
  original; as versões do experimento relativo ficam em `codigo/reports/experimento_relativo/figures/`.

## Referências

A pasta `artigos-uteis/` reúne os artigos acadêmicos usados como base teórica do trabalho,
principalmente sobre aplicação de análise de cluster na seleção de ações e portfólios, e sobre uso
de aprendizado de máquina para previsão de tendências no mercado de ações.

## Licença

Distribuído sob a licença MIT — veja [LICENSE](LICENSE).
