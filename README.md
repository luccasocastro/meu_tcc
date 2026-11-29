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
│   └── src/
│       ├── config.py           # lista de tickers (iBovespa)
│       ├── data_collection.py  # coleta de dados via yfinance
│       ├── cleaning.py         # limpeza, tratamento de outliers e normalização
│       ├── features.py         # seleção de features (RFE não supervisionado)
│       ├── clustering.py       # busca de clusters com KMeans e avaliação
│       ├── reporting.py        # gera o relatório final (KPIs, gráficos, considerações)
│       └── pipeline.py         # orquestra todas as etapas acima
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

- **`execution(df, numeric_columns, step)`** — para cada quantidade de features de 1 a 10, repete
  10 vezes o seguinte ciclo (para suavizar a aleatoriedade da inicialização do KMeans):
  1. Reaplica o ajuste de outliers e a normalização sobre o `df`.
  2. Seleciona as melhores features via `unsupervised_rfe`.
  3. Testa KMeans com `k` de 2 a 9 sobre essas features, escolhendo o `k` com melhor silhouette
     score e registrando também o índice Davies-Bouldin correspondente.
  4. Aplica o KMeans com o `k` escolhido e grava o resultado na coluna `Cluster` do `df`.
  Retorna a média do silhouette score e do índice Davies-Bouldin das 10 repetições — duas métricas
  padrão para avaliar qualidade de clustering sem rótulos verdadeiros (silhouette: quanto maior,
  melhor a separação; Davies-Bouldin: quanto menor, melhor).

### 5. Orquestração e validação final (`src/pipeline.py`)

- **`processar_dados(buscar_on_yf)`** — carrega os dados (da API ou do CSV em cache), aplica
  `remove_empty_rows_and_columns` e salva o resultado de volta no CSV de cache.
- **`run(buscar_on_yf=False)`** — função principal:
  1. Chama `processar_dados` para obter a base já limpa.
  2. Preenche valores numéricos ausentes com a mediana da coluna (em vez de descartar a linha).
  3. Remove registros com valores infinitos remanescentes.
  4. Roda `execution` para `n_features_to_select` de 1 a 10, coletando os pares
     (silhouette, Davies-Bouldin) de cada configuração.
  5. Chama `obter_dados_completos`, que calcula a valorização real de cada ticker no período de
     2019-06-06 a 2024-06-06 (via `calcular_valorizacao`) e faz o merge com a base de dados,
     salvando o resultado em `codigo/data/dados_completos_e_limpos_com_valorizacao.csv` — essa é a
     base final usada para comparar os clusters encontrados com o desempenho real das ações.
  6. Imprime no console o silhouette e o Davies-Bouldin médios de cada uma das 10 repetições, e a
     média geral final.

### 6. Relatório final (`src/reporting.py`)

Ao final de `run()`, `reporting.generate_report()` monta um relatório em `codigo/reports/`:

1. Entre as 10 configurações testadas no sweep (etapa 4), escolhe a de **maior silhouette médio**.
2. Refaz o clustering para essa configuração com **`clustering.fit_best_model()`** — um fit único e
   determinístico (`random_state` fixo), diferente do sweep, que serve para produzir clusters
   reprodutíveis e associá-los às ações (o sweep em si não guarda essa associação, só as métricas
   médias).
3. Junta os clusters resultantes com a valorização real de cada ação e calcula KPIs: tamanho de
   cada cluster, valorização média/mediana/desvio-padrão por cluster, valorização média geral, e o
   p-valor de uma ANOVA comparando valorização entre clusters.
4. Gera 5 gráficos (`codigo/reports/figures/*.png`): silhouette/Davies-Bouldin por número de
   features, dispersão dos clusters (PCA 2D), valorização por cluster (boxplot), tamanho dos
   clusters e ranking de relevância das features do RFE.
5. Escreve `codigo/reports/relatorio_final.md` com os KPIs, os gráficos, um rascunho textual
   objetivo de **considerações finais** (com marcações `✏️` indicando onde complementar com
   interpretação acadêmica) e uma seção fixa de **limitações** (tamanho da amostra, aleatoriedade
   do KMeans, qualidade dos dados do `yfinance`, janela fixa de valorização).

## Dados

- `codigo/data/dados_completos_e_limpos.csv` — base fundamentalista já coletada e limpa, usada
  como entrada padrão (evita reconsultar a API a cada execução).
- `codigo/data/dados_completos_e_limpos_com_valorizacao.csv` — saída do pipeline: a mesma base
  acrescida da valorização percentual real de cada ação no período analisado.
- `codigo/reports/relatorio_final.md` e `codigo/reports/figures/` — relatório final com KPIs,
  gráficos e considerações, gerado automaticamente a cada execução de `python main.py`.

## Referências

A pasta `artigos-uteis/` reúne os artigos acadêmicos usados como base teórica do trabalho,
principalmente sobre aplicação de análise de cluster na seleção de ações e portfólios, e sobre uso
de aprendizado de máquina para previsão de tendências no mercado de ações.

## Licença

Distribuído sob a licença MIT — veja [LICENSE](LICENSE).
