# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A TCC (undergraduate thesis) project applying unsupervised machine learning to Brazilian stock market
(B3 / iBovespa) selection. It pulls fundamentalist data (P/L, ROE, margins, debt ratios, etc.) via
`yfinance`, cleans/normalizes it, uses a custom unsupervised RFE (recursive feature elimination) to pick
the most relevant features for clustering, then runs KMeans over many `k` and feature-count combinations,
scoring each with silhouette and Davies-Bouldin indices to find the best stock groupings. Afterwards it
computes actual price appreciation over a historical window to compare against the clusters found.

Two experiments run side by side: the **original** one (all ~25 fundamentalist columns, including
absolute/scale variables like total cash and total debt) and a **relative-indicators** one (only the
13 ratios in `config.RELATIVE_INDICATORS`). Clusters from both are characterized with a custom
**Índice de Solidez Financeira (ISF)**, and a comparison report contrasts them. The thesis text itself
lives in `TCC2_latex/` and quotes the numbers produced by the generated reports.

## Environment setup

```bash
cd codigo
python -m venv ../venv        # or use the existing venv/ at repo root
source ../venv/bin/activate
pip install -r requirements.txt
```

There is no lint or test tooling configured in this repo (no pytest, flake8, black, etc.).

## Running

```bash
cd codigo
python main.py
```

`main.py` is the entrypoint; it calls `src.pipeline.run()`. Data paths in `src/pipeline.py` are resolved
relative to the module file (via `Path(__file__)`), so this works regardless of the invocation directory
(e.g. `python codigo/main.py` from the repo root also works).

## Code architecture

The pipeline lives under `codigo/src/`, split by pipeline stage:

- **`config.py`** — the sample: `IBOVESPA_MAI_AGO_2019` (the 66 assets of the May–Aug/2019 Ibovespa
  theoretical portfolio), mapped to current tickers via `TICKERS_RENOMEADOS`, minus
  `TICKERS_DESCARTADOS` (no yfinance data / delisted / merged) and `CLASSES_DUPLICADAS` (one share
  class per company), yielding `TICKERS` (53 stocks); plus
  `RELATIVE_INDICATORS` (yfinance column → (label, category)) defining the relative experiment.
- **`data_collection.py`** — `get_fundamental_data1` and `calcular_valorizacao`, both pulling data
  per-ticker from `yfinance`. Fetching is slow (rate-limited with `time.sleep(1)` per ticker) and flaky
  (wrapped in try/except per ticker), so `processar_dados(buscar_on_yf=False)` defaults to reading the
  cached CSV in `codigo/data/` instead of hitting the network. Pass `buscar_on_yf=True` (or
  `run(buscar_on_yf=True)`) to re-fetch live data.
- **`cleaning.py`** — `remove_nan_records`, `remove_infinity_records`, `remove_empty_rows_and_columns`,
  outlier clipping (`ajustar_outliers`, iterative 3-sigma clipping), and normalization (`normalize_data`,
  Min-Max scaling on numeric columns only).
- **`features.py`** — `unsupervised_rfe`, a custom RFE loop for unsupervised learning: at each step it
  finds the best `k` for KMeans (via silhouette score) over the current feature subset, then drops the
  feature(s) whose removal improves/least-hurts the silhouette score, until `n_features_to_select`
  remains.
- **`clustering.py`** — `execution(df, numeric_columns, step, return_details=False)` is one sweep
  repetition: it preprocesses a COPY of `df` once (`_preprocessar`: outlier clipping + Min-Max; the
  caller's `df` is not mutated), then for `n_features_to_select` 1..10 runs the RFE + KMeans (`k` 2..9)
  search with `seed = 42 + step*10 + i` applied to both RFE and KMeans. Details (`return_details=True`)
  include per-feature-count metrics, `k`, the selected `features` and the `seed`. `pipeline.run()` calls
  it 10 times (`step` 1..10), so repetitions differ only by seed. `pipeline._executar_sweep` builds
  `sweep_results` by averaging the per-feature-count details over the 10 repetitions (each entry is
  "n features, mean of 10 seeds"); `reporting._melhor_configuracao` picks the best mean silhouette,
  breaking ties (4 decimals) by fewest features. KMeans uses explicit `n_init`: `N_INIT_SWEEP = 10` in the
  sweep and RFE, `N_INIT_FINAL = 50` in the final fit — sklearn's default `"auto"` (a single init) got
  stuck in seed-dependent local optima, so don't drop these. `fit_best_model(..., random_state)` is the
  single fit the reports use to assign stocks to clusters (its RFE uses `N_INIT_SWEEP` so it reproduces
  the sweep's selection for the same seed).
- **`reporting.py`** — `generate_report(df, numeric_columns, sweep_results, df_completo, ...)`, called once
  per experiment at the end of `pipeline.run()` (optional args set the output path/figures dir/title,
  the indicator table, `execution_metrics` and the shared `isf_base`); it returns a KPI summary dict.
  Picks the sweep configuration (`n_features`) with the best average
  silhouette; among that configuration's 10 repetitions it takes the MOST FREQUENT selected feature set
  (`_selecoes_da_configuracao`) and re-fits it via `clustering.fit_best_model` with the seed of its first
  occurrence (raising if the refit doesn't reproduce that selection). Every other observed selection is
  fitted the same way as a sensitivity analysis (`kpis["estabilidade"]`: frequency, k, sizes, silhouette,
  η² of the ISF, Kruskal-Wallis p). It then merges the resulting cluster labels with real price appreciation, computes KPIs
  (cluster sizes, appreciation stats per cluster; Shapiro-Wilk, Levene, one-way ANOVA, Welch ANOVA,
  Kruskal-Wallis, Welch 95% CI, Hedges' g, η²), characterizes clusters financially with the ISF, and
  writes the Markdown report plus PNG charts (matplotlib, `Agg` backend): sweep, PCA scatter,
  fundamentalist heatmap, run variability, appreciation boxplot, Q-Q, ISF boxplot, cluster sizes, RFE
  ranking. `generate_comparison_report(...)` writes `codigo/reports/relatorio_comparativo.md` plus
  3 `comparacao_*.png` charts. The "considerações finais" section is an auto-generated objective draft with `✏️`
  markers left for the user to add their own academic interpretation — don't try to make that text
  more conclusive/interpretive than the numbers support.
  - **ISF** (`calcular_tabela_isf`): composite, exploratory index proposed in the thesis. On ROE, ROA,
    net/operating margins, current/quick ratios and debt/equity — outlier-clipped and Min-Max
    normalized once over the whole sample (shared by both experiments) — it averages 4 equally
    weighted dimensions: Rentabilidade = mean(ROE, ROA), Eficiência = mean(margins),
    Liquidez = mean(liquidity ratios), Endividamento = 1 − debt/equity. It is NOT the equity ratio
    (PL / ativo total) and is not a clustering feature; η² of the ISF across clusters is the key
    comparison metric.
- **`pipeline.py`** — orchestration: `processar_dados` (load + clean), `obter_dados_completos` (merge in
  real historical price appreciation; reuses the appreciation already in the output CSV when
  `buscar_on_yf=False` and it covers every ticker, else calls `calcular_valorizacao`),
  `_preparar_dados_relativos` (builds the 13-indicator dataset, raising if any is missing/empty),
  `_executar_sweep`, and `run()` which ties the whole flow together for both experiments, keeps untouched
  copies of the cleaned dataframes for the reports, and
  is what `main.py` calls.

### Data files

Both live in `codigo/data/`:
- `dados_completos_e_limpos.csv` — the cached/cleaned fundamentalist dataset the pipeline reads by default
  (avoids re-hitting the yfinance API on every run). Also the file `processar_dados` overwrites after
  cleaning.
- `dados_completos_e_limpos_com_valorizacao.csv` — same data plus the computed price-appreciation column,
  written by `obter_dados_completos` at the end of a run.

Generated on every run (by `reporting.py`) and committed like the data CSVs, not gitignored:
`codigo/reports/relatorio_final.md` + `codigo/reports/figures/*.png` (original experiment and
comparison charts), `codigo/reports/experimento_relativo/` (relative experiment report + figures) and
`codigo/reports/relatorio_comparativo.md`.

### `TCC2_latex/`

The thesis (`tcc.tex`, `uftex.cls` class, `referencias.bib`, `imagens/` with copies of the report
figures, compiled `tcc.pdf`). Its results sections quote numbers from the generated reports by hand, so
if a pipeline change alters results, the `.tex` (resumo, abstract, results, conclusion) must be updated
too.

### `artigos-uteis/`

Reference PDFs (academic papers on clustering for stock selection/portfolio design) used as background
research for the thesis — not code, but useful context if asked about the methodology's motivation or
related work.
