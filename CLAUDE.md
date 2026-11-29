# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A TCC (undergraduate thesis) project applying unsupervised machine learning to Brazilian stock market
(B3 / iBovespa) selection. It pulls fundamentalist data (P/L, ROE, margins, debt ratios, etc.) via
`yfinance`, cleans/normalizes it, uses a custom unsupervised RFE (recursive feature elimination) to pick
the most relevant features for clustering, then runs KMeans over many `k` and feature-count combinations,
scoring each with silhouette and Davies-Bouldin indices to find the best stock groupings. Afterwards it
computes actual price appreciation over a historical window to compare against the clusters found.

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

- **`config.py`** — the `TICKERS` list (iBovespa constituents).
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
- **`clustering.py`** — `execution`, which for `n_features_to_select` from 1 to 10 runs the RFE + KMeans
  (`k` from 2 to 9) search, tracking the best silhouette/Davies-Bouldin scores; this whole thing is
  additionally repeated 10x by `pipeline.run()` to average out KMeans' random initialization. Note:
  `execution` mutates the `df` it's given in place (outlier clipping and normalization are reapplied on
  every call), which is intentional given how `run()` reuses the same `df` across its 10 repeats — don't
  "fix" this without confirming with the user, since it's existing behavior baked into the current
  numbers.
- **`reporting.py`** — `generate_report(df, numeric_columns, sweep_results, df_completo)`, called at the
  end of `pipeline.run()`. Picks the sweep configuration (`n_features`) with the best average
  silhouette, re-fits it once deterministically via `clustering.fit_best_model` (separate from the
  averaging `execution` sweep — `fit_best_model` uses a fixed `random_state` so the report is
  reproducible), merges the resulting cluster labels with real price appreciation, computes KPIs
  (cluster sizes, appreciation stats per cluster, one-way ANOVA p-value), and writes
  `codigo/reports/relatorio_final.md` plus 5 PNG charts under `codigo/reports/figures/` (matplotlib,
  `Agg` backend). The "considerações finais" section is an auto-generated objective draft with `✏️`
  markers left for the user to add their own academic interpretation — don't try to make that text
  more conclusive/interpretive than the numbers support.
- **`pipeline.py`** — orchestration: `processar_dados` (load + clean), `obter_dados_completos` (merge in
  real historical price appreciation via `calcular_valorizacao`, now also returns the merged
  `df_completo`), and `run()` which ties the whole flow together, keeps an untouched copy of the cleaned
  `df` for `reporting.generate_report` (since `execution` mutates the `df` it's given), and is what
  `main.py` calls.

### Data files

Both live in `codigo/data/`:
- `dados_completos_e_limpos.csv` — the cached/cleaned fundamentalist dataset the pipeline reads by default
  (avoids re-hitting the yfinance API on every run). Also the file `processar_dados` overwrites after
  cleaning.
- `dados_completos_e_limpos_com_valorizacao.csv` — same data plus the computed price-appreciation column,
  written by `obter_dados_completos` at the end of a run.

`codigo/reports/relatorio_final.md` and `codigo/reports/figures/*.png` are also generated on every run
(by `reporting.py`) and are committed like the data CSVs, not gitignored.

### `artigos-uteis/`

Reference PDFs (academic papers on clustering for stock selection/portfolio design) used as background
research for the thesis — not code, but useful context if asked about the methodology's motivation or
related work.
