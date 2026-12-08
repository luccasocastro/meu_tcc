from pathlib import Path

import numpy as np
import pandas as pd

from . import reporting
from .clustering import execution
from .cleaning import remove_empty_rows_and_columns, remove_infinity_records
from .config import RELATIVE_INDICATORS, TICKERS
from .data_collection import calcular_valorizacao, get_fundamental_data1

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUT_CSV = DATA_DIR / "dados_completos_e_limpos.csv"
OUTPUT_CSV = DATA_DIR / "dados_completos_e_limpos_com_valorizacao.csv"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
RELATIVE_REPORT_DIR = REPORTS_DIR / "experimento_relativo"
RELATIVE_REPORT_PATH = RELATIVE_REPORT_DIR / "relatorio_final.md"
COMPARISON_REPORT_PATH = REPORTS_DIR / "relatorio_comparativo.md"
ISF_INPUT_COLUMNS = (
    "returnOnEquity",
    "returnOnAssets",
    "profitMargins",
    "operatingMargins",
    "currentRatio",
    "quickRatio",
    "debtToEquity",
)


def processar_dados(buscar_on_yf=False):
    if buscar_on_yf:
        df = get_fundamental_data1()
    else:
        df = pd.read_csv(INPUT_CSV)

    # A coluna "Unnamed: 0" é só o índice salvo em CSVs antigos; não é um indicador.
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    # Mantém apenas ações da lista (ex.: BOVA11, um ETF, foi retirado) e sem repetições.
    df = df[df["ticker"].isin(TICKERS)]
    df = df.drop_duplicates(subset="ticker").reset_index(drop=True)

    df = remove_empty_rows_and_columns(df)
    df.to_csv(INPUT_CSV, index=False)
    return df


def obter_dados_completos(df, data_inicio, data_fim, buscar_on_yf=False):
    df_valor = None
    if not buscar_on_yf and OUTPUT_CSV.exists():
        cached = pd.read_csv(OUTPUT_CSV)
        if "Valorização (%)" in cached.columns:
            cached_valor = cached.loc[:, ["ticker", "Valorização (%)"]].drop_duplicates(
                subset="ticker"
            )
            if set(df["ticker"]).issubset(set(cached_valor["ticker"])):
                df_valor = cached_valor

    if df_valor is None:
        df_valor = calcular_valorizacao(TICKERS, data_inicio, data_fim)

    df_completo = pd.merge(df, df_valor, on="ticker", how="left")
    df_completo.to_csv(OUTPUT_CSV, index=False)
    return df_completo


def _preparar_dados_relativos(df):
    indicators = list(RELATIVE_INDICATORS)
    missing_columns = [column for column in indicators if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "O experimento relativo exige os 13 indicadores selecionados. "
            f"Colunas ausentes na base: {', '.join(missing_columns)}. "
            "Atualize a base com run(buscar_on_yf=True) e execute novamente."
        )

    relative_df = df.loc[:, ["ticker", *indicators]].copy()
    empty_columns = [
        column for column in indicators if relative_df[column].isna().all()
    ]
    if empty_columns:
        raise ValueError(
            "O experimento relativo não pode usar indicadores sem valores: "
            f"{', '.join(empty_columns)}. Atualize os dados fundamentalistas."
        )

    relative_df = remove_empty_rows_and_columns(relative_df)
    for column in indicators:
        relative_df[column] = relative_df[column].fillna(
            relative_df[column].median()
        )

    relative_df = remove_infinity_records(relative_df)
    if relative_df.empty:
        raise ValueError(
            "Nenhuma ação permaneceu na base após a limpeza dos indicadores relativos."
        )
    return relative_df, indicators


def _validar_colunas_isf(df):
    missing_columns = [col for col in ISF_INPUT_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "O cálculo do Índice de Solidez Financeira (ISF) exige os campos: "
            f"{', '.join(missing_columns)}. Atualize os dados com run(buscar_on_yf=True)."
        )


def _executar_sweep(df, numeric_columns, n_repeticoes=10):
    """Roda `execution` `n_repeticoes` vezes e agrega as métricas por número de atributos.

    Cada chamada de `execution` testa de 1 a 10 atributos com uma semente diferente
    (definida por `step`). O resultado de cada configuração do sweep é a média, nas
    repetições, das métricas obtidas com aquela quantidade de atributos.
    """
    execution_metrics = []
    for step in range(1, n_repeticoes + 1):
        _, _, run_metrics = execution(
            df=df,
            numeric_columns=numeric_columns,
            step=step,
            return_details=True,
        )
        for metric in run_metrics:
            execution_metrics.append({**metric, "repeticao": step})

    agregado = (
        pd.DataFrame(execution_metrics)
        .groupby("n_features", sort=True)[["silhouette", "bouldin"]]
        .mean()
    )
    sweep_results = [
        {
            "n_features": int(n_features),
            "silhouette": float(row["silhouette"]),
            "bouldin": float(row["bouldin"]),
        }
        for n_features, row in agregado.iterrows()
    ]
    return sweep_results, execution_metrics


def run(buscar_on_yf=False):
    df_base = processar_dados(buscar_on_yf=buscar_on_yf)
    df = df_base.copy()

    # Em vez de dropna, substituímos NaNs pelas medianas para evitar perda excessiva
    numeric_columns = list(df.select_dtypes(include=[np.number]).columns)
    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].median())

    df = remove_infinity_records(df)
    _validar_colunas_isf(df)

    df_relativo, relative_numeric_columns = _preparar_dados_relativos(df_base)

    # Cópia intocada, usada depois para o fit determinístico do relatório final —
    # `execution` muta o `df` que recebe ao longo do sweep.
    df_original = df.copy()
    df_relativo_original = df_relativo.copy()

    sweep_results, original_execution_metrics = _executar_sweep(
        df, numeric_columns
    )
    relative_sweep_results, relative_execution_metrics = _executar_sweep(
        df_relativo, relative_numeric_columns
    )

    print("\n=-=-=-=-=-=-=-=-=-=-=-=-=")
    print("Resultados do experimento original:")
    print("=-=-=-=-=-=-=-=-=-=-=-=-=")

    # Usa a base original (não normalizada) para que o CSV final tenha os valores reais.
    df_completo = obter_dados_completos(
        df_original, "2019-06-06", "2024-06-06", buscar_on_yf=buscar_on_yf
    )

    for r in sweep_results:
        print(
            f"\nN_FEATURES {r['n_features']}: SILHOUETTE {r['silhouette']:.5f}, "
            f"BOULDIN {r['bouldin']:.5f}"
        )

    media_silhouette = sum(r["silhouette"] for r in sweep_results) / len(sweep_results)
    media_bouldin = sum(r["bouldin"] for r in sweep_results) / len(sweep_results)
    print(
        f"\nMÉDIA SILHOUETTE: {media_silhouette:.5f}, MÉDIA BOULDIN: {media_bouldin:.5f}"
    )

    # ISF calculado uma única vez sobre a mesma base normalizada para os dois experimentos.
    isf_base = reporting.calcular_tabela_isf(df_original)

    original_summary = reporting.generate_report(
        df_original,
        numeric_columns,
        sweep_results,
        df_completo,
        execution_metrics=original_execution_metrics,
        isf_base=isf_base,
    )
    relative_summary = reporting.generate_report(
        df_relativo_original,
        relative_numeric_columns,
        relative_sweep_results,
        df_completo,
        report_path=RELATIVE_REPORT_PATH,
        figures_dir=RELATIVE_REPORT_DIR / "figures",
        title="Relatório Final — Experimento com Indicadores Financeiros Relativos",
        description=(
            "Este experimento utiliza exclusivamente os 13 indicadores financeiros "
            "relativos selecionados, mantendo o mesmo pipeline de limpeza, RFE, K-means, "
            "repetições e métricas do experimento original."
        ),
        indicator_rows=[
            (label, column, category)
            for column, (label, category) in RELATIVE_INDICATORS.items()
        ],
        execution_metrics=relative_execution_metrics,
        isf_base=isf_base,
    )
    reporting.generate_comparison_report(
        sweep_results,
        relative_sweep_results,
        COMPARISON_REPORT_PATH,
        original_summary=original_summary,
        relative_summary=relative_summary,
        figures_dir=REPORTS_DIR / "figures",
    )
