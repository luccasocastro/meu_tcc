from pathlib import Path

import numpy as np
import pandas as pd

from . import reporting
from .clustering import execution
from .cleaning import remove_empty_rows_and_columns, remove_infinity_records
from .config import TICKERS
from .data_collection import calcular_valorizacao, get_fundamental_data1

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUT_CSV = DATA_DIR / "dados_completos_e_limpos.csv"
OUTPUT_CSV = DATA_DIR / "dados_completos_e_limpos_com_valorizacao.csv"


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


def obter_dados_completos(df, data_inicio, data_fim):
    df_valor = calcular_valorizacao(TICKERS, data_inicio, data_fim)
    df_completo = pd.merge(df, df_valor, on='ticker', how='left')
    df_completo.to_csv(OUTPUT_CSV, index=False)
    return df_completo


def run(buscar_on_yf=False):
    df = processar_dados(buscar_on_yf=buscar_on_yf)

    # Em vez de dropna, substituímos NaNs pelas medianas para evitar perda excessiva
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].median())

    df = remove_infinity_records(df)

    # Cópia intocada, usada depois para o fit determinístico do relatório final —
    # `execution` mutua o `df` que recebe ao longo do sweep.
    df_original = df.copy()

    sweep_results = []
    for i in range(1, 11):
        silhouette, bouldin = execution(
            df=df, numeric_columns=numeric_columns, step=i)
        sweep_results.append(
            {"n_features": i, "silhouette": silhouette, "bouldin": bouldin})

    print("\n=-=-=-=-=-=-=-=-=-=-=-=-=")
    print("Resultados finais:")
    print("=-=-=-=-=-=-=-=-=-=-=-=-=")

    # Usa a base original (não normalizada) para que o CSV final tenha os valores reais.
    df_completo = obter_dados_completos(df_original, '2019-06-06', '2024-06-06')

    for r in sweep_results:
        print(
            f"\nN_FEATURES {r['n_features']}: SILHOUETTE {r['silhouette']:.5f}, "
            f"BOULDIN {r['bouldin']:.5f}")

    media_silhouette = sum(r["silhouette"] for r in sweep_results) / len(sweep_results)
    media_bouldin = sum(r["bouldin"] for r in sweep_results) / len(sweep_results)
    print(
        f"\nMÉDIA SILHOUETTE: {media_silhouette:.5f}, MÉDIA BOULDIN: {media_bouldin:.5f}")

    reporting.generate_report(df_original, numeric_columns, sweep_results, df_completo)
