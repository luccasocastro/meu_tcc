from pathlib import Path

import numpy as np
import pandas as pd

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

    df = remove_empty_rows_and_columns(df)
    df.to_csv(INPUT_CSV, index=False)
    return df


def obter_dados_completos(df, data_inicio, data_fim):
    df_valor = calcular_valorizacao(TICKERS, data_inicio, data_fim)
    df_completo = pd.merge(df, df_valor, on='ticker', how='left')
    df_completo.to_csv(OUTPUT_CSV, index=False)


def run(buscar_on_yf=False):
    df = processar_dados(buscar_on_yf=buscar_on_yf)

    # Em vez de dropna, substituímos NaNs pelas medianas para evitar perda excessiva
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].median())

    df = remove_infinity_records(df)

    index_silhouette = []
    index_bouldin = []
    for i in range(1, 11):
        silhouette, bouldin = execution(
            df=df, numeric_columns=numeric_columns, step=i)
        index_silhouette.append(silhouette)
        index_bouldin.append(bouldin)

    print("\n=-=-=-=-=-=-=-=-=-=-=-=-=")
    print("Resultados finais:")
    print("=-=-=-=-=-=-=-=-=-=-=-=-=")

    obter_dados_completos(df, '2019-06-06', '2024-06-06')

    for index, sil in enumerate(index_silhouette):
        print(f"\nSILHOUETTE ITERAÇÃO {index+1}: {sil:.5f}")

    for index, bou in enumerate(index_bouldin):
        print(f"\nBOULDIN ITERAÇÃO {index+1}: {bou:.5f}")

    media_silhouette = sum(index_silhouette) / len(index_silhouette)
    media_bouldin = sum(index_bouldin) / len(index_bouldin)
    print(
        f"\nMÉDIA SILHOUETTE: {media_silhouette:.5f}, MÉDIA BOULDIN: {media_bouldin:.5f}")
