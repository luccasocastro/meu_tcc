import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def remove_nan_records(df):
    """Remove linhas que contêm valores NaN."""
    return df.dropna()


def remove_infinity_records(df):
    df_replaced = df.replace("Infinity", np.inf)
    mask_inf = df_replaced.isin([np.inf, -np.inf]).any(axis=1)
    df_cleaned = df_replaced.loc[~mask_inf]
    return df_cleaned


def normalize_data(df):
    """Normaliza apenas as colunas numéricas do DataFrame usando Min-Max Scaling,
    preservando as demais colunas sem modificá-las."""

    df_copy = df.copy()

    # Identifica colunas numéricas
    numeric_columns = df_copy.select_dtypes(include=[np.number]).columns

    # Aplica Min-Max Scaling apenas nas colunas numéricas
    scaler = MinMaxScaler()
    df_copy[numeric_columns] = scaler.fit_transform(df_copy[numeric_columns])

    return df_copy


def ajustar_outliers(dados):
    dados = np.array(dados, dtype=np.float64)

    for _ in range(10):
        mean = np.nanmean(dados)
        std_dev = np.nanstd(dados)

        # Se std_dev for zero ou NaN, interrompe o ajuste
        if np.isnan(std_dev) or std_dev == 0:
            break

        lower = mean - 3 * std_dev
        upper = mean + 3 * std_dev

        dados = np.where(dados < lower, lower, dados)
        dados = np.where(dados > upper, upper, dados)

    return dados


def remove_empty_rows_and_columns(df: pd.DataFrame) -> pd.DataFrame:
    subset = df.iloc[:, 1:]

    # Cria uma máscara para as linhas onde todas as colunas da seleção são NaN
    mask = ~subset.isna().all(axis=1)

    # Aplica a máscara ao DataFrame original
    df = df[mask].reset_index(drop=True)
    df = df.dropna(axis=1, how='all')
    return df
