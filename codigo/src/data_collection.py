import time

import pandas as pd
import yfinance as yf

from .config import TICKERS


def get_fundamental_data1():
    # Campos de interesse
    campos_fundamentalistas = [
        'marketCap', 'enterpriseValue', 'trailingPE', 'forwardPE', 'pegRatio',
        'priceToBook', 'bookValue', 'enterpriseToRevenue', 'enterpriseToEbitda',
        'profitMargins', 'grossMargins', 'operatingMargins', 'returnOnAssets',
        'returnOnEquity', 'revenuePerShare', 'earningsPerShare', 'trailingEps',
        'forwardEps', 'totalRevenue', 'ebitda', 'debtToEquity', 'currentRatio',
        'quickRatio', 'totalCash', 'totalDebt', 'freeCashflow'
    ]

    # Lista para armazenar os dados
    dados_fundamentalistas = []

    # Coleta dos dados
    for ticker in TICKERS:
        print(f"Coletando dados de {ticker}...")
        try:
            ativo = yf.Ticker(ticker)
            info = ativo.info
            dados = {'ticker': ticker}
            for campo in campos_fundamentalistas:
                dados[campo] = info.get(campo, None)
            dados_fundamentalistas.append(dados)
        except Exception as e:
            print(f"Erro ao coletar {ticker}: {e}")
        time.sleep(1)  # Pausa para evitar bloqueio da API

    return pd.DataFrame(dados_fundamentalistas)


def calcular_valorizacao(acoes, data_inicio, data_fim):
    dados = yf.download(acoes, start=data_inicio, end=data_fim)['Close']

    valorizacao = {}
    for acao in acoes:
        try:
            preco_inicial = dados[acao].iloc[0]
            preco_final = dados[acao].iloc[-1]
            variacao_percentual = (
                (preco_final - preco_inicial) / preco_inicial) * 100
            valorizacao[acao] = variacao_percentual
        except Exception as e:
            print(f"Erro ao calcular valorização de {acao}: {e}")
            valorizacao[acao] = None

    df = pd.DataFrame.from_dict(
        valorizacao, orient='index', columns=['Valorização (%)'])
    df.index.name = 'ticker'
    df.reset_index(inplace=True)
    return df.round(2)
