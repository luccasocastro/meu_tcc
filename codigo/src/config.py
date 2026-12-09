# Amostra: carteira teórica do Ibovespa vigente de 06/05/2019 a 30/08/2019 (66 ativos de
# 63 empresas, composição da 1ª prévia divulgada pela B3 com base no pregão de 29/03/2019).
IBOVESPA_MAI_AGO_2019 = [
    "ABEV3", "AZUL4", "BTOW3", "B3SA3", "BBSE3", "BRML3", "BBDC3", "BBDC4", "BRAP4",
    "BBAS3", "BRKM5", "BRFS3", "CCRO3", "CMIG4", "CIEL3", "CSAN3", "CVCB3", "CYRE3",
    "ECOR3", "ELET3", "ELET6", "EMBR3", "ENBR3", "EGIE3", "EQTL3", "ESTC3", "FLRY3",
    "GGBR4", "GOAU4", "GOLL4", "HYPE3", "IGTA3", "IRBR3", "ITSA4", "ITUB4", "JBSS3",
    "KLBN11", "KROT3", "RENT3", "LAME4", "LREN3", "MGLU3", "MRFG3", "MRVE3", "MULT3",
    "NATU3", "PCAR4", "PETR3", "PETR4", "BRDT3", "QUAL3", "RADL3", "RAIL3", "SBSP3",
    "SANB11", "CSNA3", "SMLS3", "SUZB3", "TAEE11", "VIVT4", "TIMP3", "UGPA3", "USIM5",
    "VALE3", "VVAR3", "WEGE3",
]

# Mesma empresa negociada hoje com outro código: os dados são coletados pelo código atual.
TICKERS_RENOMEADOS = {
    "BTOW3": "AMER3",   # B2W -> Americanas
    "CCRO3": "MOTV3",   # CCR -> Motiva
    "ELET3": "AXIA3",   # Eletrobras -> Axia Energia
    "EMBR3": "EMBJ3",   # Embraer
    "ESTC3": "YDUQ3",   # Estácio -> Yduqs
    "IGTA3": "IGTI3",   # Iguatemi
    "KROT3": "COGN3",   # Kroton -> Cogna
    "MRFG3": "MBRF3",   # Marfrig -> MBRF
    "PCAR4": "PCAR3",   # GPA (conversão das PN em ON)
    "BRDT3": "VBBR3",   # BR Distribuidora -> Vibra
    "VIVT4": "VIVT3",   # Telefônica Brasil (conversão das PN em ON)
    "TIMP3": "TIMS3",   # TIM Participações -> TIM S.A.
    "VVAR3": "BHIA3",   # Via Varejo -> Casas Bahia
}

# Ativos da carteira sem dados utilizáveis no Yahoo Finance na data da coleta.
TICKERS_DESCARTADOS = {
    "AZUL4": "sem dados no Yahoo Finance",
    "ELET6": "sem dados no Yahoo Finance",
    "GOLL4": "sem dados no Yahoo Finance",
    "CIEL3": "fechou o capital",
    "ENBR3": "fechou o capital",
    "BRFS3": "incorporada pela Marfrig (MBRF3)",
    "BRML3": "incorporada pela Aliansce Sonae",
    "LAME4": "incorporada pela Americanas",
    "SMLS3": "incorporada pela Gol",
    "JBSS3": "migrou para a NYSE; no Brasil só há BDR, cotado em dólar",
    "NATU3": "histórico de preços interrompido em 2019",
}

# Segunda classe de ações da mesma empresa: os dados fundamentalistas são idênticos aos da
# classe mantida e duplicariam observações.
CLASSES_DUPLICADAS = {"BBDC3": "BBDC4", "PETR3": "PETR4"}

TICKERS = [
    TICKERS_RENOMEADOS.get(t, t) + ".SA"
    for t in IBOVESPA_MAI_AGO_2019
    if t not in TICKERS_DESCARTADOS and t not in CLASSES_DUPLICADAS
]


RELATIVE_INDICATORS = {
    "returnOnEquity": ("ROE", "Rentabilidade"),
    "returnOnAssets": ("ROA", "Rentabilidade"),
    "profitMargins": ("Margem líquida", "Rentabilidade"),
    "grossMargins": ("Margem bruta", "Eficiência operacional"),
    "operatingMargins": ("Margem operacional", "Eficiência operacional"),
    "debtToEquity": ("Dívida sobre patrimônio", "Endividamento"),
    "currentRatio": ("Liquidez corrente", "Liquidez"),
    "quickRatio": ("Liquidez seca", "Liquidez"),
    "trailingPE": ("P/L", "Precificação"),
    "forwardPE": ("P/L projetado", "Precificação"),
    "priceToBook": ("P/VP", "Precificação"),
    "enterpriseToEbitda": ("EV/EBITDA", "Precificação"),
    "enterpriseToRevenue": ("EV/Receita", "Precificação"),
}
