# Lista de tickers do iBovespa 1T/2025
TICKERS = [
    "PETR4.SA", "VALE3.SA", "ABEV3.SA", "ITUB4.SA", "BBDC4.SA",
    "B3SA3.SA", "WEGE3.SA", "EQTL3.SA", "RADL3.SA", "BBAS3.SA",
    "ITSA4.SA", "JBSS3.SA", "RENT3.SA", "HAPV3.SA", "LREN3.SA",
    "SUZB3.SA", "KLBN11.SA", "GGBR4.SA", "ENBR3.SA", "CSNA3.SA",
    "ELET3.SA", "TAEE11.SA", "CMIG4.SA", "BRKM5.SA", "EMBR3.SA",
    "CPLE6.SA", "AZUL4.SA", "CCRO3.SA", "PRIO3.SA", "BRAP4.SA",
    "GOLL4.SA", "YDUQ3.SA", "HYPE3.SA", "TIMS3.SA", "FLRY3.SA",
    "CRFB3.SA", "MULT3.SA", "MRFG3.SA", "ALPA4.SA", "EGIE3.SA",
    "BPAC11.SA", "BRML3.SA", "TOTS3.SA", "COGN3.SA", "USIM5.SA",
    "CSAN3.SA", "BRFS3.SA", "IGTI11.SA", "SEER3.SA", "CIEL3.SA",
    "AALR3.SA", "AMAR3.SA", "ALSO3.SA", "ARZZ3.SA", "BEEF3.SA",
    "BBSE3.SA", "BIDI11.SA", "BIDI3.SA", "BIDI4.SA", "BMGB4.SA",
    "BPAN4.SA", "BRDT3.SA", "BRPR3.SA", "BTOW3.SA",
    "CAML3.SA", "CEPE3.SA", "CGAS5.SA", "CIEL3.SA", "CLSC3.SA",
    "CMIN3.SA", "CNTO3.SA", "COGN3.SA", "CRPG5.SA", "CTSA3.SA",
    "CYRE3.SA", "DIRR3.SA", "DOHL3.SA", "ELET6.SA", "ENGI11.SA",
    "ESTC3.SA", "EVEN3.SA", "FESA4.SA", "FLRY3.SA", "FSA3.SA",
    "GENI3.SA", "GNDI3.SA", "GOAU3.SA", "GRND3.SA", "GRAF3.SA",
    "HGTX3.SA", "HYPE3.SA", "IGTA3.SA", "IRBR3.SA", "ITSA4.SA",
    "JHSF3.SA", "KLBN11.SA", "LCAM3.SA", "LIGT3.SA", "LREN3.SA",
    "SMFT3.SA"
]


# Remove tickers repetidos mantendo a ordem original (a lista acima tinha duplicatas,
# o que gerava linhas repetidas na base e inflava a contagem dos clusters).
TICKERS = list(dict.fromkeys(TICKERS))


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
