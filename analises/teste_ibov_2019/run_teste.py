"""Teste isolado: amostra = carteira teórica do Ibovespa mai–ago/2019 (1ª prévia, 66 ativos).
Tudo é gravado nesta pasta; nada em codigo/data, codigo/reports ou TCC2_latex é alterado."""
import sys
from pathlib import Path
sys.path.insert(0, "/home/luccas/projetos/meu_tcc_@/codigo")
OUT = Path(__file__).resolve().parent / "saida"

# Código de 2019 -> código atual (mesma empresa, só mudou o ticker)
RENOMEADAS = {"BTOW3": "AMER3", "CCRO3": "MOTV3", "ELET3": "AXIA3", "EMBR3": "EMBJ3",
              "ESTC3": "YDUQ3", "IGTA3": "IGTI3", "KROT3": "COGN3", "MRFG3": "MBRF3",
              "PCAR4": "PCAR3", "BRDT3": "VBBR3", "VIVT4": "VIVT3", "TIMP3": "TIMS3",
              "VVAR3": "BHIA3"}
# Sem dados no yfinance ou incorporadas por outra empresa
DESCARTADAS = {"AZUL4": "sem dados", "BRFS3": "incorporada pela Marfrig (MBRF3)",
               "BRML3": "incorporada pela Aliansce Sonae", "CIEL3": "fechou capital",
               "ELET6": "sem dados", "ENBR3": "fechou capital", "GOLL4": "sem dados",
               "JBSS3": "migrou para NYSE (só BDR, valores em USD)",
               "LAME4": "incorporada pela Americanas", "NATU3": "histórico interrompido em 2019",
               "SMLS3": "incorporada pela Gol"}
# Segunda classe da mesma empresa (dados fundamentalistas idênticos)
CLASSE_DUPLICADA = {"BBDC3": "mantida BBDC4", "PETR3": "mantida PETR4"}

IBOV_2019 = ("ABEV3 AZUL4 BTOW3 B3SA3 BBSE3 BRML3 BBDC3 BBDC4 BRAP4 BBAS3 BRKM5 BRFS3 CCRO3 CMIG4 "
             "CIEL3 CSAN3 CVCB3 CYRE3 ECOR3 ELET3 ELET6 EMBR3 ENBR3 EGIE3 EQTL3 ESTC3 FLRY3 GGBR4 "
             "GOAU4 GOLL4 HYPE3 IGTA3 IRBR3 ITSA4 ITUB4 JBSS3 KLBN11 KROT3 RENT3 LAME4 LREN3 MGLU3 "
             "MRFG3 MRVE3 MULT3 NATU3 PCAR4 PETR3 PETR4 BRDT3 QUAL3 RADL3 RAIL3 SBSP3 SANB11 CSNA3 "
             "SMLS3 SUZB3 TAEE11 VIVT4 TIMP3 UGPA3 USIM5 VALE3 VVAR3 WEGE3").split()
assert len(IBOV_2019) == 66
TICKERS = [RENOMEADAS.get(t, t) + ".SA" for t in IBOV_2019
           if t not in DESCARTADAS and t not in CLASSE_DUPLICADA]

from src import config, data_collection, pipeline, reporting
for mod in (config, data_collection, pipeline):
    mod.TICKERS = TICKERS
OUT.mkdir(exist_ok=True)
pipeline.DATA_DIR = OUT
pipeline.INPUT_CSV = OUT / "dados_completos_e_limpos.csv"
pipeline.OUTPUT_CSV = OUT / "dados_completos_e_limpos_com_valorizacao.csv"
pipeline.REPORTS_DIR = OUT / "reports"
pipeline.RELATIVE_REPORT_DIR = OUT / "reports" / "experimento_relativo"
pipeline.RELATIVE_REPORT_PATH = pipeline.RELATIVE_REPORT_DIR / "relatorio_final.md"
pipeline.COMPARISON_REPORT_PATH = OUT / "reports" / "relatorio_comparativo.md"
reporting.REPORTS_DIR = OUT / "reports"
reporting.FIGURES_DIR = OUT / "reports" / "figures"
reporting.REPORT_PATH = OUT / "reports" / "relatorio_final.md"

print(f"Amostra: {len(TICKERS)} ações", TICKERS, flush=True)
pipeline.run(buscar_on_yf=True)
