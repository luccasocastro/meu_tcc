# Investigação da amostra: lista atual × carteiras do Ibovespa de 2019

Registro de 09/12/2026. É um teste exploratório: o texto do TCC (`TCC2_latex/`) e os dados e
relatórios oficiais (`codigo/data/`, `codigo/reports/`) **não foram alterados**.

## 1. Origem da lista atual (`codigo/src/config.py`)

- A lista está igual desde o commit `f9f1521` (01/12/2024), quando foi colada no código com o
  comentário "Lista de ativos do iBovespa". O comentário atual diz "iBovespa 1T/2025", mas a lista
  não corresponde a nenhuma carteira teórica.
- Ela tem 93 tickers únicos e duas partes:
  1. **As 50 primeiras posições** (PETR4 … CIEL3) são grandes empresas do Ibovespa, sem ordem
     definida.
  2. **As outras posições** (AALR3 … LIGT3, mais SMFT3 no fim) estão em ordem alfabética e param na
     letra L. Parecem copiadas de uma listagem geral de ativos da B3: incluíam até o ETF BOVA11.
- A lista mistura códigos que nunca coexistiram:
  - Códigos antigos: ESTC3, BTOW3, BRDT3, IGTA3, HGTX3, BIDI3/4/11, GNDI3, LCAM3.
  - Ações listadas depois de 06/2019: BMGB4 (out/2019), CMIN3 (2021), SMFT3 (2021).
  - Mesma empresa duas vezes: ESTC3 e YDUQ3, IGTA3 e IGTI11.
- A base final tem 69 ações. O filtro foi só "o yfinance retornou dados", não um critério de
  amostragem.

## 2. Comparação com as carteiras do Ibovespa de 2019

As fontes são de imprensa, não o documento oficial da B3. A composição precisa ser conferida com
a B3 antes de ser citada no TCC.

| Carteira | Vigência | Ativos | Fonte |
| --- | --- | --- | --- |
| Jan–Abr/2019 | 07/01 a 03/05/2019 | 65 ativos de 62 empresas (3ª e última prévia) | [André Bona](https://andrebona.com.br/primeira-carteira-teorica-do-ibovespa-em-2019-tera-log-e-br-distribuidora/), [Terra](https://www.terra.com.br/economia/primeira-previa-do-ibovespa-para-jan-abril-de-2019-adiciona-br-distribuidora,dce527a4672991f9bf4a00a017bc9e67exk5qc0f.html) |
| Mai–Ago/2019 | 06/05 a 30/08/2019 | 66 ativos de 63 empresas (1ª prévia) | [ISTOÉ Dinheiro](https://istoedinheiro.com.br/azul-e-irb-entram-na-1a-previa-da-carteira-teorica-do-ibovespa-de-maio-a-agosto), [InfoMoney](https://www.infomoney.com.br/mercados/azul-e-irb-entram-na-1a-previa-da-carteira-teorica-do-ibovespa-log-sai-da-lista/), [B3](https://www.b3.com.br/pt_br/noticias/nova-carteira-do-ibovespa.htm) |

**Diferença entre as duas carteiras:** de jan–abr para mai–ago, AZUL4 e IRBR3 entraram e LOGG3
saiu. Na virada de 2018 para 2019, BRDT3 e LOGG3 entraram, e CPLE6 e FIBR3 saíram.

**Lista de jan–abr/2019 (65):** ABEV3, BTOW3, B3SA3, BBSE3, BRML3, BBDC3, BBDC4, BRAP4, BBAS3,
BRKM5, BRFS3, CCRO3, CMIG4, CIEL3, CSAN3, CVCB3, CYRE3, ECOR3, ELET3, ELET6, EMBR3, ENBR3, EGIE3,
EQTL3, ESTC3, FLRY3, GGBR4, GOAU4, GOLL4, HYPE3, IGTA3, ITSA4, ITUB4, JBSS3, KLBN11, KROT3, RENT3,
LOGG3, LAME4, LREN3, MGLU3, MRFG3, MRVE3, MULT3, NATU3, PCAR4, PETR3, PETR4, BRDT3, QUAL3, RADL3,
RAIL3, SBSP3, SANB11, CSNA3, SMLS3, SUZB3, TAEE11, VIVT4, TIMP3, UGPA3, USIM5, VALE3, VVAR3, WEGE3.

Na comparação, as mudanças de código (ESTC3→YDUQ3, KROT3→COGN3, IGTA3→IGTI11, TIMP3→TIMS3)
contam como a mesma empresa.

### Lista do código (93 tickers únicos)

| | Jan–Abr/2019 | Mai–Ago/2019 |
| --- | --- | --- |
| Tickers do código que estão na carteira | 48 (44 com o mesmo código + 4 com o código novo) | 50 (as mesmas 48 + AZUL4 e IRBR3) |
| Tickers do código fora da carteira | 45 | 43 |
| Ativos da carteira ausentes do código | 19 | 18 |

- **Ativos de jan–abr/2019 ausentes do código:** BBDC3, CVCB3, ECOR3, GOAU4, LOGG3, LAME4,
  MGLU3, MRVE3, NATU3, PCAR4, PETR3, QUAL3, RAIL3, SBSP3, SANB11, SMLS3, VIVT4, UGPA3, VVAR3.
- **Tickers do código fora de jan–abr/2019:** HAPV3, CPLE6, AZUL4, PRIO3, CRFB3, ALPA4, BPAC11,
  TOTS3, SEER3, AALR3, AMAR3, ALSO3, ARZZ3, BEEF3, BIDI11, BIDI3, BIDI4, BMGB4, BPAN4, BRPR3,
  CAML3, CEPE3, CGAS5, CLSC3, CMIN3, CNTO3, CRPG5, CTSA3, DIRR3, DOHL3, ENGI11, EVEN3, FESA4, FSA3,
  GENI3, GNDI3, GOAU3, GRND3, GRAF3, HGTX3, IRBR3, JHSF3, LCAM3, LIGT3, SMFT3.

### Base final (69 ações com dados)

| | Jan–Abr/2019 | Mai–Ago/2019 |
| --- | --- | --- |
| Ações da base que estão na carteira | 38 | 40 |
| Ações da base fora da carteira | 31 | 29 |

As ações da base fora de mai–ago/2019 são AALR3, ALPA4, AMAR3, BEEF3, BMGB4, BPAC11, BPAN4,
BRPR3, CAML3, CGAS5, CLSC3, CMIN3, CPLE6, CRPG5, CTSA3, DIRR3, DOHL3, ENGI11, EVEN3, FESA4,
GOAU3, GRND3, HAPV3, JHSF3, LIGT3, PRIO3, SEER3, SMFT3, TOTS3. Na comparação com jan–abr/2019 entram
também AZUL4 e IRBR3.

**Conclusão:** a lista atual não corresponde a nenhuma das duas carteiras. A parte "Ibovespa" da
lista (as 50 primeiras posições) chega mais perto de **mai–ago/2019**: tem AZUL4 e IRBR3, que só
entraram nessa carteira, e não tem LOGG3, que saiu dela. Mesmo assim, faltam 18 ativos dessa
carteira e sobram 29 ações de fora na base.

## 3. Teste: nova amostra com a carteira de mai–ago/2019

Os dados foram coletados de novo no yfinance em 09/12/2026, com a mesma valorização de
06/06/2019 a 06/06/2024. O pipeline foi o mesmo, sem mudanças no código.

**Amostra: 53 ações**, todas com fundamentos e com valorização sobre a janela completa.

- **13 coletadas pelo código atual (mesma empresa, ticker novo):** BTOW3→AMER3, CCRO3→MOTV3,
  ELET3→AXIA3, EMBR3→EMBJ3, ESTC3→YDUQ3, IGTA3→IGTI3, KROT3→COGN3, MRFG3→MBRF3, PCAR4→PCAR3,
  BRDT3→VBBR3, VIVT4→VIVT3, TIMP3→TIMS3, VVAR3→BHIA3.
- **11 descartadas:**
  - Sem dados no yfinance: AZUL4, ELET6, GOLL4.
  - Fecharam capital: CIEL3, ENBR3.
  - Incorporadas por outras empresas: BRFS3 (pela Marfrig, hoje MBRF3), BRML3 (pela Aliansce
    Sonae), LAME4 (pela Americanas), SMLS3 (pela Gol).
  - JBSS3: migrou para a NYSE e hoje só existe como BDR, com valores em dólar.
  - NATU3: o histórico é interrompido em 2019.
- **2 retiradas por serem a segunda classe da mesma empresa** (dados fundamentalistas idênticos):
  BBDC3 e PETR3. Ficaram BBDC4 e PETR4.

### Resultados comparados com o TCC atual

| | TCC atual (69 ações) | Teste Ibov mai–ago/2019 (53 ações) |
| --- | --- | --- |
| **Original:** atributo do modelo final | totalCash | totalDebt (escolhido em 10 de 10 repetições) |
| **Original:** tamanho dos grupos | 61 / 8 | 48 / 5 |
| **Original:** silhueta do ajuste final | 0,7697 | 0,9140 |
| **Original:** η² do ISF | 0,0054 | 0,0053 |
| **Relativo:** atributo do modelo final | trailingPE | operatingMargins (escolhido em 9 de 10 repetições) |
| **Relativo:** tamanho dos grupos | 57 / 12 | 42 / 11 |
| **Relativo:** silhueta do ajuste final | 0,7530 | 0,6324 |
| **Relativo:** η² do ISF | 0,0085 | **0,2439** |
| Valorização média geral (2019–2024) | — | 33,43% |
| Diferença de valorização entre grupos | não significativa | não significativa (Kruskal-Wallis p = 0,9031 no original e 0,6530 no relativo) |

**Original.** O Grupo 0 tem os 5 maiores emissores de dívida: PETR4, ITUB4, BBDC4, SANB11 e BBAS3.
O agrupamento continua dominado por variáveis de escala, e o ISF quase não difere entre os grupos.

**Relativo.** Com a margem operacional como atributo, os grupos explicam cerca de 24% da variação do
ISF. O ISF médio é 0,5920 no Grupo 0 e 0,4298 no Grupo 1. A margem operacional entra no cálculo do
ISF (dimensão Eficiência), então parte dessa associação é estrutural e precisaria ser discutida no
texto.

### Ressalvas

- **A composição usada é a 1ª prévia, divulgada pela imprensa,** e não a carteira oficial final.
- **O `pegRatio` entrou como atributo no experimento original.** Ele veio preenchido em 36 das 53
  ações (na base atual vinha vazio para todas), então o experimento original ficou com 25 atributos
  em vez de 24.
- **Os fundamentos são de 12/2026.** O descompasso temporal com a janela de valorização continua.
- **A Dívida/patrimônio aparece igual (82,82) nos grupos.** O yfinance não fornece esse indicador
  para os bancos, e o pipeline preenche com a mediana. A tabela de caracterização mostra o valor
  preenchido. A versão atual já tem o mesmo problema (87,33).

### Arquivos do teste

- `analises/teste_ibov_2019/run_teste.py`: script do teste. Ele troca a lista de tickers e os
  caminhos de saída sem alterar o código do pipeline. Rode com
  `venv/bin/python analises/teste_ibov_2019/run_teste.py`; ele coleta tudo de novo no yfinance.
- `analises/teste_ibov_2019/saida/`: CSVs coletados, relatórios (`reports/relatorio_final.md`,
  `reports/experimento_relativo/relatorio_final.md`, `reports/relatorio_comparativo.md`) e figuras.
