"""Geração do relatório final (KPIs, gráficos e considerações) a partir do resultado do pipeline.

Diferente do sweep de avaliação em `clustering.execution` (que mede médias sobre várias repetições
aleatórias, para 1 a 10 features), este módulo escolhe UMA configuração final — a de maior
silhouette médio no sweep — e produz um fit único e determinístico (`clustering.fit_best_model`)
para gerar clusters, tabelas e gráficos concretos.
"""
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from .clustering import fit_best_model

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_PATH = REPORTS_DIR / "relatorio_final.md"

VALORIZACAO_COL = "Valorização (%)"


def _melhor_configuracao(sweep_results):
    return max(sweep_results, key=lambda r: r["silhouette"])


def _grafico_sweep(sweep_results, melhor, path):
    n_features = [r["n_features"] for r in sweep_results]
    silhouette = [r["silhouette"] for r in sweep_results]
    bouldin = [r["bouldin"] for r in sweep_results]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(n_features, silhouette, marker="o",
             color="tab:blue", label="Silhouette (médio)")
    ax1.set_xlabel("Número de features selecionadas")
    ax1.set_ylabel("Silhouette", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.axvline(melhor["n_features"], color="gray",
                linestyle="--", alpha=0.6, label="Configuração escolhida")

    ax2 = ax1.twinx()
    ax2.plot(n_features, bouldin, marker="s",
             color="tab:orange", label="Davies-Bouldin (médio)")
    ax2.set_ylabel("Davies-Bouldin", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    fig.suptitle("Qualidade do clustering por número de features (médias do sweep)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_dispersao(df_labeled, features, path):
    if len(features) >= 2:
        coords = PCA(n_components=2, random_state=42).fit_transform(
            df_labeled[features])
    else:
        # Apenas 1 feature selecionada: não há o que projetar em 2D, então usamos
        # a própria feature no eixo X e um eixo Y neutro só para permitir o scatter.
        coords = np.column_stack(
            [df_labeled[features[0]].to_numpy(), np.zeros(len(df_labeled))])

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        coords[:, 0], coords[:, 1], c=df_labeled["Cluster"], cmap="tab10", s=40)
    ax.set_xlabel("Componente 1" if len(features) >=
                   2 else features[0])
    ax.set_ylabel("Componente 2" if len(features) >= 2 else "")
    ax.set_title("Dispersão dos clusters" +
                  (" (redução via PCA)" if len(features) >= 2 else ""))
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_valorizacao(df_merged, path):
    clusters = sorted(df_merged["Cluster"].unique())
    dados = [df_merged.loc[df_merged["Cluster"] == c,
                            VALORIZACAO_COL].dropna() for c in clusters]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(dados, tick_labels=[f"Cluster {c}" for c in clusters])
    ax.axhline(df_merged[VALORIZACAO_COL].mean(), color="gray",
               linestyle="--", label="Média geral")
    ax.set_ylabel("Valorização (%)")
    ax.set_title("Valorização real por cluster")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_tamanho_clusters(df_merged, path):
    contagem = df_merged["Cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([f"Cluster {c}" for c in contagem.index],
           contagem.values, color="tab:blue")
    ax.set_ylabel("Número de ações")
    ax.set_title("Tamanho de cada cluster")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_ranking_features(features_ranking, features_finais, path):
    # `features_ranking` guarda a ordem de ELIMINAÇÃO do RFE (menos relevante primeiro).
    # As que sobraram no modelo final são as mais relevantes — aparecem por último/em verde.
    ordem = list(features_ranking) + list(features_finais)
    posicoes = list(range(1, len(ordem) + 1))
    cores = ["tab:gray"] * len(features_ranking) + \
        ["tab:green"] * len(features_finais)

    fig, ax = plt.subplots(figsize=(8, max(4, len(ordem) * 0.4)))
    ax.barh(posicoes, posicoes, color=cores)
    ax.set_yticks(posicoes)
    ax.set_yticklabels(ordem)
    ax.set_xlabel(
        "Posição no ranking de relevância (maior = mais relevante)")
    ax.set_title("Relevância das features (RFE não supervisionado)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _calcular_kpis(melhor, resultado_final, df_merged, sweep_results):
    clusters = sorted(df_merged["Cluster"].unique())
    valorizacao_por_cluster = {
        c: df_merged.loc[df_merged["Cluster"] == c, VALORIZACAO_COL].dropna()
        for c in clusters
    }

    grupos_anova = [v for v in valorizacao_por_cluster.values() if len(v) >= 2]
    anova_p_valor = None
    if len(grupos_anova) >= 2:
        _, anova_p_valor = stats.f_oneway(*grupos_anova)

    return {
        "melhor_n_features": melhor["n_features"],
        "silhouette_sweep": melhor["silhouette"],
        "bouldin_sweep": melhor["bouldin"],
        "k_final": resultado_final["k"],
        "silhouette_final": resultado_final["silhouette"],
        "bouldin_final": resultado_final["davies_bouldin"],
        "features_final": resultado_final["features"],
        "features_ranking": resultado_final["features_ranking"],
        "tamanho_clusters": df_merged["Cluster"].value_counts().sort_index().to_dict(),
        "valorizacao_media_por_cluster": {c: v.mean() for c, v in valorizacao_por_cluster.items()},
        "valorizacao_mediana_por_cluster": {c: v.median() for c, v in valorizacao_por_cluster.items()},
        "valorizacao_desvio_por_cluster": {c: v.std() for c, v in valorizacao_por_cluster.items()},
        "valorizacao_media_geral": df_merged[VALORIZACAO_COL].mean(),
        "anova_p_valor": anova_p_valor,
        "n_configuracoes_testadas": len(sweep_results),
    }


def _tabela_markdown(headers, rows):
    linhas = ["| " + " | ".join(headers) + " |",
              "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        linhas.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(linhas)


def _considerações_finais(kpis):
    melhor_cluster = max(
        kpis["valorizacao_media_por_cluster"], key=kpis["valorizacao_media_por_cluster"].get)
    pior_cluster = min(
        kpis["valorizacao_media_por_cluster"], key=kpis["valorizacao_media_por_cluster"].get)

    if kpis["anova_p_valor"] is None:
        interpretacao_anova = (
            "Não foi possível calcular a ANOVA (clusters com poucas observações).")
    elif kpis["anova_p_valor"] < 0.05:
        interpretacao_anova = (
            f"O p-valor da ANOVA ({kpis['anova_p_valor']:.4f}) é menor que 0,05, o que sugere "
            "diferença estatisticamente significativa na valorização média entre os clusters.")
    else:
        interpretacao_anova = (
            f"O p-valor da ANOVA ({kpis['anova_p_valor']:.4f}) é maior ou igual a 0,05, o que "
            "não permite rejeitar a hipótese de que a valorização média é semelhante entre os "
            "clusters formados.")

    return f"""Com base na execução do pipeline, entre as {kpis['n_configuracoes_testadas']} \
configurações testadas (1 a 10 features), a que obteve o melhor silhouette médio usou \
**{kpis['melhor_n_features']} feature(s)** (silhouette médio de \
**{kpis['silhouette_sweep']:.4f}**, Davies-Bouldin médio de **{kpis['bouldin_sweep']:.4f}**). \
O fit final, determinístico, aplicado a essa configuração formou **{kpis['k_final']} clusters** \
(silhouette **{kpis['silhouette_final']:.4f}**, Davies-Bouldin **{kpis['bouldin_final']:.4f}**).

Considerando a valorização real das ações no período analisado, o **Cluster {melhor_cluster}** \
teve a maior valorização média (**{kpis['valorizacao_media_por_cluster'][melhor_cluster]:.2f}%**), \
enquanto o **Cluster {pior_cluster}** teve a menor \
(**{kpis['valorizacao_media_por_cluster'][pior_cluster]:.2f}%**), frente a uma valorização média \
geral de **{kpis['valorizacao_media_geral']:.2f}%** no período. {interpretacao_anova}

> ✏️ **Espaço para complementar:** interprete esses resultados à luz da literatura revisada em \
`artigos-uteis/` — por exemplo, se a separação por indicadores fundamentalistas realmente se \
traduziu em desempenho de mercado diferenciado, quais indicadores dominaram a formação dos \
clusters e por quê, e que direções de pesquisa futura esses resultados sugerem."""


LIMITACOES = """- **Amostra pequena:** a base final tem poucas dezenas de ações (após limpeza de \
linhas/colunas vazias), o que limita a robustez estatística dos clusters e da ANOVA.
- **Aleatoriedade do KMeans:** os valores de silhouette/Davies-Bouldin do sweep (seção acima) são \
médias de 10 execuções aleatórias por configuração; já o modelo final usado nos gráficos e tabelas \
deste relatório é um único fit determinístico (`random_state` fixo) para a configuração vencedora, \
podendo diferir ligeiramente da média do sweep.
- **Qualidade dos dados:** os indicadores fundamentalistas vêm da API do Yahoo Finance \
(`yfinance`), que pode conter valores desatualizados, ausentes ou inconsistentes entre ativos.
- **Janela fixa de valorização:** a valorização real usada na comparação é calculada para um \
único intervalo de datas, que pode não representar todos os regimes de mercado."""


def _render_markdown(kpis, chart_files, output_path):
    n_features_rows = [
        [r["n_features"], f"{r['silhouette']:.4f}", f"{r['bouldin']:.4f}"]
        for r in kpis["sweep_results"]
    ]

    cluster_rows = []
    for c in sorted(kpis["tamanho_clusters"]):
        cluster_rows.append([
            f"Cluster {c}",
            kpis["tamanho_clusters"][c],
            f"{kpis['valorizacao_media_por_cluster'].get(c, float('nan')):.2f}",
            f"{kpis['valorizacao_mediana_por_cluster'].get(c, float('nan')):.2f}",
            f"{kpis['valorizacao_desvio_por_cluster'].get(c, float('nan')):.2f}",
        ])

    conteudo = f"""# Relatório Final — Seleção de Ações via Clustering Não Supervisionado

Gerado automaticamente em {datetime.now().strftime('%d/%m/%Y %H:%M')}.

## Resumo executivo (KPIs principais)

{_tabela_markdown(
        ["KPI", "Valor"],
        [
            ["Número de features do modelo final", kpis["melhor_n_features"]],
            ["Número de clusters (k)", kpis["k_final"]],
            ["Silhouette médio (sweep)", f"{kpis['silhouette_sweep']:.4f}"],
            ["Davies-Bouldin médio (sweep)", f"{kpis['bouldin_sweep']:.4f}"],
            ["Silhouette (fit final)", f"{kpis['silhouette_final']:.4f}"],
            ["Davies-Bouldin (fit final)", f"{kpis['bouldin_final']:.4f}"],
            ["Valorização média geral no período", f"{kpis['valorizacao_media_geral']:.2f}%"],
            ["p-valor ANOVA (valorização entre clusters)",
             f"{kpis['anova_p_valor']:.4f}" if kpis["anova_p_valor"] is not None else "N/A"],
        ],
    )}

## Resultados do sweep (1 a 10 features)

Cada linha representa a média de 10 execuções de KMeans para aquela quantidade de features \
(ver `src/clustering.py:execution`). A configuração destacada no gráfico foi a escolhida para o \
modelo final por ter o maior silhouette médio.

{_tabela_markdown(["Nº de features", "Silhouette (médio)", "Davies-Bouldin (médio)"], n_features_rows)}

![Silhouette e Davies-Bouldin por número de features]({chart_files['sweep']})

## Modelo final selecionado

- **Features utilizadas:** {', '.join(kpis['features_final'])}
- **Número de clusters (k):** {kpis['k_final']}
- **Silhouette:** {kpis['silhouette_final']:.4f}
- **Davies-Bouldin:** {kpis['bouldin_final']:.4f}

![Dispersão dos clusters]({chart_files['dispersao']})

## Clusters vs. valorização real

{_tabela_markdown(
        ["Cluster", "Nº de ações", "Valorização média (%)",
         "Valorização mediana (%)", "Desvio-padrão (%)"],
        cluster_rows,
    )}

![Valorização real por cluster]({chart_files['valorizacao']})

![Tamanho de cada cluster]({chart_files['tamanho']})

## Ranking de relevância das features (RFE)

Ordem de eliminação do RFE não supervisionado — as últimas da lista são as mais relevantes, por \
terem sobrevivido até o modelo final.

![Ranking de relevância das features]({chart_files['ranking']})

## Considerações finais

{_considerações_finais(kpis)}

## Limitações

{LIMITACOES}
"""
    output_path.write_text(conteudo, encoding="utf-8")


def generate_report(df, numeric_columns, sweep_results, df_completo):
    """Gera o relatório final (Markdown + gráficos PNG) em `codigo/reports/`."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    melhor = _melhor_configuracao(sweep_results)
    resultado_final = fit_best_model(
        df, numeric_columns, n_features=melhor["n_features"])

    df_merged = pd.merge(
        resultado_final["df_labeled"],
        df_completo[["ticker", VALORIZACAO_COL]],
        on="ticker", how="left")

    kpis = _calcular_kpis(melhor, resultado_final, df_merged, sweep_results)
    kpis["sweep_results"] = sweep_results

    chart_files = {
        "sweep": "figures/silhouette_davies_bouldin.png",
        "dispersao": "figures/dispersao_clusters.png",
        "valorizacao": "figures/valorizacao_por_cluster.png",
        "tamanho": "figures/tamanho_clusters.png",
        "ranking": "figures/ranking_features.png",
    }

    _grafico_sweep(sweep_results, melhor, FIGURES_DIR / "silhouette_davies_bouldin.png")
    _grafico_dispersao(df_merged, resultado_final["features"],
                        FIGURES_DIR / "dispersao_clusters.png")
    _grafico_valorizacao(df_merged, FIGURES_DIR / "valorizacao_por_cluster.png")
    _grafico_tamanho_clusters(df_merged, FIGURES_DIR / "tamanho_clusters.png")
    _grafico_ranking_features(
        resultado_final["features_ranking"], resultado_final["features"],
        FIGURES_DIR / "ranking_features.png")

    _render_markdown(kpis, chart_files, REPORT_PATH)

    print(f"\nRelatório final gerado em: {REPORT_PATH}")
    return REPORT_PATH
