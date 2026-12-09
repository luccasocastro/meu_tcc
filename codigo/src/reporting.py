"""Geração dos relatórios (Markdown + gráficos PNG) para os experimentos do TCC.

Diferente do sweep de avaliação em `clustering.execution` (que mede médias sobre várias repetições
por quantidade de features), este módulo escolhe UMA configuração final — a de maior
silhouette médio no sweep — e produz um fit único e determinístico (`clustering.fit_best_model`)
para gerar clusters, testes estatísticos, caracterização financeira (incluindo ISF) e gráficos.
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

from .cleaning import ajustar_outliers, normalize_data
from .clustering import fit_best_model

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_PATH = REPORTS_DIR / "relatorio_final.md"

VALORIZACAO_COL = "Valorização (%)"
ISF_INPUT_COLUMNS = [
    "returnOnEquity",
    "returnOnAssets",
    "profitMargins",
    "operatingMargins",
    "currentRatio",
    "quickRatio",
    "debtToEquity",
]
ISF_DIMENSIONS = ["Rentabilidade", "Eficiencia", "Liquidez", "Endividamento"]


COR_SILHUETA = "tab:blue"
COR_DB = "tab:orange"
COR_DESTAQUE = "tab:green"
COR_NEUTRA = "0.55"


def _eixo_atributos(ax, n_features):
    ax.set_xticks(list(n_features))
    ax.set_xlabel("Número de atributos selecionados pelo RFE")
    ax.grid(alpha=0.25)


def _melhor_configuracao(sweep_results, casas_decimais=4):
    """Maior Silhueta média; em empate (na precisão reportada), menor nº de atributos."""
    return max(
        sorted(sweep_results, key=lambda r: r["n_features"]),
        key=lambda r: round(r["silhouette"], casas_decimais),
    )


def _selecoes_da_configuracao(execution_metrics, n_features):
    """Agrupa as seleções do RFE nas repetições de uma configuração.

    Retorna uma lista ordenada por frequência (empate: a que apareceu primeiro), cada item
    com o conjunto de atributos, a frequência, as repetições e a semente da primeira
    ocorrência — usada para reproduzir exatamente aquela seleção no ajuste final.
    """
    selecoes = {}
    for m in execution_metrics:
        if m["n_features"] != n_features:
            continue
        chave = tuple(m["features"])
        item = selecoes.setdefault(
            chave, {"features": list(chave), "frequencia": 0, "repeticoes": [], "seed": m["seed"]}
        )
        item["frequencia"] += 1
        item["repeticoes"].append(m.get("repeticao"))
    return sorted(selecoes.values(), key=lambda x: (-x["frequencia"], x["repeticoes"][0]))


def calcular_tabela_isf(df_original):
    """Calcula o Índice de Solidez Financeira (ISF) em 4 dimensões normalizadas [0, 1].

    Dimensões:
    - Rentabilidade (R): média de ROE' e ROA'
    - Eficiência operacional (E): média de Margem Líquida' e Margem Operacional'
    - Liquidez (L): média de Liquidez Corrente' e Liquidez Seca'
    - Endividamento (D): 1 - Dívida sobre Patrimônio'
    """
    missing = [col for col in ISF_INPUT_COLUMNS if col not in df_original.columns]
    if missing:
        raise ValueError(
            "O cálculo do ISF requer as colunas: " + ", ".join(missing)
        )

    base = df_original.loc[:, ["ticker", *ISF_INPUT_COLUMNS]].copy()
    for col in ISF_INPUT_COLUMNS:
        base[col] = pd.to_numeric(base[col], errors="coerce")
        base[col] = base[col].fillna(base[col].median())
        base[col] = ajustar_outliers(base[col].to_numpy())

    norm = normalize_data(base)
    norm["Rentabilidade"] = (norm["returnOnEquity"] + norm["returnOnAssets"]) / 2.0
    norm["Eficiencia"] = (norm["profitMargins"] + norm["operatingMargins"]) / 2.0
    norm["Liquidez"] = (norm["currentRatio"] + norm["quickRatio"]) / 2.0
    norm["Endividamento"] = 1.0 - norm["debtToEquity"]
    norm["ISF"] = norm[ISF_DIMENSIONS].mean(axis=1, skipna=False)
    return norm.loc[:, ["ticker", *ISF_DIMENSIONS, "ISF"]]


def _calcular_eta_quadrado(values, labels):
    vals = np.asarray(values, dtype=float)
    labs = np.asarray(labels)
    valid = np.isfinite(vals)
    vals, labs = vals[valid], labs[valid]
    if len(vals) < 2:
        return np.nan
    grand_mean = vals.mean()
    ss_total = np.sum((vals - grand_mean) ** 2)
    if ss_total == 0:
        return 0.0
    ss_between = sum(
        np.sum(labs == c) * (vals[labs == c].mean() - grand_mean) ** 2
        for c in np.unique(labs)
    )
    return float(ss_between / ss_total)


def _welch_anova(grupos):
    """Implementação geral da ANOVA de Welch (1951) para k >= 2 grupos."""
    k = len(grupos)
    if k < 2:
        return np.nan, np.nan
    ns = np.array([len(g) for g in grupos], dtype=float)
    means = np.array([np.mean(g) for g in grupos], dtype=float)
    vars_ = np.array([np.var(g, ddof=1) for g in grupos], dtype=float)
    if np.any(ns < 2) or np.any(vars_ <= 0):
        return np.nan, np.nan

    w = ns / vars_
    w_sum = np.sum(w)
    x_bar = np.sum(w * means) / w_sum
    term = np.sum(((1.0 - w / w_sum) ** 2) / (ns - 1.0))
    f_stat = (np.sum(w * (means - x_bar) ** 2) / (k - 1.0)) / (
        1.0 + (2.0 * (k - 2.0) / (k**2 - 1.0)) * term
    )
    df1 = k - 1.0
    df2 = (k**2 - 1.0) / (3.0 * term) if term > 0 else np.inf
    p_val = float(1.0 - stats.f.cdf(f_stat, df1, df2))
    return float(f_stat), p_val


def _analise_estatistica_valorizacao(df_merged):
    clusters = sorted(df_merged["Cluster"].unique())
    grupos_dict = {
        c: df_merged.loc[df_merged["Cluster"] == c, VALORIZACAO_COL].dropna().to_numpy(dtype=float)
        for c in clusters
    }

    shapiro_por_cluster = {}
    for c, vals in grupos_dict.items():
        if len(vals) >= 3:
            w_stat, p_val = stats.shapiro(vals)
            shapiro_por_cluster[c] = {"W": float(w_stat), "p": float(p_val), "n": len(vals)}
        else:
            shapiro_por_cluster[c] = {"W": np.nan, "p": np.nan, "n": len(vals)}

    grupos_validos = [v for v in grupos_dict.values() if len(v) >= 2]
    levene_stat, levene_p = (np.nan, np.nan)
    anova_f, anova_p = (np.nan, np.nan)
    welch_f, welch_p = (np.nan, np.nan)
    kruskal_h, kruskal_p = (np.nan, np.nan)

    if len(grupos_validos) >= 2:
        levene_stat, levene_p = stats.levene(*grupos_validos, center="median")
        anova_f, anova_p = stats.f_oneway(*grupos_validos)
        welch_f, welch_p = _welch_anova(grupos_validos)
        kruskal_h, kruskal_p = stats.kruskal(*grupos_validos)

    eta2_valorizacao = _calcular_eta_quadrado(
        df_merged[VALORIZACAO_COL].to_numpy(),
        df_merged["Cluster"].to_numpy(),
    )

    diff_info = None
    if len(clusters) == 2 and all(len(grupos_dict[c]) >= 2 for c in clusters):
        c0, c1 = clusters[0], clusters[1]
        g0, g1 = grupos_dict[c0], grupos_dict[c1]
        diff = float(np.mean(g1) - np.mean(g0))
        v0, v1 = np.var(g0, ddof=1), np.var(g1, ddof=1)
        n0, n1 = len(g0), len(g1)
        se = np.sqrt(v0 / n0 + v1 / n1)
        df_w = ((v0 / n0 + v1 / n1) ** 2) / (
            ((v0 / n0) ** 2) / (n0 - 1) + ((v1 / n1) ** 2) / (n1 - 1)
        )
        t_crit = stats.t.ppf(0.975, df_w)
        ci_low, ci_high = diff - t_crit * se, diff + t_crit * se
        s_pooled = np.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2))
        cohens_d = diff / s_pooled if s_pooled > 0 else 0.0
        correction = 1.0 - (3.0 / (4.0 * (n0 + n1) - 9.0))
        hedges_g = cohens_d * correction
        diff_info = {
            "contraste": f"Cluster {c1} - Cluster {c0}",
            "diff_media": diff,
            "ic95_inf": float(ci_low),
            "ic95_sup": float(ci_high),
            "hedges_g": float(hedges_g),
        }

    return {
        "shapiro": shapiro_por_cluster,
        "levene": {"stat": float(levene_stat), "p": float(levene_p)},
        "anova": {"F": float(anova_f), "p": float(anova_p)},
        "welch": {"F": float(welch_f), "p": float(welch_p)},
        "kruskal": {"H": float(kruskal_h), "p": float(kruskal_p)},
        "eta2_valorizacao": eta2_valorizacao,
        "diff_info": diff_info,
    }


def _caracterizacao_financeira(df_completo, df_labeled, df_isf):
    merged = (
        df_labeled[["ticker", "Cluster"]]
        .merge(df_completo, on="ticker", how="left", validate="one_to_one")
        .merge(df_isf, on="ticker", how="left", validate="one_to_one")
    )

    clusters = sorted(merged["Cluster"].unique())
    por_cluster = {}
    for c in clusters:
        sub = merged.loc[merged["Cluster"] == c]
        por_cluster[c] = {
            "n": int(len(sub)),
            "tickers": list(sub.sort_values("marketCap", ascending=False)["ticker"])
            if "marketCap" in sub.columns
            else list(sub["ticker"]),
            "roe_med": float(sub["returnOnEquity"].median() * 100),
            "roa_med": float(sub["returnOnAssets"].median() * 100),
            "ml_med": float(sub["profitMargins"].median() * 100),
            "mo_med": float(sub["operatingMargins"].median() * 100),
            "lc_med": float(sub["currentRatio"].median()),
            "ls_med": float(sub["quickRatio"].median()),
            "dp_med": float(sub["debtToEquity"].median()),
            "pl_med": float(sub["trailingPE"].median()),
            "pvp_med": float(sub["priceToBook"].median()),
            "market_cap_bi": float(sub["marketCap"].median() / 1e9) if "marketCap" in sub.columns else np.nan,
            "ev_bi": float(sub["enterpriseValue"].median() / 1e9) if "enterpriseValue" in sub.columns else np.nan,
            "ebitda_bi": float(sub["ebitda"].median() / 1e9) if "ebitda" in sub.columns else np.nan,
            "cash_bi": float(sub["totalCash"].median() / 1e9) if "totalCash" in sub.columns else np.nan,
            "debt_bi": float(sub["totalDebt"].median() / 1e9) if "totalDebt" in sub.columns else np.nan,
            "isf_mean": float(sub["ISF"].mean()),
            "isf_median": float(sub["ISF"].median()),
            "isf_std": float(sub["ISF"].std()),
            "dimensoes_mean": {d: float(sub[d].mean()) for d in ISF_DIMENSIONS},
        }

    eta2_isf = _calcular_eta_quadrado(
        merged["ISF"].to_numpy(),
        merged["Cluster"].to_numpy(),
    )
    return {"por_cluster": por_cluster, "eta2_isf": eta2_isf, "merged": merged}


def _grafico_sweep(sweep_results, melhor, path):
    n_features = [r["n_features"] for r in sweep_results]
    silhouette = [r["silhouette"] for r in sweep_results]
    bouldin = [r["bouldin"] for r in sweep_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, valores, cor, marcador, titulo in [
        (ax1, silhouette, COR_SILHUETA, "o", "Silhueta média (maior = melhor)"),
        (ax2, bouldin, COR_DB, "s", "Davies-Bouldin médio (menor = melhor)"),
    ]:
        ax.plot(n_features, valores, marker=marcador, color=cor, linewidth=2, markersize=7)
        ax.axvline(melhor["n_features"], color=COR_NEUTRA, linestyle="--", linewidth=1.2,
                   label=f"Configuração escolhida ({melhor['n_features']} atributo(s))")
        ax.set_title(titulo)
        _eixo_atributos(ax, n_features)
        ax.legend(loc="best")
    ax1.set_ylabel("Silhueta")
    ax2.set_ylabel("Davies-Bouldin")
    fig.suptitle("Qualidade do agrupamento por número de atributos (médias de 10 repetições)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_dispersao(df_labeled, features, path):
    if len(features) < 2:
        _grafico_dispersao_1d(df_labeled, features[0], path)
        return

    coords = PCA(n_components=2, random_state=42).fit_transform(df_labeled[features])

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=df_labeled["Cluster"], cmap="tab10", s=40)
    ax.set_xlabel("Componente 1")
    ax.set_ylabel("Componente 2")
    ax.set_title("Dispersão dos clusters (redução via PCA)")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_dispersao_1d(df_labeled, feature, path):
    """Modelo com um único atributo: uma faixa por grupo, com leve deslocamento vertical
    determinístico para que pontos com valores próximos não se sobreponham."""
    clusters = sorted(df_labeled["Cluster"].unique())
    rng = np.random.default_rng(42)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(8, 3 + 0.6 * len(clusters)))
    for pos, cluster in enumerate(clusters):
        valores = df_labeled.loc[df_labeled["Cluster"] == cluster, feature].to_numpy()
        jitter = rng.uniform(-0.15, 0.15, size=len(valores))
        ax.scatter(
            valores,
            np.full(len(valores), pos) + jitter,
            color=cmap(cluster % 10),
            s=40,
            alpha=0.8,
            label=f"Grupo {cluster} ({len(valores)} ações)",
        )
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels([f"Grupo {c}" for c in clusters])
    ax.set_ylim(-0.6, len(clusters) - 0.4)
    ax.set_xlabel(f"{feature} (normalizado)")
    ax.set_title("Dispersão dos clusters (modelo com um único atributo)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_valorizacao(df_merged, path):
    clusters = sorted(df_merged["Cluster"].unique())
    dados = [df_merged.loc[df_merged["Cluster"] == c, VALORIZACAO_COL].dropna() for c in clusters]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(
        dados,
        tick_labels=[f"Grupo {c}\n(n={len(v)})" for c, v in zip(clusters, dados)],
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black",
                   "markersize": 8},
        medianprops={"color": COR_DB, "linewidth": 2},
    )
    ax.axhline(df_merged[VALORIZACAO_COL].mean(), color=COR_NEUTRA, linestyle="--",
               label="Média geral")
    ax.plot([], [], "D", color="white", markeredgecolor="black", label="Média do grupo")
    ax.plot([], [], color=COR_DB, linewidth=2, label="Mediana do grupo")
    ax.set_ylabel("Valorização (%)")
    ax.set_title("Valorização histórica por grupo (2019–2024)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_qq_valorizacao(df_merged, path):
    clusters = sorted(df_merged["Cluster"].unique())
    fig, axes = plt.subplots(1, len(clusters), figsize=(5.5 * len(clusters), 4.5))
    if len(clusters) == 1:
        axes = [axes]
    for ax, c in zip(axes, clusters):
        vals = df_merged.loc[df_merged["Cluster"] == c, VALORIZACAO_COL].dropna().to_numpy()
        stats.probplot(vals, dist="norm", plot=ax)
        ax.set_title(f"Gráfico Q-Q — Grupo {c} (n={len(vals)})")
        ax.set_xlabel("Quantis teóricos")
        ax.set_ylabel("Valorização observada (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_tamanho_clusters(df_merged, path):
    contagem = df_merged["Cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    barras = ax.bar([f"Grupo {c}" for c in contagem.index], contagem.values,
                    color=COR_SILHUETA, width=0.6)
    ax.bar_label(barras, labels=[f"{v} ações" for v in contagem.values], padding=3)
    ax.set_ylabel("Número de ações")
    ax.set_ylim(0, contagem.max() * 1.12)
    ax.set_title("Tamanho de cada grupo")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_ranking_features(features_ranking, features_finais, path):
    """Ordem de eliminação do RFE (posição ordinal, não magnitude de importância)."""
    ordem = list(features_ranking) + list(features_finais)
    posicoes = list(range(1, len(ordem) + 1))
    n_elim = len(features_ranking)

    fig, ax = plt.subplots(figsize=(8, max(4, len(ordem) * 0.38)))
    ax.scatter(posicoes[:n_elim], posicoes[:n_elim], color=COR_NEUTRA, s=60, zorder=3,
               label="Eliminado pelo RFE")
    ax.scatter(posicoes[n_elim:], posicoes[n_elim:], color=COR_DESTAQUE, s=90, zorder=3,
               label="Selecionado (modelo final)")
    ax.set_yticks(posicoes)
    ax.set_yticklabels(ordem)
    ax.set_xticks(posicoes)
    ax.set_xlabel("Etapa de eliminação (1 = primeiro eliminado; última = permaneceu)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    ax.set_title("Ordem de eliminação dos atributos pelo RFE não supervisionado")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_perfil_fundamentalista(df, df_labeled, numeric_columns, path):
    normalized = df.loc[:, ["ticker", *numeric_columns]].copy()
    for column in numeric_columns:
        normalized[column] = ajustar_outliers(normalized[column].to_numpy())
    normalized = normalize_data(normalized)
    clustered = normalized.merge(
        df_labeled[["ticker", "Cluster"]],
        on="ticker",
        how="inner",
        validate="one_to_one",
    )
    profile = clustered.groupby("Cluster")[list(numeric_columns)].mean().T

    fig, ax = plt.subplots(
        figsize=(max(8, profile.shape[1] * 1.5), max(5, profile.shape[0] * 0.38))
    )
    image = ax.imshow(profile.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(profile.shape[1]))
    ax.set_xticklabels([f"Grupo {cluster}" for cluster in profile.columns])
    ax.set_yticks(range(profile.shape[0]))
    ax.set_yticklabels(profile.index)
    ax.set_title("Perfil fundamentalista médio por grupo (indicadores normalizados)")
    ax.set_xlabel("Grupo")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Média normalizada (0–1)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_variabilidade_execucoes(execution_metrics, path):
    if not execution_metrics:
        raise ValueError(
            "Não há resultados individuais das execuções para gerar a figura de variabilidade."
        )

    metrics = pd.DataFrame(execution_metrics)
    statistics = (
        metrics.groupby("n_features")
        .agg(
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            bouldin_mean=("bouldin", "mean"),
            bouldin_std=("bouldin", "std"),
            repetitions=("silhouette", "count"),
        )
        .sort_index()
    )
    if (statistics["repetitions"] != 10).any():
        raise ValueError(
            "A figura de variabilidade exige exatamente dez execuções por número de atributos."
        )

    n_features = statistics.index.to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, media, desvio, cor, marcador, titulo, rotulo in [
        (ax1, "silhouette_mean", "silhouette_std", COR_SILHUETA, "o",
         "Silhueta (média ± 1 desvio-padrão)", "Silhueta"),
        (ax2, "bouldin_mean", "bouldin_std", COR_DB, "s",
         "Davies-Bouldin (média ± 1 desvio-padrão)", "Davies-Bouldin"),
    ]:
        ax.errorbar(n_features, statistics[media], yerr=statistics[desvio], marker=marcador,
                    color=cor, linewidth=2, markersize=7, capsize=4)
        ax.set_title(titulo)
        ax.set_ylabel(rotulo)
        _eixo_atributos(ax, n_features)
    fig.suptitle("Variabilidade das métricas nas dez repetições")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_isf_por_cluster(df_isf_merged, path):
    clusters = sorted(df_isf_merged["Cluster"].unique())
    dados = [df_isf_merged.loc[df_isf_merged["Cluster"] == c, "ISF"].dropna() for c in clusters]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(dados, tick_labels=[f"Grupo {c}" for c in clusters])
    ax.axhline(df_isf_merged["ISF"].mean(), color="gray", linestyle="--", label="Média geral")
    ax.set_ylabel("Índice de Solidez Financeira (ISF)")
    ax.set_ylim(0, 1)
    ax.set_title("Distribuição do Índice de Solidez Financeira (ISF) por grupo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_comparacao_metricas_sweep(original_sweep, relative_sweep, path):
    n_orig = [r["n_features"] for r in original_sweep]
    sil_orig = [r["silhouette"] for r in original_sweep]
    db_orig = [r["bouldin"] for r in original_sweep]

    n_rel = [r["n_features"] for r in relative_sweep]
    sil_rel = [r["silhouette"] for r in relative_sweep]
    db_rel = [r["bouldin"] for r in relative_sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(n_orig, sil_orig, marker="o", color="tab:blue", label="Experimento original")
    ax1.plot(n_rel, sil_rel, marker="s", color="tab:green", label="Indicadores relativos")
    ax1.set_title("Índice de Silhueta médio (maior = melhor)")
    _eixo_atributos(ax1, n_orig)
    ax1.set_ylabel("Silhueta")
    ax1.set_ylim(0, 0.85)
    ax1.legend()

    ax2.plot(n_orig, db_orig, marker="o", color="tab:blue", label="Experimento original")
    ax2.plot(n_rel, db_rel, marker="s", color="tab:green", label="Indicadores relativos")
    ax2.set_title("Índice de Davies-Bouldin médio (menor = melhor)")
    _eixo_atributos(ax2, n_orig)
    ax2.set_ylabel("Davies-Bouldin")
    ax2.legend()

    fig.suptitle("Comparação das métricas internas entre os experimentos")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_comparacao_isf_clusters(original_summary, relative_summary, path):
    orig_df = original_summary["financeiro"]["merged"]
    rel_df = relative_summary["financeiro"]["merged"]

    dados = []
    labels = []
    for prefix, df_exp in [("Orig.", orig_df), ("Rel.", rel_df)]:
        for c in sorted(df_exp["Cluster"].unique()):
            dados.append(df_exp.loc[df_exp["Cluster"] == c, "ISF"].dropna())
            labels.append(f"{prefix} G{c}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(dados, tick_labels=labels)
    ax.axhline(orig_df["ISF"].mean(), color="gray", linestyle="--", label="Média geral")
    ax.set_ylabel("Índice de Solidez Financeira (ISF)")
    ax.set_ylim(0, 1)
    ax.set_title("Distribuição do ISF por grupo nos dois experimentos")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_comparacao_dimensoes_isf(original_summary, relative_summary, path):
    cols = []
    col_labels = []
    for prefix, summary in [("Orig.", original_summary), ("Rel.", relative_summary)]:
        for c, info in sorted(summary["financeiro"]["por_cluster"].items()):
            col_labels.append(f"{prefix} G{c}\n(n={info['n']})")
            cols.append(
                [info["dimensoes_mean"][d] for d in ISF_DIMENSIONS] + [info["isf_mean"]]
            )

    matrix = np.array(cols).T
    row_labels = [
        "Rentabilidade (R)",
        "Eficiência (E)",
        "Liquidez (L)",
        "Baixo endividamento (D)",
        "ISF",
    ]

    fig, ax = plt.subplots(figsize=(max(7, len(cols) * 1.6), 4.8))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=text_color, fontweight="bold")
    ax.set_title("Média das dimensões financeiras e do ISF por grupo\n(maior = mais sólido; D = 1 − dívida/patrimônio)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Escala normalizada (0–1)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _calcular_kpis(melhor, resultado_final, df_merged, sweep_results, stats_val, financeiro):
    clusters = sorted(df_merged["Cluster"].unique())
    valorizacao_por_cluster = {
        c: df_merged.loc[df_merged["Cluster"] == c, VALORIZACAO_COL].dropna()
        for c in clusters
    }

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
        "valorizacao_media_por_cluster": {c: float(v.mean()) for c, v in valorizacao_por_cluster.items()},
        "valorizacao_mediana_por_cluster": {c: float(v.median()) for c, v in valorizacao_por_cluster.items()},
        "valorizacao_desvio_por_cluster": {c: float(v.std()) for c, v in valorizacao_por_cluster.items()},
        "valorizacao_media_geral": float(df_merged[VALORIZACAO_COL].mean()),
        "anova_p_valor": stats_val["anova"]["p"],
        "stats_val": stats_val,
        "financeiro": financeiro,
        "n_configuracoes_testadas": len(sweep_results),
    }


def _tabela_markdown(headers, rows):
    linhas = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        linhas.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(linhas)


def _fmt(val, fmt_str=".4f"):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return format(val, fmt_str)


def _considerações_finais(kpis):
    melhor_cluster = max(
        kpis["valorizacao_media_por_cluster"], key=kpis["valorizacao_media_por_cluster"].get
    )
    pior_cluster = min(
        kpis["valorizacao_media_por_cluster"], key=kpis["valorizacao_media_por_cluster"].get
    )
    stats_val = kpis["stats_val"]
    p_anova = stats_val["anova"]["p"]
    p_welch = stats_val["welch"]["p"]
    p_kruskal = stats_val["kruskal"]["p"]
    eta2_isf = kpis["financeiro"]["eta2_isf"]

    if np.isnan(p_anova):
        interpretacao_anova = "Não foi possível calcular a ANOVA."
    elif p_anova < 0.05:
        interpretacao_anova = (
            f"O p-valor da ANOVA ({p_anova:.4f}) é menor que 0,05, o que sugere "
            "diferença estatisticamente significativa na valorização média entre os grupos."
        )
    else:
        interpretacao_anova = (
            f"Os testes estatísticos não indicaram diferença significativa na valorização entre "
            f"os grupos (ANOVA p={p_anova:.4f}; Welch p={_fmt(p_welch)}; Kruskal-Wallis p={_fmt(p_kruskal)})."
        )

    return f"""Com base na execução do pipeline, entre as {kpis['n_configuracoes_testadas']} \
configurações testadas (1 a 10 atributos), a que obteve o melhor silhouette médio usou \
**{kpis['melhor_n_features']} atributo(s)** (silhouette médio de \
**{kpis['silhouette_sweep']:.4f}**, Davies-Bouldin médio de **{kpis['bouldin_sweep']:.4f}**). \
O ajuste final, determinístico, aplicado a essa configuração formou **{kpis['k_final']} grupos** \
(silhouette **{kpis['silhouette_final']:.4f}**, Davies-Bouldin **{kpis['bouldin_final']:.4f}**).

Na avaliação pelo Índice de Solidez Financeira (ISF), a divisão em grupos explicou \
**{eta2_isf * 100:.2f}%** da variabilidade do ISF ($\\eta^2_{{\\text{{ISF}}}} = {eta2_isf:.4f}$). \
Considerando a valorização histórica das ações no período analisado, o **Grupo {melhor_cluster}** \
teve a maior valorização média (**{kpis['valorizacao_media_por_cluster'][melhor_cluster]:.2f}%**), \
enquanto o **Grupo {pior_cluster}** teve a menor \
(**{kpis['valorizacao_media_por_cluster'][pior_cluster]:.2f}%**), frente a uma valorização média \
geral de **{kpis['valorizacao_media_geral']:.2f}%** no período. {interpretacao_anova}"""


LIMITACOES = """- **Amostra pequena:** a base final tem {n_acoes} ações, o que limita o poder estatístico dos testes e favorece grupos desbalanceados.
- **Viés de sobrevivência:** a amostra parte da carteira teórica do Ibovespa de maio a agosto de 2019, mas ações que deixaram de ser negociadas ou foram incorporadas até a coleta não têm dados no Yahoo Finance e ficaram de fora.
- **Dependência entre observações:** a exposição comum das ações a fatores macroeconômicos viola parcialmente o pressuposto de independência.
- **Viés temporal (*look-ahead bias*):** os indicadores fundamentalistas refletem a data da coleta, enquanto a valorização é retrospectiva (2019–2024), portanto a análise não avalia capacidade preditiva.
- **Qualidade dos dados:** os indicadores vêm do Yahoo Finance (`yfinance`), com valores ausentes (como o EBITDA de bancos) imputados pela mediana e sem tratamento setorial específico.
- **Caráter exploratório do ISF:** a atribuição de pesos iguais às quatro dimensões pode influenciar os resultados e, por utilizar indicadores presentes na própria base, o ISF não configura uma validação externa independente."""


def _render_markdown(
    kpis,
    chart_files,
    output_path,
    title="Relatório Final — Seleção de Ações via Clustering Não Supervisionado",
    description=None,
    indicator_rows=None,
):
    n_features_rows = [
        [r["n_features"], f"{r['silhouette']:.4f}", f"{r['bouldin']:.4f}"]
        for r in kpis["sweep_results"]
    ]

    cluster_rows = []
    for c in sorted(kpis["tamanho_clusters"]):
        cluster_rows.append([
            f"Grupo {c}",
            kpis["tamanho_clusters"][c],
            f"{kpis['valorizacao_media_por_cluster'].get(c, float('nan')):.2f}",
            f"{kpis['valorizacao_mediana_por_cluster'].get(c, float('nan')):.2f}",
            f"{kpis['valorizacao_desvio_por_cluster'].get(c, float('nan')):.2f}",
        ])

    st = kpis["stats_val"]
    stat_rows = []
    for c in sorted(st["shapiro"]):
        s = st["shapiro"][c]
        stat_rows.append([f"Shapiro-Wilk — Grupo {c} (n={s['n']})", _fmt(s["W"]), _fmt(s["p"])])
    stat_rows.extend([
        ["Levene (centrado na mediana)", _fmt(st["levene"]["stat"]), _fmt(st["levene"]["p"])],
        ["ANOVA convencional", _fmt(st["anova"]["F"]), _fmt(st["anova"]["p"])],
        ["ANOVA de Welch", _fmt(st["welch"]["F"]), _fmt(st["welch"]["p"])],
        ["Kruskal-Wallis", _fmt(st["kruskal"]["H"]), _fmt(st["kruskal"]["p"])],
    ])

    fin = kpis["financeiro"]["por_cluster"]
    clusters_sorted = sorted(fin)
    fin_headers = ["Indicador"] + [f"Grupo {c}" for c in clusters_sorted]
    fin_rows = [
        ["Número de ações"] + [fin[c]["n"] for c in clusters_sorted],
        ["ROE mediano (%)"] + [f"{fin[c]['roe_med']:.2f}" for c in clusters_sorted],
        ["ROA mediano (%)"] + [f"{fin[c]['roa_med']:.2f}" for c in clusters_sorted],
        ["Margem líquida (%)"] + [f"{fin[c]['ml_med']:.2f}" for c in clusters_sorted],
        ["Margem operacional (%)"] + [f"{fin[c]['mo_med']:.2f}" for c in clusters_sorted],
        ["Liquidez corrente"] + [f"{fin[c]['lc_med']:.2f}" for c in clusters_sorted],
        ["Liquidez seca"] + [f"{fin[c]['ls_med']:.2f}" for c in clusters_sorted],
        ["Dívida/patrimônio (%)"] + [f"{fin[c]['dp_med']:.2f}" for c in clusters_sorted],
        ["P/L mediano"] + [f"{fin[c]['pl_med']:.2f}" for c in clusters_sorted],
        ["P/VP mediano"] + [f"{fin[c]['pvp_med']:.2f}" for c in clusters_sorted],
        ["ISF médio"] + [f"{fin[c]['isf_mean']:.4f}" for c in clusters_sorted],
        ["ISF mediano"] + [f"{fin[c]['isf_median']:.4f}" for c in clusters_sorted],
        ["Desvio-padrão do ISF"] + [f"{fin[c]['isf_std']:.4f}" for c in clusters_sorted],
    ]

    tickers_md = "\n".join(
        f"- **Grupo {c} ({fin[c]['n']} ações):** {', '.join(fin[c]['tickers'])}"
        for c in clusters_sorted
    )

    diff_md = ""
    if st["diff_info"] is not None:
        d = st["diff_info"]
        diff_md = (
            f"\n- **Contraste ({d['contraste']}):** diferença de médias = "
            f"**{d['diff_media']:+.2f} p.p.** (IC 95% Welch: [{d['ic95_inf']:.2f}, {d['ic95_sup']:.2f}]), "
            f"Hedges' $g$ = **{d['hedges_g']:.4f}**, $\\eta^2$ (valorização) = **{st['eta2_valorizacao']:.4f}**."
        )

    descricao_markdown = f"\n{description}\n" if description else ""
    indicadores_markdown = ""
    if indicator_rows:
        indicadores_markdown = f"""
## Indicadores do experimento

{_tabela_markdown(["Indicador", "Coluna utilizada", "Categoria"], indicator_rows)}
"""

    conteudo = f"""# {title}

Gerado automaticamente em {datetime.now().strftime('%d/%m/%Y %H:%M')}.
{descricao_markdown}{indicadores_markdown}
## Resumo executivo (KPIs principais)

{_tabela_markdown(
        ["KPI", "Valor"],
        [
            ["Número de atributos do modelo final", kpis["melhor_n_features"]],
            ["Número de grupos (k)", kpis["k_final"]],
            ["Silhouette médio (sweep)", f"{kpis['silhouette_sweep']:.4f}"],
            ["Davies-Bouldin médio (sweep)", f"{kpis['bouldin_sweep']:.4f}"],
            ["Silhouette (ajuste final)", f"{kpis['silhouette_final']:.4f}"],
            ["Davies-Bouldin (ajuste final)", f"{kpis['bouldin_final']:.4f}"],
            ["Eta-quadrado do ISF", f"{kpis['financeiro']['eta2_isf']:.4f}"],
            ["Valorização média geral no período", f"{kpis['valorizacao_media_geral']:.2f}%"],
            ["p-valor ANOVA convencional", _fmt(st["anova"]["p"])],
            ["p-valor ANOVA de Welch", _fmt(st["welch"]["p"])],
            ["p-valor Kruskal-Wallis", _fmt(st["kruskal"]["p"])],
        ],
    )}

## Resultados do sweep (1 a 10 atributos)

{_tabela_markdown(["Nº de atributos", "Silhouette (médio)", "Davies-Bouldin (médio)"], n_features_rows)}

![Silhouette e Davies-Bouldin por número de atributos]({chart_files['sweep']})

![Variabilidade das métricas nas dez execuções]({chart_files['variabilidade']})

## Modelo final selecionado

- **Atributos utilizados:** {', '.join(kpis['features_final'])} (selecionados em {kpis['frequencia_final']} de {kpis['n_repeticoes']} repetições)
- **Número de grupos (k):** {kpis['k_final']}
- **Silhouette:** {kpis['silhouette_final']:.4f}
- **Davies-Bouldin:** {kpis['bouldin_final']:.4f}

{tickers_md}

![Dispersão dos grupos]({chart_files['dispersao']})

## Estabilidade da seleção de atributos e análise de sensibilidade

Nas {kpis['n_repeticoes']} repetições da configuração escolhida, o RFE produziu as seleções
abaixo. O modelo final usa a seleção mais frequente; as demais foram ajustadas da mesma forma
como análise de sensibilidade.

{_tabela_markdown(
        ["Atributos", "Frequência", "k", "Tamanhos dos grupos", "Silhouette", "Davies-Bouldin",
         "Eta² do ISF", "Kruskal-Wallis (p)", "Modelo final"],
        [[", ".join(e["features"]), f"{e['frequencia']}/{kpis['n_repeticoes']}", e["k"],
          " / ".join(str(t) for t in e["tamanhos"]), f"{e['silhouette']:.4f}",
          f"{e['bouldin']:.4f}", f"{e['eta2_isf']:.4f}", _fmt(e["kruskal_p"]),
          "sim" if e["modelo_final"] else ""]
         for e in kpis["estabilidade"]],
    )}

![Tamanho de cada grupo]({chart_files['tamanho']})

## Caracterização financeira e Índice de Solidez Financeira (ISF)

O ISF combina em escala normalizada $[0, 1]$ as quatro dimensões de solidez financeira:
Rentabilidade ($R$), Eficiência Operacional ($E$), Liquidez ($L$) e Endividamento ($D = 1 - DP'$).
Variabilidade do ISF explicada pelos grupos: $\\eta^2_{{\\text{{ISF}}}} = {kpis['financeiro']['eta2_isf']:.4f}$.

{_tabela_markdown(fin_headers, fin_rows)}

![Perfil fundamentalista médio por grupo]({chart_files['perfil']})

![Boxplot do ISF por grupo]({chart_files['isf']})

## Análise retrospectiva da valorização (2019–2024)

{_tabela_markdown(
        ["Grupo", "Nº de ações", "Valorização média (%)", "Valorização mediana (%)", "Desvio-padrão (%)"],
        cluster_rows,
    )}

### Verificação dos pressupostos e testes estatísticos

{_tabela_markdown(["Teste", "Estatística", "p-valor"], stat_rows)}
{diff_md}

![Valorização real por grupo]({chart_files['valorizacao']})

![Gráfico Q-Q da valorização por grupo]({chart_files['qq']})

## Ranking de relevância dos atributos (RFE)

![Ranking de relevância dos atributos]({chart_files['ranking']})

## Considerações finais

{_considerações_finais(kpis)}

## Limitações

{LIMITACOES.format(n_acoes=sum(kpis["tamanho_clusters"].values()))}
"""
    output_path.write_text(conteudo, encoding="utf-8")


def generate_report(
    df,
    numeric_columns,
    sweep_results,
    df_completo,
    report_path=None,
    figures_dir=None,
    title="Relatório Final — Seleção de Ações via Clustering Não Supervisionado",
    description=None,
    indicator_rows=None,
    execution_metrics=None,
    isf_base=None,
):
    """Gera relatório (Markdown + gráficos PNG) e retorna o resumo estruturado do experimento."""
    report_path = report_path or REPORT_PATH
    figures_dir = figures_dir or FIGURES_DIR
    report_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    melhor = _melhor_configuracao(sweep_results)
    df_isf_base = isf_base if isf_base is not None else calcular_tabela_isf(df_completo)

    # O modelo final reproduz a seleção de atributos MAIS FREQUENTE nas repetições da melhor
    # configuração (usando a semente da sua primeira ocorrência), para que represente o sweep.
    selecoes = _selecoes_da_configuracao(execution_metrics or [], melhor["n_features"])
    seed_final = selecoes[0]["seed"] if selecoes else 42
    resultado_final = fit_best_model(
        df, numeric_columns, n_features=melhor["n_features"], random_state=seed_final
    )
    if selecoes and resultado_final["features"] != selecoes[0]["features"]:
        raise RuntimeError(
            "O ajuste final não reproduziu a seleção mais frequente do sweep: "
            f"{resultado_final['features']} != {selecoes[0]['features']}"
        )

    # Análise de sensibilidade: um ajuste para cada seleção distinta observada no sweep.
    estabilidade = []
    for sel in selecoes:
        r = resultado_final if sel is selecoes[0] else fit_best_model(
            df, numeric_columns, n_features=melhor["n_features"], random_state=sel["seed"]
        )
        merged_sel = pd.merge(
            r["df_labeled"], df_completo[["ticker", VALORIZACAO_COL]], on="ticker", how="left"
        )
        fin_sel = _caracterizacao_financeira(df_completo, r["df_labeled"], df_isf_base)
        st_sel = _analise_estatistica_valorizacao(merged_sel)
        estabilidade.append({
            "features": r["features"],
            "frequencia": sel["frequencia"],
            "k": r["k"],
            "tamanhos": merged_sel["Cluster"].value_counts().sort_index().tolist(),
            "silhouette": r["silhouette"],
            "bouldin": r["davies_bouldin"],
            "eta2_isf": fin_sel["eta2_isf"],
            "kruskal_p": st_sel["kruskal"]["p"],
            "anova_p": st_sel["anova"]["p"],
            "modelo_final": sel is selecoes[0],
        })

    df_merged = pd.merge(
        resultado_final["df_labeled"],
        df_completo[["ticker", VALORIZACAO_COL]],
        on="ticker",
        how="left",
    )
    stats_val = _analise_estatistica_valorizacao(df_merged)
    financeiro = _caracterizacao_financeira(df_completo, resultado_final["df_labeled"], df_isf_base)

    kpis = _calcular_kpis(
        melhor, resultado_final, df_merged, sweep_results, stats_val, financeiro
    )
    kpis["sweep_results"] = sweep_results
    kpis["estabilidade"] = estabilidade
    kpis["n_repeticoes"] = sum(e["frequencia"] for e in estabilidade)
    kpis["frequencia_final"] = estabilidade[0]["frequencia"] if estabilidade else None

    chart_files = {
        "sweep": f"{figures_dir.name}/silhouette_davies_bouldin.png",
        "dispersao": f"{figures_dir.name}/dispersao_clusters.png",
        "perfil": f"{figures_dir.name}/perfil_fundamentalista.png",
        "variabilidade": f"{figures_dir.name}/variabilidade_execucoes.png",
        "valorizacao": f"{figures_dir.name}/valorizacao_por_cluster.png",
        "qq": f"{figures_dir.name}/qq_valorizacao.png",
        "isf": f"{figures_dir.name}/solidez_financeira_isf.png",
        "tamanho": f"{figures_dir.name}/tamanho_clusters.png",
        "ranking": f"{figures_dir.name}/ranking_features.png",
    }

    _grafico_sweep(sweep_results, melhor, figures_dir / "silhouette_davies_bouldin.png")
    _grafico_dispersao(df_merged, resultado_final["features"], figures_dir / "dispersao_clusters.png")
    _grafico_perfil_fundamentalista(
        df, resultado_final["df_labeled"], numeric_columns, figures_dir / "perfil_fundamentalista.png"
    )
    _grafico_variabilidade_execucoes(
        execution_metrics or [], figures_dir / "variabilidade_execucoes.png"
    )
    _grafico_valorizacao(df_merged, figures_dir / "valorizacao_por_cluster.png")
    _grafico_qq_valorizacao(df_merged, figures_dir / "qq_valorizacao.png")
    _grafico_isf_por_cluster(financeiro["merged"], figures_dir / "solidez_financeira_isf.png")
    _grafico_tamanho_clusters(df_merged, figures_dir / "tamanho_clusters.png")
    _grafico_ranking_features(
        resultado_final["features_ranking"],
        resultado_final["features"],
        figures_dir / "ranking_features.png",
    )

    _render_markdown(
        kpis,
        chart_files,
        report_path,
        title=title,
        description=description,
        indicator_rows=indicator_rows,
    )

    print(f"\nRelatório gerado em: {report_path}")
    return kpis


def generate_comparison_report(
    original_sweep,
    relative_sweep,
    output_path,
    original_summary=None,
    relative_summary=None,
    figures_dir=None,
):
    """Gera a comparação completa (métricas, ISF, testes estatísticos e gráficos) entre os dois experimentos."""
    figures_dir = figures_dir or FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)

    original_best = _melhor_configuracao(original_sweep)
    relative_best = _melhor_configuracao(relative_sweep)

    best_rows = [
        ["Experimento original", original_best["n_features"],
         f"{original_best['silhouette']:.4f}", f"{original_best['bouldin']:.4f}"],
        ["Indicadores relativos", relative_best["n_features"],
         f"{relative_best['silhouette']:.4f}", f"{relative_best['bouldin']:.4f}"],
        ["Diferença (relativo - original)", "-",
         f"{relative_best['silhouette'] - original_best['silhouette']:+.4f}",
         f"{relative_best['bouldin'] - original_best['bouldin']:+.4f}"],
    ]
    original_by_features = {result["n_features"]: result for result in original_sweep}
    relative_by_features = {result["n_features"]: result for result in relative_sweep}
    feature_counts = sorted(set(original_by_features) | set(relative_by_features))
    sweep_rows = []
    for n_features in feature_counts:
        original = original_by_features.get(n_features)
        relative = relative_by_features.get(n_features)
        sweep_rows.append([
            n_features,
            f"{original['silhouette']:.4f}" if original else "N/A",
            f"{original['bouldin']:.4f}" if original else "N/A",
            f"{relative['silhouette']:.4f}" if relative else "N/A",
            f"{relative['bouldin']:.4f}" if relative else "N/A",
        ])

    _grafico_comparacao_metricas_sweep(
        original_sweep, relative_sweep, figures_dir / "comparacao_metricas_sweep.png"
    )

    extra_sections = ""
    if original_summary and relative_summary:
        _grafico_comparacao_isf_clusters(
            original_summary, relative_summary, figures_dir / "comparacao_isf_clusters.png"
        )
        _grafico_comparacao_dimensoes_isf(
            original_summary, relative_summary, figures_dir / "comparacao_dimensoes_isf.png"
        )

        orig_fin = original_summary["financeiro"]["por_cluster"]
        rel_fin = relative_summary["financeiro"]["por_cluster"]
        orig_cols = sorted(orig_fin)
        rel_cols = sorted(rel_fin)

        fin_headers = (
            ["Indicador"]
            + [f"Orig. G{c}" for c in orig_cols]
            + [f"Rel. G{c}" for c in rel_cols]
        )

        def _row(label, key, fmt_str=".2f"):
            return (
                [label]
                + [format(orig_fin[c][key], fmt_str) for c in orig_cols]
                + [format(rel_fin[c][key], fmt_str) for c in rel_cols]
            )

        fin_comp_rows = [
            _row("Número de ações", "n", "d"),
            _row("ROE mediano (%)", "roe_med"),
            _row("ROA mediano (%)", "roa_med"),
            _row("Margem líquida (%)", "ml_med"),
            _row("Margem operacional (%)", "mo_med"),
            _row("Liquidez corrente", "lc_med"),
            _row("Liquidez seca", "ls_med"),
            _row("Dívida/patrimônio (%)", "dp_med"),
            _row("ISF médio", "isf_mean", ".4f"),
            _row("ISF mediano", "isf_median", ".4f"),
            _row("Desvio-padrão do ISF", "isf_std", ".4f"),
        ]

        orig_isf_means = [v["isf_mean"] for v in orig_fin.values()]
        rel_isf_means = [v["isf_mean"] for v in rel_fin.values()]
        synth_rows = [
            ["Silhueta média (sweep)", f"{original_summary['silhouette_sweep']:.4f}", f"{relative_summary['silhouette_sweep']:.4f}"],
            ["Davies-Bouldin médio (sweep)", f"{original_summary['bouldin_sweep']:.4f}", f"{relative_summary['bouldin_sweep']:.4f}"],
            ["Silhueta (ajuste final)", f"{original_summary['silhouette_final']:.4f}", f"{relative_summary['silhouette_final']:.4f}"],
            ["Davies-Bouldin (ajuste final)", f"{original_summary['bouldin_final']:.4f}", f"{relative_summary['bouldin_final']:.4f}"],
            ["Número de atributos", original_summary["melhor_n_features"], relative_summary["melhor_n_features"]],
            ["Atributos do modelo final", ", ".join(original_summary["features_final"]), ", ".join(relative_summary["features_final"])],
            ["Frequência da seleção nas repetições", f"{original_summary['frequencia_final']}/{original_summary['n_repeticoes']}", f"{relative_summary['frequencia_final']}/{relative_summary['n_repeticoes']}"],
            ["Número de grupos", original_summary["k_final"], relative_summary["k_final"]],
            ["Maior ISF médio entre grupos", f"{max(orig_isf_means):.4f}", f"{max(rel_isf_means):.4f}"],
            ["Menor ISF médio entre grupos", f"{min(orig_isf_means):.4f}", f"{min(rel_isf_means):.4f}"],
            ["Eta-quadrado do ISF", f"{original_summary['financeiro']['eta2_isf']:.4f}", f"{relative_summary['financeiro']['eta2_isf']:.4f}"],
        ]

        st_o = original_summary["stats_val"]
        st_r = relative_summary["stats_val"]
        shapiro_clusters = sorted(set(st_o["shapiro"]) | set(st_r["shapiro"]))
        stat_comp_rows = [
            [
                f"Shapiro-Wilk — Grupo {c} (p)",
                _fmt(st_o["shapiro"][c]["p"]) if c in st_o["shapiro"] else "N/A",
                _fmt(st_r["shapiro"][c]["p"]) if c in st_r["shapiro"] else "N/A",
            ]
            for c in shapiro_clusters
        ]
        stat_comp_rows.extend([
            ["Levene (p)", _fmt(st_o["levene"]["p"]), _fmt(st_r["levene"]["p"])],
            ["ANOVA convencional (p)", _fmt(st_o["anova"]["p"]), _fmt(st_r["anova"]["p"])],
            ["ANOVA de Welch (p)", _fmt(st_o["welch"]["p"]), _fmt(st_r["welch"]["p"])],
            ["Kruskal-Wallis (p)", _fmt(st_o["kruskal"]["p"]), _fmt(st_r["kruskal"]["p"])],
            ["Eta-quadrado da valorização", _fmt(st_o["eta2_valorizacao"]), _fmt(st_r["eta2_valorizacao"])],
        ])

        extra_sections = f"""
## Caracterização financeira dos grupos (Original vs. Relativo)

{_tabela_markdown(fin_headers, fin_comp_rows)}

## Síntese geométrica e financeira (ISF)

{_tabela_markdown(["Métrica", "Original", "Relativos"], synth_rows)}

![Comparação do ISF por grupo](figures/comparacao_isf_clusters.png)

![Comparação das dimensões do ISF por grupo](figures/comparacao_dimensoes_isf.png)

## Comparação dos testes estatísticos da valorização

{_tabela_markdown(["Teste", "Original", "Relativos"], stat_comp_rows)}
"""

    content = f"""# Comparação dos experimentos de clustering

Gerado automaticamente em {datetime.now().strftime('%d/%m/%Y %H:%M')}.

## Melhores configurações

{_tabela_markdown(
        ["Experimento", "Nº de atributos", "Silhouette médio", "Davies-Bouldin médio"],
        best_rows,
    )}

## Comparação do sweep completo

{_tabela_markdown(
        ["Nº de atributos", "Silhouette original", "Davies-Bouldin original",
         "Silhouette relativo", "Davies-Bouldin relativo"],
        sweep_rows,
    )}

![Comparação das métricas no sweep](figures/comparacao_metricas_sweep.png)
{extra_sections}
Silhouette maior indica melhor separação dos grupos; Davies-Bouldin menor indica
grupos mais compactos e separados. A linha de diferença é calculada como
**indicadores relativos menos experimento original**.

- [Relatório do experimento original](./relatorio_final.md)
- [Relatório do experimento com indicadores relativos](./experimento_relativo/relatorio_final.md)
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"\nRelatório comparativo gerado em: {output_path}")
    return output_path
