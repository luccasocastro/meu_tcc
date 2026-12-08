import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from .cleaning import ajustar_outliers, normalize_data
from .features import unsupervised_rfe

# Número de inicializações do K-means. O padrão do scikit-learn >= 1.4 ("auto") usa uma única
# inicialização com k-means++, o que deixa o resultado preso a ótimos locais dependentes da
# semente. O sweep (milhares de ajustes) usa 10 inicializações; o ajuste final, que define os
# grupos analisados, usa 50 para convergir ao ótimo global.
N_INIT_SWEEP = 10
N_INIT_FINAL = 50


def _preprocessar(df, numeric_columns):
    """Winsorização iterativa + Min-Max aplicadas UMA vez sobre uma cópia da base."""
    df = df.copy()
    for col in numeric_columns:
        df[col] = ajustar_outliers(df[col].values)
    return normalize_data(df)


def execution(df, numeric_columns, step, return_details=False):
    """Uma repetição do sweep: testa de 1 a 10 atributos com sementes derivadas de `step`.

    O pré-processamento é aplicado uma única vez sobre uma cópia de `df` (o `df` recebido
    não é alterado), de modo que todas as repetições partem exatamente da mesma base e
    diferem apenas pela semente usada no RFE e no K-means.
    """
    index_silhouette = []
    index_bouldin = []
    detailed_results = []

    if df.empty:
        raise ValueError("DataFrame está vazio após limpeza.")

    base = _preprocessar(df, numeric_columns)

    for i in range(1, 11):
        seed = 42 + step * 10 + i

        selected_features, _ = unsupervised_rfe(
            base[numeric_columns], n_features_to_select=i, random_state=seed,
            n_init=N_INIT_SWEEP)

        melhor_silhouette, melhor_k = -1.0, -1
        melhor_davies_bouldin = 0.0

        for k in range(2, 10):
            kmeans = KMeans(n_clusters=k, random_state=seed, n_init=N_INIT_SWEEP)
            labels = kmeans.fit_predict(selected_features)
            silhouette_avg = silhouette_score(selected_features, labels)

            if silhouette_avg > melhor_silhouette:
                melhor_silhouette, melhor_k = silhouette_avg, k
                melhor_davies_bouldin = davies_bouldin_score(selected_features, labels)

        print(f"[repetição {step}] {i} atributo(s): {list(selected_features.columns)} "
              f"k={melhor_k} silhouette={melhor_silhouette:.4f} DB={melhor_davies_bouldin:.4f}")
        index_silhouette.append(melhor_silhouette)
        index_bouldin.append(melhor_davies_bouldin)
        detailed_results.append({
            "n_features": i,
            "silhouette": melhor_silhouette,
            "bouldin": melhor_davies_bouldin,
            "k": melhor_k,
            "features": tuple(selected_features.columns),
            "seed": seed,
        })

    media_silhouette = sum(index_silhouette) / len(index_silhouette)
    media_bouldin = sum(index_bouldin) / len(index_bouldin)

    if return_details:
        return media_silhouette, media_bouldin, detailed_results
    return media_silhouette, media_bouldin


def fit_best_model(df, numeric_columns, n_features, random_state=42):
    """Fit único e determinístico: RFE + KMeans para uma quantidade fixa de features.

    Diferente de `execution`, que roda várias repetições para calcular médias de
    silhouette/Davies-Bouldin, esta função existe para produzir UM resultado reprodutível
    (mesmos clusters a cada execução) usado para montar o relatório final.
    """
    df = _preprocessar(df, numeric_columns)

    selected_features, features_ranking = unsupervised_rfe(
        df[numeric_columns], n_features_to_select=n_features, random_state=random_state,
        n_init=N_INIT_SWEEP)

    melhor_silhouette, melhor_k = -1.0, -1
    melhor_davies_bouldin = 0.0
    for k in range(2, 10):
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=N_INIT_FINAL)
        labels = kmeans.fit_predict(selected_features)
        silhouette_avg = silhouette_score(selected_features, labels)

        if silhouette_avg > melhor_silhouette:
            melhor_silhouette, melhor_k = silhouette_avg, k
            melhor_davies_bouldin = davies_bouldin_score(selected_features, labels)

    kmeans = KMeans(n_clusters=melhor_k, random_state=random_state, n_init=N_INIT_FINAL)
    cluster_labels = kmeans.fit_predict(selected_features)

    df_labeled = pd.concat(
        [df[['ticker']].reset_index(drop=True),
         selected_features.reset_index(drop=True)],
        axis=1)
    df_labeled['Cluster'] = cluster_labels

    return {
        "df_labeled": df_labeled,
        "features": list(selected_features.columns),
        "features_ranking": features_ranking,
        "k": melhor_k,
        "silhouette": melhor_silhouette,
        "davies_bouldin": melhor_davies_bouldin,
    }
