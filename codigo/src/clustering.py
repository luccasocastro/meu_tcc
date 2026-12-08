import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from .cleaning import ajustar_outliers, normalize_data
from .features import unsupervised_rfe


def execution(df, numeric_columns, step, return_details=False):
    index_silhouette = []
    index_bouldin = []
    detailed_results = []

    for i in range(1, 11):
        if df.empty:
            print("\nDataFrame está vazio após limpeza.")
        else:
            # Ajuste de outliers
            print("\nAjustando outliers...")
            for col in numeric_columns:
                df[col] = ajustar_outliers(df[col].values)

            print("Normalização com min-max...")
            df = normalize_data(df)

            print("\nExecutando teste de seleção de features com RFE...")
            # Teste seleção de features
            selected_features, features_ranking = unsupervised_rfe(
                df[numeric_columns], n_features_to_select=i)

            # Agora usamos apenas as features selecionadas
            print("\nAplicando clustering com as features selecionadas:")
            print(selected_features.columns)

            # Redução de dimensões e clustering
            melhor_silhouette, melhor_k = -1.0, -1
            melhor_davies_bouldin = 0.0

            for k in range(2, 10):
                seed = 42 + step * 10 + i
                kmeans = KMeans(n_clusters=k, random_state=seed)
                labels = kmeans.fit_predict(selected_features)
                silhouette_avg = silhouette_score(selected_features, labels)

                if silhouette_avg > melhor_silhouette:
                    melhor_silhouette, melhor_k = silhouette_avg, k
                    db_index = davies_bouldin_score(selected_features, labels)
                    melhor_davies_bouldin = db_index

            # Aplicar KMeans com o número ótimo de clusters
            kmeans = KMeans(n_clusters=melhor_k, random_state=42 + step * 10 + i)
            df['Cluster'] = kmeans.fit_predict(selected_features)
            print(f"Melhor Davis Bouldin: {melhor_davies_bouldin}")
            print(f"Melhor Silhouette: {melhor_silhouette}")
            index_silhouette.append(melhor_silhouette)
            index_bouldin.append(melhor_davies_bouldin)
            detailed_results.append({
                "n_features": i,
                "silhouette": melhor_silhouette,
                "bouldin": melhor_davies_bouldin,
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
    df = df.copy()

    for col in numeric_columns:
        df[col] = ajustar_outliers(df[col].values)

    df = normalize_data(df)

    selected_features, features_ranking = unsupervised_rfe(
        df[numeric_columns], n_features_to_select=n_features, random_state=random_state)

    melhor_silhouette, melhor_k = -1.0, -1
    melhor_davies_bouldin = 0.0
    for k in range(2, 10):
        kmeans = KMeans(n_clusters=k, random_state=random_state)
        labels = kmeans.fit_predict(selected_features)
        silhouette_avg = silhouette_score(selected_features, labels)

        if silhouette_avg > melhor_silhouette:
            melhor_silhouette, melhor_k = silhouette_avg, k
            melhor_davies_bouldin = davies_bouldin_score(selected_features, labels)

    kmeans = KMeans(n_clusters=melhor_k, random_state=random_state)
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
