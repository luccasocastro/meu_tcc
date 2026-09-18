from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from .cleaning import ajustar_outliers, normalize_data
from .features import unsupervised_rfe


def execution(df, numeric_columns, step):
    index_silhouette = []
    index_bouldin = []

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
                kmeans = KMeans(n_clusters=k)
                labels = kmeans.fit_predict(selected_features)
                silhouette_avg = silhouette_score(selected_features, labels)

                if silhouette_avg > melhor_silhouette:
                    melhor_silhouette, melhor_k = silhouette_avg, k
                    db_index = davies_bouldin_score(selected_features, labels)
                    melhor_davies_bouldin = db_index

            # Aplicar KMeans com o número ótimo de clusters
            kmeans = KMeans(n_clusters=melhor_k)
            df['Cluster'] = kmeans.fit_predict(selected_features)
            print(f"Melhor Davis Bouldin: {melhor_davies_bouldin}")
            print(f"Melhor Silhouette: {melhor_silhouette}")
            index_silhouette.append(melhor_silhouette)
            index_bouldin.append(melhor_davies_bouldin)

    media_silhouette = sum(index_silhouette) / len(index_silhouette)
    media_bouldin = sum(index_bouldin) / len(index_bouldin)

    return media_silhouette, media_bouldin
