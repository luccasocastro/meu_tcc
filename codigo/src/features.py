import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def unsupervised_rfe(df, n_features_to_select=3, step=1, random_state=42, n_init=10):
    """
    Implementação de RFE adaptado para clustering não supervisionado.
    """
    X = df.copy()
    features = list(X.columns)
    features_ranking = []

    def find_optimal_k(X_subset):
        best_k, best_score = -1, -1
        for k in range(2, min(10, len(X_subset))):
            try:
                kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
                labels = kmeans.fit_predict(X_subset)
                score = silhouette_score(X_subset, labels)
                if np.isnan(score):
                    continue
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception:
                continue
        return best_k if best_k > 1 else 2

    while len(features) > n_features_to_select:
        optimal_k = find_optimal_k(X[features])

        feature_scores = {}
        for feature in features:
            temp_features = [f for f in features if f != feature]
            try:
                kmeans = KMeans(n_clusters=optimal_k,
                                random_state=random_state, n_init=n_init)
                labels = kmeans.fit_predict(X[temp_features])
                score = silhouette_score(X[temp_features], labels)
                if np.isnan(score):
                    score = -1  # Penaliza features que resultam em clustering inválido
                feature_scores[feature] = score
            except Exception:
                feature_scores[feature] = -1

        sorted_features = sorted(
            feature_scores.items(), key=lambda x: x[1], reverse=True)
        features_to_remove = [f[0] for f in sorted_features[:min(
            step, len(features) - n_features_to_select)]]

        for f in features_to_remove:
            features.remove(f)
            features_ranking.append(f)

        print(f"Iteração: Mantidas {len(features)} features")
        print(f"Removidas: {features_to_remove}")

    print("\nFeatures selecionadas:", features)
    print("Ordem de eliminação:", features_ranking)

    return df[features], features_ranking
