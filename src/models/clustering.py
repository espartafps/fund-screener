"""
Modelo de Clusterização — Agrupamento comportamental de fundos.

Usa HDBSCAN para agrupar fundos por comportamento real,
independente da classificação ANBIMA.
"""

from __future__ import annotations

from dataclasses import dataclass

import hdbscan
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


@dataclass
class ClusterResult:
    """Resultado da clusterização."""
    labels: np.ndarray
    probabilities: np.ndarray
    n_clusters: int
    n_noise: int
    silhouette: float
    features_scaled: np.ndarray
    pca_2d: np.ndarray | None
    cluster_profiles: pd.DataFrame


# Features padrão para clusterização
DEFAULT_CLUSTER_FEATURES = [
    "ann_vol",
    "sharpe",
    "max_drawdown",
    "skewness",
    "kurtosis",
    "tail_ratio",
    "autocorr_1d",
    "positive_months_pct",
]


def cluster_funds(
    features_df: pd.DataFrame,
    cluster_features: list[str] | None = None,
    min_cluster_size: int = 15,
    min_samples: int = 5,
    metric: str = "euclidean",
) -> tuple[pd.DataFrame, ClusterResult]:
    """
    Clusteriza fundos por comportamento usando HDBSCAN.

    Parameters
    ----------
    features_df : DataFrame com features calculadas (1 linha por fundo)
    cluster_features : Lista de colunas usadas para clusterização
    min_cluster_size : Tamanho mínimo do cluster (HDBSCAN)
    min_samples : Amostras mínimas para core point (HDBSCAN)
    metric : Métrica de distância

    Returns
    -------
    tuple: (DataFrame com labels, ClusterResult)
    """
    if cluster_features is None:
        cluster_features = DEFAULT_CLUSTER_FEATURES

    # Selecionar features disponíveis
    available = [f for f in cluster_features if f in features_df.columns]
    if len(available) < 3:
        raise ValueError(f"Poucas features disponíveis: {available}")

    logger.info(f"Clusterizando com {len(available)} features: {available}")

    # Preparar dados
    X = features_df[available].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    # Clipar outliers extremos: limita a ±10 IQR da mediana por coluna
    for col in X.columns:
        q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            X[col] = X[col].clip(q1 - 10 * iqr, q3 + 10 * iqr)

    # Escalar com RobustScaler (resistente a outliers)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        gen_min_span_tree=True,
    )
    labels = clusterer.fit_predict(X_scaled)
    probabilities = clusterer.probabilities_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()

    # Silhouette score (excluindo noise)
    mask = labels != -1
    sil = 0.0
    if mask.sum() > 1 and n_clusters > 1:
        sil = float(silhouette_score(X_scaled[mask], labels[mask]))

    # PCA 2D para visualização
    pca = PCA(n_components=2)
    pca_2d = pca.fit_transform(X_scaled)

    # Perfis dos clusters
    df_result = features_df.copy()
    df_result["cluster"] = labels
    df_result["cluster_prob"] = probabilities
    df_result["pca_x"] = pca_2d[:, 0]
    df_result["pca_y"] = pca_2d[:, 1]

    profiles = _build_cluster_profiles(df_result, available)

    result = ClusterResult(
        labels=labels,
        probabilities=probabilities,
        n_clusters=n_clusters,
        n_noise=n_noise,
        silhouette=sil,
        features_scaled=X_scaled,
        pca_2d=pca_2d,
        cluster_profiles=profiles,
    )

    logger.success(
        f"Clusterização: {n_clusters} clusters, "
        f"{n_noise} noise points, "
        f"silhouette={sil:.3f}"
    )

    return df_result, result


def _build_cluster_profiles(
    df: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Cria perfil médio de cada cluster."""
    profiles = (
        df[df["cluster"] != -1]
        .groupby("cluster")[features]
        .agg(["mean", "median", "std", "count"])
    )
    return profiles


def label_clusters(profiles: pd.DataFrame) -> dict[int, str]:
    """
    Atribui rótulos descritivos aos clusters com base no perfil.

    Heurística baseada em volatilidade e sharpe médios.
    """
    labels = {}
    for cluster_id in profiles.index.get_level_values(0).unique():
        vol = profiles.loc[cluster_id, ("ann_vol", "mean")]
        sharpe = profiles.loc[cluster_id, ("sharpe", "mean")]
        mdd = profiles.loc[cluster_id, ("max_drawdown", "mean")]

        if vol < 0.02:
            risk = "Baixíssimo Risco"
        elif vol < 0.05:
            risk = "Baixo Risco"
        elif vol < 0.15:
            risk = "Risco Moderado"
        elif vol < 0.25:
            risk = "Alto Risco"
        else:
            risk = "Altíssimo Risco"

        if sharpe > 1.0:
            quality = "Premium"
        elif sharpe > 0.5:
            quality = "Bom"
        elif sharpe > 0:
            quality = "Regular"
        else:
            quality = "Fraco"

        labels[cluster_id] = f"{risk} — {quality}"

    return labels
