"""
Sistema de Scoring — Ranqueamento de fundos dentro de cada cluster.

Calcula um score composto ponderado que permite comparar
fundos de perfil similar entre si.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import MinMaxScaler


# Pesos padrão do score composto
DEFAULT_WEIGHTS = {
    "sharpe": 0.25,
    "sortino": 0.15,
    "max_drawdown": 0.15,       # invertido: menos drawdown = melhor
    "positive_months_pct": 0.15,
    "dd_duration": 0.10,        # invertido
    "tail_ratio": 0.10,
    "autocorr_1d": 0.10,        # invertido: menos autocorrelação = melhor
}

# Métricas onde menor = melhor (serão invertidas na normalização)
INVERTED_METRICS = {"max_drawdown", "dd_duration", "autocorr_1d"}


def compute_scores(
    features_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    within_cluster: bool = True,
) -> pd.DataFrame:
    """
    Calcula score composto e ranking para cada fundo.

    Parameters
    ----------
    features_df : DataFrame com features e coluna 'cluster'
    weights : Pesos para cada métrica no score composto
    within_cluster : Se True, normaliza dentro de cada cluster

    Returns
    -------
    DataFrame com colunas 'score' e 'rank' adicionadas
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    available_metrics = [m for m in weights if m in features_df.columns]
    if not available_metrics:
        raise ValueError("Nenhuma métrica de scoring encontrada no DataFrame")

    logger.info(f"Scoring com {len(available_metrics)} métricas: {available_metrics}")

    df = features_df.copy()

    if within_cluster and "cluster" in df.columns:
        # Normaliza e pontua dentro de cada cluster
        scored_groups = []
        for cluster_id, group in df.groupby("cluster"):
            if cluster_id == -1:
                group = group.copy()
                group["score"] = np.nan
                group["rank"] = np.nan
                scored_groups.append(group)
                continue
            scored = _score_group(group, available_metrics, weights)
            scored_groups.append(scored)
        df = pd.concat(scored_groups)
    else:
        df = _score_group(df, available_metrics, weights)

    # Rank global (para referência)
    df["global_rank"] = df["score"].rank(ascending=False, method="min")

    logger.success(f"Scoring completo para {df['score'].notna().sum():,} fundos")
    return df.sort_values("score", ascending=False)


def _score_group(
    group: pd.DataFrame,
    metrics: list[str],
    weights: dict[str, float],
) -> pd.DataFrame:
    """Normaliza e calcula score para um grupo de fundos."""
    g = group.copy()
    scaler = MinMaxScaler()

    for metric in metrics:
        col = g[metric].replace([np.inf, -np.inf], np.nan)
        median_val = col.median()
        col = col.fillna(0.0 if pd.isna(median_val) else median_val)
        # Clip extreme outliers (±10 IQR)
        q1, q3 = col.quantile(0.25), col.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            col = col.clip(q1 - 10 * iqr, q3 + 10 * iqr)
        values = col.values.reshape(-1, 1)

        if len(values) < 2:
            g[f"{metric}_norm"] = 0.5
            continue

        normalized = scaler.fit_transform(values).flatten()

        # Inverter métricas onde menor = melhor
        if metric in INVERTED_METRICS:
            normalized = 1 - normalized

        g[f"{metric}_norm"] = normalized

    # Score composto ponderado
    total_weight = sum(weights[m] for m in metrics)
    g["score"] = sum(
        g[f"{m}_norm"] * (weights[m] / total_weight) for m in metrics
    )

    # Rank dentro do grupo
    g["rank"] = g["score"].rank(ascending=False, method="min").astype(int)

    return g


def get_top_funds(
    scored_df: pd.DataFrame,
    cluster: int | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Retorna os top N fundos, opcionalmente filtrado por cluster."""
    df = scored_df.copy()
    if cluster is not None:
        df = df[df["cluster"] == cluster]

    return (
        df.nlargest(top_n, "score")[
            ["cnpj", "cluster", "score", "rank", "ann_return", "ann_vol",
             "sharpe", "sortino", "max_drawdown", "positive_months_pct"]
        ]
        .reset_index(drop=True)
    )
