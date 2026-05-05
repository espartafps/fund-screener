"""
Pipeline Runner — Orquestra todas as etapas do Fund Screener.

Uso:
    python scripts/run_pipeline.py              # Pipeline completo
    python scripts/run_pipeline.py --step collect   # Só coleta
    python scripts/run_pipeline.py --step features  # Só features
    python scripts/run_pipeline.py --step cluster   # Só clusterização
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

# Diretórios
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")


def step_collect() -> None:
    """Etapa 1: Coleta de dados da CVM."""
    from src.data.cvm_collector import CVMCollector

    logger.info("=" * 60)
    logger.info("ETAPA 1 — COLETA DE DADOS")
    logger.info("=" * 60)

    with CVMCollector(raw_dir=RAW_DIR) as collector:
        collector.collect_all(start_year=2020)


def step_process() -> None:
    """Etapa 2: Processamento e filtro de elegibilidade."""
    from src.data.data_store import DataStore

    logger.info("=" * 60)
    logger.info("ETAPA 2 — PROCESSAMENTO")
    logger.info("=" * 60)

    store = DataStore(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR)
    store.build_processed_dataset(
        min_pl=10_000_000,
        min_cotistas=20,
        min_history_days=252,
    )


def step_features() -> None:
    """Etapa 3: Feature engineering."""
    import pandas as pd
    from src.features.risk_metrics import build_all_features

    logger.info("=" * 60)
    logger.info("ETAPA 3 — FEATURE ENGINEERING")
    logger.info("=" * 60)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    informe = pd.read_parquet(PROCESSED_DIR / "eligible_funds.parquet")

    # TODO: Carregar benchmarks (CDI, Ibovespa) do Banco Central / B3
    features = build_all_features(informe)
    features.to_parquet(FEATURES_DIR / "fund_features.parquet", index=False)
    logger.success(f"Features salvas: {len(features):,} fundos")


def step_cluster() -> None:
    """Etapa 4: Clusterização e scoring."""
    import pandas as pd
    from src.models.clustering import cluster_funds
    from src.models.scoring import compute_scores

    logger.info("=" * 60)
    logger.info("ETAPA 4 — CLUSTERIZAÇÃO E SCORING")
    logger.info("=" * 60)

    features = pd.read_parquet(FEATURES_DIR / "fund_features.parquet")

    clustered, result = cluster_funds(features)
    scored = compute_scores(clustered)

    scored.to_parquet(FEATURES_DIR / "scored_funds.parquet", index=False)
    logger.success(f"Pipeline completo: {len(scored):,} fundos pontuados em {result.n_clusters} clusters")


STEPS = {
    "collect": step_collect,
    "process": step_process,
    "features": step_features,
    "cluster": step_cluster,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fund Screener Pipeline")
    parser.add_argument(
        "--step",
        choices=list(STEPS.keys()) + ["all"],
        default="all",
        help="Etapa específica ou 'all' para pipeline completo",
    )
    args = parser.parse_args()

    if args.step == "all":
        for name, fn in STEPS.items():
            logger.info(f"\n>>> Executando: {name}")
            fn()
    else:
        STEPS[args.step]()

    logger.success("Pipeline finalizado!")


if __name__ == "__main__":
    main()
