"""
Camada de acesso a dados processados.

Carrega Parquets do data lake e aplica filtros de elegibilidade
para definir o universo de fundos analisáveis.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger


class DataStore:
    """Carrega e filtra dados de fundos a partir do data lake Parquet."""

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        processed_dir: str | Path = "data/processed",
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------
    def load_informe_diario(self) -> pd.DataFrame:
        """Carrega todos os informes diários em um DataFrame unificado."""
        parquet_dir = self.raw_dir / "informe_diario"
        files = sorted(parquet_dir.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"Nenhum parquet encontrado em {parquet_dir}")

        frames = [pd.read_parquet(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"Informe diário carregado: {len(df):,} registros, {df['cnpj'].nunique():,} fundos")
        return df

    def load_cadastro(self) -> pd.DataFrame:
        """Carrega o cadastro de fundos."""
        path = self.raw_dir / "cadastro_fi.parquet"
        df = pd.read_parquet(path)
        logger.info(f"Cadastro carregado: {len(df):,} fundos")
        return df

    # ------------------------------------------------------------------
    # Filtros de elegibilidade
    # ------------------------------------------------------------------
    def filter_eligible_funds(
        self,
        informe: pd.DataFrame,
        cadastro: pd.DataFrame,
        min_pl: float = 10_000_000,
        min_cotistas: int = 20,
        min_history_days: int = 252,
        exclude_exclusive: bool = True,
    ) -> pd.DataFrame:
        """
        Filtra fundos elegíveis para análise.

        Critérios:
        - PL médio acima do mínimo
        - Número mínimo de cotistas
        - Histórico mínimo de dados
        - Exclui fundos exclusivos (opcional)
        - Apenas fundos em funcionamento
        """
        # Fundos a excluir do cadastro (exclusivos)
        excluded: set = set()
        if exclude_exclusive and "exclusivo" in cadastro.columns:
            excluded = set(cadastro[cadastro["exclusivo"] == "S"]["cnpj"])

        # Estatísticas por fundo a partir do informe (fonte primária de elegibilidade)
        stats = (
            informe.groupby("cnpj")
            .agg(
                pl_mean=("pl", "mean"),
                cotistas_mean=("cotistas", "mean"),
                n_days=("date", "count"),
                first_date=("date", "min"),
                last_date=("date", "max"),
            )
            .reset_index()
        )

        eligible = stats[
            (~stats["cnpj"].isin(excluded))
            & (stats["pl_mean"] >= min_pl)
            & (stats["cotistas_mean"] >= min_cotistas)
            & (stats["n_days"] >= min_history_days)
        ]["cnpj"]

        filtered = informe[informe["cnpj"].isin(eligible)].copy()

        logger.info(
            f"Fundos elegíveis: {filtered['cnpj'].nunique():,} "
            f"(de {informe['cnpj'].nunique():,} total)"
        )
        return filtered

    # ------------------------------------------------------------------
    # Pipeline de processamento
    # ------------------------------------------------------------------
    def build_processed_dataset(self, **filter_kwargs: object) -> pd.DataFrame:
        """Carrega, filtra e salva o dataset processado."""
        informe = self.load_informe_diario()
        cadastro = self.load_cadastro()

        filtered = self.filter_eligible_funds(informe, cadastro, **filter_kwargs)

        output = self.processed_dir / "eligible_funds.parquet"
        filtered.to_parquet(output, index=False, engine="pyarrow")
        logger.success(f"Dataset processado salvo em {output}")

        return filtered
