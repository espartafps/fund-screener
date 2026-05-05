"""
Coletor de dados da CVM (Comissão de Valores Mobiliários).

Faz download dos informes diários, cadastro e composição de carteira
dos fundos de investimento brasileiros.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
from loguru import logger
from tqdm import tqdm

# ---------------------------------------------------------------------------
# URLs base — portal de dados abertos da CVM
# ---------------------------------------------------------------------------
_BASE = "https://dados.cvm.gov.br/dados/FI"

URLS = {
    "informe_diario": f"{_BASE}/DOC/INF_DIARIO/DADOS/",
    "informe_diario_hist": f"{_BASE}/DOC/INF_DIARIO/DADOS/HIST/",
    "cadastro": f"{_BASE}/CAD/DADOS/cad_fi.csv",
    "composicao": f"{_BASE}/DOC/CDA/DADOS/",
}

# Padrões de arquivo:
# - Histórico (<=2020): ZIP anual em /HIST/ → inf_diario_fi_YYYY.zip
# - Recente  (>=2021): ZIP mensal em /DADOS/ → inf_diario_fi_YYYYMM.zip
_HIST_ZIP_PATTERN = "inf_diario_fi_{yyyy}.zip"
_MONTHLY_ZIP_PATTERN = "inf_diario_fi_{yyyymm}.zip"

# Ano de corte: até este ano, dados estão em /HIST/ como ZIP anual
_HIST_CUTOFF_YEAR = 2020


class CVMCollector:
    """Baixa e persiste dados brutos da CVM em Parquet."""

    def __init__(self, raw_dir: str | Path = "data/raw") -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._client = httpx.Client(timeout=120, follow_redirects=True)

    # ------------------------------------------------------------------
    # Informe diário (cotas, PL, captação, resgate)
    # ------------------------------------------------------------------
    def collect_informe_diario(
        self,
        start_year: int = 2020,
        end_year: int | None = None,
    ) -> Path:
        """Baixa informes diários e salva como Parquet particionado por ano.

        Lógica de URLs da CVM:
        - Anos <= 2020: ZIP anual em /DADOS/HIST/inf_diario_fi_YYYY.zip
        - Anos >= 2021: ZIPs mensais em /DADOS/inf_diario_fi_YYYYMM.zip
        """
        if end_year is None:
            end_year = date.today().year

        output_dir = self.raw_dir / "informe_diario"
        output_dir.mkdir(parents=True, exist_ok=True)

        for year in range(start_year, end_year + 1):
            output_file = output_dir / f"informe_diario_{year}.parquet"
            if output_file.exists():
                logger.info(f"[SKIP] {output_file.name} já existe")
                continue

            frames: list[pd.DataFrame] = []

            if year <= _HIST_CUTOFF_YEAR:
                # Dados históricos: ZIP anual em /HIST/
                df = self._download_hist_zip(year)
                if df is not None:
                    frames.append(df)
            else:
                # Dados recentes (2021+): ZIPs mensais em /DADOS/
                max_month = date.today().month if year == date.today().year else 12
                for month in tqdm(range(1, max_month + 1), desc=f"Informe {year}"):
                    yyyymm = f"{year}{month:02d}"
                    df = self._download_monthly_zip(yyyymm)
                    if df is not None:
                        frames.append(df)

            if frames:
                combined = pd.concat(frames, ignore_index=True)
                combined = self._clean_informe(combined)
                combined.to_parquet(output_file, index=False, engine="pyarrow")
                logger.success(f"[OK] {output_file.name} — {len(combined):,} registros")
            else:
                logger.warning(f"[WARN] Nenhum dado para {year}")

        return output_dir

    def _download_hist_zip(self, year: int) -> pd.DataFrame | None:
        """Baixa ZIP anual do diretório /HIST/ (dados até 2020)."""
        filename = _HIST_ZIP_PATTERN.format(yyyy=year)
        url = URLS["informe_diario_hist"] + filename
        return self._download_and_parse_zip(url)

    def _download_monthly_zip(self, yyyymm: str) -> pd.DataFrame | None:
        """Baixa ZIP mensal do diretório /DADOS/ (dados de 2021 em diante)."""
        filename = _MONTHLY_ZIP_PATTERN.format(yyyymm=yyyymm)
        url = URLS["informe_diario"] + filename
        return self._download_and_parse_zip(url)

    def _download_and_parse_zip(self, url: str) -> pd.DataFrame | None:
        """Baixa um ZIP, extrai os CSVs e retorna DataFrame concatenado."""
        logger.info(f"Baixando {url}")
        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                frames = []
                for name in zf.namelist():
                    if name.endswith(".csv"):
                        with zf.open(name) as f:
                            df = pd.read_csv(
                                f, sep=";", encoding="latin-1", low_memory=False
                            )
                            frames.append(df)
                return pd.concat(frames, ignore_index=True) if frames else None
        except httpx.HTTPStatusError as e:
            logger.error(f"Erro ao baixar {url}: {e}")
            return None
        except zipfile.BadZipFile:
            logger.error(f"Arquivo ZIP corrompido: {url}")
            return None

    @staticmethod
    def _clean_informe(df: pd.DataFrame) -> pd.DataFrame:
        """Padroniza colunas do informe diário."""
        col_map = {
            "CNPJ_FUNDO": "cnpj",
            "DT_COMPTC": "date",
            "VL_TOTAL": "pl",
            "VL_QUOTA": "cota",
            "VL_PATRIM_LIQ": "pl_liquido",
            "CAPTC_DIA": "captacao",
            "RESG_DIA": "resgate",
            "NR_COTST": "cotistas",
        }
        df = df.rename(columns=col_map)

        # Manter apenas colunas conhecidas
        cols = [c for c in col_map.values() if c in df.columns]
        df = df[cols].copy()

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ["pl", "cota", "pl_liquido", "captacao", "resgate"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "cotistas" in df.columns:
            df["cotistas"] = pd.to_numeric(df["cotistas"], errors="coerce").astype("Int64")

        return df.dropna(subset=["date", "cnpj", "cota"])

    # ------------------------------------------------------------------
    # Cadastro dos fundos
    # ------------------------------------------------------------------
    def collect_cadastro(self) -> Path:
        """Baixa o cadastro de fundos e salva como Parquet."""
        output_file = self.raw_dir / "cadastro_fi.parquet"

        logger.info(f"Baixando cadastro: {URLS['cadastro']}")
        resp = self._client.get(URLS["cadastro"])
        resp.raise_for_status()

        df = pd.read_csv(io.StringIO(resp.text), sep=";", encoding="latin-1", low_memory=False)
        df = self._clean_cadastro(df)
        df.to_parquet(output_file, index=False, engine="pyarrow")
        logger.success(f"[OK] cadastro_fi.parquet — {len(df):,} fundos")

        return output_file

    @staticmethod
    def _clean_cadastro(df: pd.DataFrame) -> pd.DataFrame:
        """Padroniza colunas do cadastro."""
        col_map = {
            "CNPJ_FUNDO": "cnpj",
            "DENOM_SOCIAL": "nome",
            "DT_REG": "dt_registro",
            "DT_CONST": "dt_constituicao",
            "DT_CANCEL": "dt_cancelamento",
            "SIT": "situacao",
            "CLASSE": "classe",
            "TP_FUNDO": "tipo",
            "FUNDO_EXCLUSIVO": "exclusivo",
            "FUNDO_COTAS": "fundo_de_cotas",
            "TAXA_ADM": "taxa_adm",
            "TAXA_PERFM": "taxa_perf",
            "ADMIN": "administrador",
            "GESTOR": "gestor",
            "CONDOM": "condominio",
        }
        df = df.rename(columns=col_map)
        cols = [c for c in col_map.values() if c in df.columns]
        df = df[cols].copy()

        for col in ["dt_registro", "dt_constituicao", "dt_cancelamento"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        return df

    # ------------------------------------------------------------------
    # Pipeline completa
    # ------------------------------------------------------------------
    def collect_all(
        self,
        start_year: int = 2020,
        end_year: int | None = None,
    ) -> dict[str, Path]:
        """Executa toda a coleta."""
        logger.info("=" * 60)
        logger.info("INICIANDO COLETA DE DADOS CVM")
        logger.info("=" * 60)

        paths = {
            "informe_diario": self.collect_informe_diario(start_year, end_year),
            "cadastro": self.collect_cadastro(),
        }

        logger.info("=" * 60)
        logger.info("COLETA FINALIZADA")
        logger.info("=" * 60)
        return paths

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> CVMCollector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# -----------------------------------------------------------------------
# CLI rápido
# -----------------------------------------------------------------------
if __name__ == "__main__":
    with CVMCollector() as collector:
        collector.collect_all()
