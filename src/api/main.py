"""
API REST — FastAPI para servir os resultados do Fund Screener.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Fund Screener API",
    description="API para análise e seleção inteligente de fundos de investimento brasileiros",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Dados em memória (carregados na inicialização)
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/features")
_scored_df: pd.DataFrame | None = None


def _load_data() -> pd.DataFrame:
    global _scored_df
    if _scored_df is None:
        path = DATA_DIR / "scored_funds.parquet"
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail="Dados ainda não processados. Execute o pipeline primeiro.",
            )
        _scored_df = pd.read_parquet(path)
    return _scored_df


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class FundSummary(BaseModel):
    cnpj: str
    cluster: int
    score: float
    rank: int
    ann_return: float | None = None
    ann_vol: float | None = None
    sharpe: float | None = None
    sortino: float | None = None
    max_drawdown: float | None = None


class ClusterSummary(BaseModel):
    cluster_id: int
    label: str
    n_funds: int
    avg_sharpe: float
    avg_vol: float
    avg_return: float


class HealthResponse(BaseModel):
    status: str
    n_funds: int
    n_clusters: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Status da API e estatísticas básicas."""
    try:
        df = _load_data()
        return HealthResponse(
            status="ok",
            n_funds=len(df),
            n_clusters=df["cluster"].nunique(),
        )
    except HTTPException:
        return HealthResponse(status="no_data", n_funds=0, n_clusters=0)


@app.get("/funds/top", response_model=list[FundSummary])
def get_top_funds(
    cluster: int | None = Query(None, description="Filtrar por cluster"),
    top_n: int = Query(10, ge=1, le=100, description="Número de fundos"),
) -> list[FundSummary]:
    """Retorna os melhores fundos ranqueados por score."""
    df = _load_data()
    if cluster is not None:
        df = df[df["cluster"] == cluster]
    if df.empty:
        raise HTTPException(status_code=404, detail="Nenhum fundo encontrado")

    top = df.nlargest(top_n, "score")
    return [
        FundSummary(
            cnpj=row["cnpj"],
            cluster=int(row["cluster"]),
            score=round(row["score"], 4),
            rank=int(row["rank"]),
            ann_return=_safe_round(row.get("ann_return")),
            ann_vol=_safe_round(row.get("ann_vol")),
            sharpe=_safe_round(row.get("sharpe")),
            sortino=_safe_round(row.get("sortino")),
            max_drawdown=_safe_round(row.get("max_drawdown")),
        )
        for _, row in top.iterrows()
    ]


@app.get("/funds/{cnpj}")
def get_fund_details(cnpj: str) -> dict:
    """Retorna detalhes completos de um fundo."""
    df = _load_data()
    fund = df[df["cnpj"] == cnpj]
    if fund.empty:
        raise HTTPException(status_code=404, detail=f"Fundo {cnpj} não encontrado")
    return fund.iloc[0].to_dict()


@app.get("/clusters", response_model=list[ClusterSummary])
def get_clusters() -> list[ClusterSummary]:
    """Retorna resumo de todos os clusters."""
    df = _load_data()
    df = df[df["cluster"] != -1]

    summaries = []
    for cluster_id, group in df.groupby("cluster"):
        summaries.append(
            ClusterSummary(
                cluster_id=int(cluster_id),
                label=f"Cluster {cluster_id}",
                n_funds=len(group),
                avg_sharpe=round(group["sharpe"].mean(), 3),
                avg_vol=round(group["ann_vol"].mean(), 4),
                avg_return=round(group["ann_return"].mean(), 4),
            )
        )
    return summaries


@app.get("/funds/search/")
def search_funds(
    q: str = Query(..., min_length=3, description="Busca por CNPJ ou nome"),
    limit: int = Query(20, ge=1, le=100),
) -> list[dict]:
    """Busca fundos por CNPJ parcial."""
    df = _load_data()
    mask = df["cnpj"].str.contains(q, case=False, na=False)
    results = df[mask].head(limit)
    return results[["cnpj", "cluster", "score", "rank"]].to_dict(orient="records")


def _safe_round(value: object, decimals: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), decimals)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
