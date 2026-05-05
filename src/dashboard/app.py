"""
Dashboard Interativo — Streamlit.

Interface para explorar os resultados da análise de fundos:
- Visão geral dos clusters
- Ranking por cluster
- Detalhes de fundo individual
- Comparação entre fundos
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fund Screener",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("data/features")


@st.cache_data
def load_data() -> pd.DataFrame:
    path = DATA_DIR / "scored_funds.parquet"
    if not path.exists():
        st.error("Dados não encontrados. Execute o pipeline primeiro: `make pipeline`")
        st.stop()
    return pd.read_parquet(path)


@st.cache_data
def load_cadastro() -> pd.DataFrame:
    path = Path("data/raw") / "cadastro_fi.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def sidebar(df: pd.DataFrame) -> dict:
    st.sidebar.title("🏦 Fund Screener")
    st.sidebar.markdown("---")

    clusters = sorted(df[df["cluster"] != -1]["cluster"].unique())
    selected_cluster = st.sidebar.selectbox(
        "Cluster",
        options=["Todos"] + [f"Cluster {c}" for c in clusters],
    )

    top_n = st.sidebar.slider("Top N fundos", 5, 50, 20)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Filtros")
    min_sharpe = st.sidebar.slider("Sharpe mínimo", -1.0, 3.0, 0.0, 0.1)
    max_vol = st.sidebar.slider("Volatilidade máxima", 0.0, 0.5, 0.5, 0.01)
    max_dd = st.sidebar.slider("Max Drawdown mínimo", -0.8, 0.0, -0.8, 0.01)

    return {
        "cluster": None if selected_cluster == "Todos" else int(selected_cluster.split()[-1]),
        "top_n": top_n,
        "min_sharpe": min_sharpe,
        "max_vol": max_vol,
        "max_dd": max_dd,
    }


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------
def page_overview(df: pd.DataFrame) -> None:
    """Visão geral dos clusters."""
    st.header("📊 Visão Geral dos Clusters")

    valid = df[df["cluster"] != -1]
    n_clusters = valid["cluster"].nunique()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de Fundos", f"{len(valid):,}")
    col2.metric("Clusters", n_clusters)
    col3.metric("Sharpe Médio", f"{valid['sharpe'].mean():.2f}")
    col4.metric("Vol. Média", f"{valid['ann_vol'].mean():.2%}")

    # Scatter PCA
    if "pca_x" in df.columns:
        fig_pca = px.scatter(
            valid,
            x="pca_x",
            y="pca_y",
            color="cluster",
            hover_data=["cnpj", "sharpe", "ann_vol", "score"],
            title="Mapa de Clusters (PCA 2D)",
            color_continuous_scale="Viridis",
            opacity=0.6,
        )
        fig_pca.update_layout(height=500)
        st.plotly_chart(fig_pca, use_container_width=True)

    # Perfil dos clusters
    st.subheader("Perfil dos Clusters")
    profiles = (
        valid.groupby("cluster")
        .agg(
            n_fundos=("cnpj", "count"),
            sharpe_medio=("sharpe", "mean"),
            vol_media=("ann_vol", "mean"),
            retorno_medio=("ann_return", "mean"),
            drawdown_medio=("max_drawdown", "mean"),
            score_medio=("score", "mean"),
        )
        .round(4)
    )
    st.dataframe(profiles, use_container_width=True)


def page_ranking(df: pd.DataFrame, filters: dict) -> None:
    """Ranking de fundos."""
    st.header("🏆 Ranking de Fundos")

    filtered = df[df["cluster"] != -1].copy()

    if filters["cluster"] is not None:
        filtered = filtered[filtered["cluster"] == filters["cluster"]]

    filtered = filtered[
        (filtered["sharpe"] >= filters["min_sharpe"])
        & (filtered["ann_vol"] <= filters["max_vol"])
        & (filtered["max_drawdown"] >= filters["max_dd"])
    ]

    top = filtered.nlargest(filters["top_n"], "score")

    display_cols = [
        "cnpj", "cluster", "score", "rank", "ann_return", "ann_vol",
        "sharpe", "sortino", "max_drawdown", "positive_months_pct",
    ]
    available_cols = [c for c in display_cols if c in top.columns]

    st.dataframe(
        top[available_cols].style.format({
            "score": "{:.4f}",
            "ann_return": "{:.2%}",
            "ann_vol": "{:.2%}",
            "sharpe": "{:.2f}",
            "sortino": "{:.2f}",
            "max_drawdown": "{:.2%}",
            "positive_months_pct": "{:.1%}",
        }),
        use_container_width=True,
        height=600,
    )


def page_comparison(df: pd.DataFrame) -> None:
    """Comparação entre fundos."""
    st.header("⚖️ Comparar Fundos")

    cnpjs = st.multiselect(
        "Selecione fundos para comparar (CNPJ)",
        options=df["cnpj"].tolist(),
        max_selections=5,
    )

    if len(cnpjs) < 2:
        st.info("Selecione pelo menos 2 fundos para comparar.")
        return

    comparison = df[df["cnpj"].isin(cnpjs)][
        ["cnpj", "cluster", "score", "ann_return", "ann_vol",
         "sharpe", "sortino", "max_drawdown", "calmar", "var_95"]
    ]
    st.dataframe(comparison, use_container_width=True)

    # Radar chart
    metrics = ["sharpe", "sortino", "positive_months_pct", "tail_ratio"]
    available = [m for m in metrics if m in df.columns]

    if available:
        fig = go.Figure()
        for cnpj in cnpjs:
            row = df[df["cnpj"] == cnpj].iloc[0]
            values = [row.get(m, 0) for m in available]
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=available,
                fill="toself",
                name=cnpj[:14],
            ))
        fig.update_layout(title="Comparação Radar", height=500)
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_data()
    filters = sidebar(df)

    tab1, tab2, tab3 = st.tabs(["📊 Visão Geral", "🏆 Ranking", "⚖️ Comparação"])

    with tab1:
        page_overview(df)
    with tab2:
        page_ranking(df, filters)
    with tab3:
        page_comparison(df)


if __name__ == "__main__":
    main()
