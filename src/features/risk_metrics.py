"""
Feature Engineering — Métricas de risco e retorno.

Calcula métricas avançadas para cada fundo:
- Retornos em múltiplas janelas
- Volatilidade, VaR, CVaR
- Sharpe, Sortino, Calmar
- Drawdown e recovery
- Momentos estatísticos (skew, kurtosis)
- Métricas relativas a benchmarks
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

# Dias úteis de referência
BIZ_DAYS_YEAR = 252


def compute_returns(cotas: pd.Series) -> pd.Series:
    """Retorno diário simples a partir da série de cotas."""
    return cotas.pct_change()


def compute_log_returns(cotas: pd.Series) -> pd.Series:
    """Retorno logarítmico diário."""
    return np.log(cotas / cotas.shift(1))


# ---------------------------------------------------------------------------
# Métricas de retorno
# ---------------------------------------------------------------------------

def annualized_return(returns: pd.Series, periods: int = BIZ_DAYS_YEAR) -> float:
    """Retorno anualizado."""
    total = (1 + returns.dropna()).prod()
    n_years = len(returns.dropna()) / periods
    if n_years <= 0:
        return 0.0
    return float(total ** (1 / n_years) - 1)


def cumulative_return(returns: pd.Series) -> float:
    """Retorno acumulado total."""
    return float((1 + returns.dropna()).prod() - 1)


def rolling_return(returns: pd.Series, window: int) -> pd.Series:
    """Retorno acumulado em janela móvel."""
    return (1 + returns).rolling(window).apply(lambda x: x.prod() - 1, raw=True)


# ---------------------------------------------------------------------------
# Métricas de risco
# ---------------------------------------------------------------------------

def volatility(returns: pd.Series, periods: int = BIZ_DAYS_YEAR) -> float:
    """Volatilidade anualizada."""
    return float(returns.dropna().std() * np.sqrt(periods))


def downside_deviation(returns: pd.Series, threshold: float = 0.0) -> float:
    """Desvio negativo (downside deviation) anualizado."""
    excess = returns.dropna() - threshold
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    return float(np.sqrt((downside**2).mean()) * np.sqrt(BIZ_DAYS_YEAR))


def var_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    """Value at Risk histórico."""
    return float(returns.dropna().quantile(1 - confidence))


def cvar_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    """Conditional Value at Risk (Expected Shortfall)."""
    var = var_historical(returns, confidence)
    tail = returns.dropna()[returns.dropna() <= var]
    return float(tail.mean()) if len(tail) > 0 else var


def max_drawdown(cotas: pd.Series) -> float:
    """Máximo drawdown a partir da série de cotas."""
    cummax = cotas.cummax()
    drawdowns = (cotas - cummax) / cummax
    return float(drawdowns.min())


def drawdown_duration(cotas: pd.Series) -> int:
    """Duração máxima de drawdown em dias úteis."""
    cummax = cotas.cummax()
    is_dd = cotas < cummax
    if not is_dd.any():
        return 0

    groups = (~is_dd).cumsum()
    dd_lengths = is_dd.groupby(groups).sum()
    return int(dd_lengths.max())


# ---------------------------------------------------------------------------
# Métricas risco-retorno
# ---------------------------------------------------------------------------

def sharpe_ratio(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
) -> float:
    """Sharpe Ratio anualizado."""
    if isinstance(rf_daily, (int, float)):
        excess = returns - rf_daily
    else:
        # Alinha séries
        excess = returns.subtract(rf_daily, fill_value=0)

    excess = excess.dropna()
    if excess.std() == 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(BIZ_DAYS_YEAR))


def sortino_ratio(
    returns: pd.Series,
    rf_daily: pd.Series | float = 0.0,
) -> float:
    """Sortino Ratio anualizado."""
    if isinstance(rf_daily, (int, float)):
        excess = returns - rf_daily
    else:
        excess = returns.subtract(rf_daily, fill_value=0)

    excess = excess.dropna()
    dd = downside_deviation(excess)
    if dd == 0:
        return 0.0
    return float((annualized_return(returns) - annualized_return(rf_daily if isinstance(rf_daily, pd.Series) else pd.Series())) / dd)


def calmar_ratio(returns: pd.Series, cotas: pd.Series) -> float:
    """Calmar Ratio: retorno anualizado / |max drawdown|."""
    mdd = abs(max_drawdown(cotas))
    if mdd == 0:
        return 0.0
    return float(annualized_return(returns) / mdd)


def information_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Information Ratio em relação a um benchmark."""
    active = (returns - benchmark_returns).dropna()
    te = active.std() * np.sqrt(BIZ_DAYS_YEAR)
    if te == 0:
        return 0.0
    return float(active.mean() * BIZ_DAYS_YEAR / te)


def omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    """Omega Ratio."""
    excess = returns.dropna() - threshold
    gains = excess[excess > 0].sum()
    losses = abs(excess[excess <= 0].sum())
    if losses == 0:
        return float("inf")
    return float(gains / losses)


# ---------------------------------------------------------------------------
# Métricas estatísticas / comportamentais
# ---------------------------------------------------------------------------

def tail_ratio(returns: pd.Series) -> float:
    """Razão entre a cauda direita (5%) e esquerda (5%)."""
    r = returns.dropna()
    right = r.quantile(0.95)
    left = abs(r.quantile(0.05))
    if left == 0:
        return float("inf")
    return float(right / left)


def autocorrelation(returns: pd.Series, lag: int = 1) -> float:
    """Autocorrelação dos retornos (lag-1 por padrão)."""
    return float(returns.dropna().autocorr(lag=lag))


# ---------------------------------------------------------------------------
# Métricas relativas a benchmark
# ---------------------------------------------------------------------------

def beta(returns: pd.Series, benchmark: pd.Series) -> float:
    """Beta em relação ao benchmark."""
    aligned = pd.DataFrame({"fund": returns, "bench": benchmark}).dropna()
    if len(aligned) < 2 or aligned["bench"].var() == 0:
        return 0.0
    cov = aligned["fund"].cov(aligned["bench"])
    return float(cov / aligned["bench"].var())


def alpha(
    returns: pd.Series,
    benchmark: pd.Series,
    rf_daily: float = 0.0,
) -> float:
    """Alpha (Jensen's Alpha) anualizado."""
    b = beta(returns, benchmark)
    r_fund = annualized_return(returns)
    r_bench = annualized_return(benchmark)
    return float(r_fund - (rf_daily * BIZ_DAYS_YEAR + b * (r_bench - rf_daily * BIZ_DAYS_YEAR)))


def r_squared(returns: pd.Series, benchmark: pd.Series) -> float:
    """R² da regressão contra o benchmark."""
    aligned = pd.DataFrame({"fund": returns, "bench": benchmark}).dropna()
    if len(aligned) < 2:
        return 0.0
    corr = aligned["fund"].corr(aligned["bench"])
    return float(corr**2)


# ---------------------------------------------------------------------------
# Feature builder — calcula tudo para um fundo
# ---------------------------------------------------------------------------

def build_fund_features(
    cnpj: str,
    cotas: pd.Series,
    benchmark_cdi: pd.Series | None = None,
    benchmark_ibov: pd.Series | None = None,
    windows: list[int] | None = None,
) -> dict:
    """
    Calcula todas as métricas para um único fundo.

    Parameters
    ----------
    cnpj : CNPJ do fundo
    cotas : Série de cotas indexada por data
    benchmark_cdi : Retornos diários do CDI (opcional)
    benchmark_ibov : Retornos diários do Ibovespa (opcional)
    windows : Janelas de cálculo em dias úteis

    Returns
    -------
    dict com todas as features
    """
    if windows is None:
        windows = [21, 63, 126, 252, 504]

    returns = compute_returns(cotas)
    rf = benchmark_cdi if benchmark_cdi is not None else 0.0

    features: dict = {"cnpj": cnpj}

    # Retornos por janela
    for w in windows:
        r = returns.tail(w)
        features[f"return_{w}d"] = cumulative_return(r)
        features[f"vol_{w}d"] = volatility(r)
        features[f"sharpe_{w}d"] = sharpe_ratio(r, rf)

    # Métricas globais
    features["ann_return"] = annualized_return(returns)
    features["ann_vol"] = volatility(returns)
    features["sharpe"] = sharpe_ratio(returns, rf)
    features["sortino"] = sortino_ratio(returns, rf)
    features["calmar"] = calmar_ratio(returns, cotas)
    features["omega"] = omega_ratio(returns)
    features["max_drawdown"] = max_drawdown(cotas)
    features["dd_duration"] = drawdown_duration(cotas)
    features["var_95"] = var_historical(returns, 0.95)
    features["var_99"] = var_historical(returns, 0.99)
    features["cvar_95"] = cvar_historical(returns, 0.95)
    features["skewness"] = float(returns.dropna().skew())
    features["kurtosis"] = float(returns.dropna().kurtosis())
    features["tail_ratio"] = tail_ratio(returns)
    features["autocorr_1d"] = autocorrelation(returns, 1)
    features["positive_months_pct"] = _positive_months_pct(returns)

    # Benchmark metrics
    if benchmark_ibov is not None:
        features["beta_ibov"] = beta(returns, benchmark_ibov)
        features["alpha_ibov"] = alpha(returns, benchmark_ibov)
        features["r2_ibov"] = r_squared(returns, benchmark_ibov)
        features["info_ratio_ibov"] = information_ratio(returns, benchmark_ibov)

    if benchmark_cdi is not None:
        features["pct_cdi"] = _pct_cdi(returns, benchmark_cdi)

    return features


def _positive_months_pct(returns: pd.Series) -> float:
    """Percentual de meses com retorno positivo."""
    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    if len(monthly) == 0:
        return 0.0
    return float((monthly > 0).mean())


def _pct_cdi(returns: pd.Series, cdi: pd.Series) -> float:
    """Retorno do fundo como percentual do CDI."""
    aligned = pd.DataFrame({"fund": returns, "cdi": cdi}).dropna()
    if aligned["cdi"].sum() == 0:
        return 0.0
    cum_fund = (1 + aligned["fund"]).prod() - 1
    cum_cdi = (1 + aligned["cdi"]).prod() - 1
    return float(cum_fund / cum_cdi * 100) if cum_cdi != 0 else 0.0


# ---------------------------------------------------------------------------
# Batch builder
# ---------------------------------------------------------------------------

def build_all_features(
    informe: pd.DataFrame,
    benchmark_cdi: pd.Series | None = None,
    benchmark_ibov: pd.Series | None = None,
) -> pd.DataFrame:
    """Calcula features para todos os fundos no informe."""
    results = []
    cnpjs = informe["cnpj"].unique()

    logger.info(f"Calculando features para {len(cnpjs):,} fundos...")

    for cnpj in cnpjs:
        fund_data = informe[informe["cnpj"] == cnpj].sort_values("date").set_index("date")
        cotas = fund_data["cota"]
        if len(cotas) < 30:
            continue

        try:
            feat = build_fund_features(cnpj, cotas, benchmark_cdi, benchmark_ibov)
            results.append(feat)
        except Exception as e:
            logger.warning(f"Erro no fundo {cnpj}: {e}")

    df = pd.DataFrame(results)
    logger.success(f"Features calculadas: {len(df):,} fundos")
    return df
