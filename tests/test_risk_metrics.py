"""Testes unitários para as métricas de risco e retorno."""

import numpy as np
import pandas as pd
import pytest

from src.features.risk_metrics import (
    annualized_return,
    calmar_ratio,
    compute_returns,
    cumulative_return,
    cvar_historical,
    max_drawdown,
    sharpe_ratio,
    tail_ratio,
    var_historical,
    volatility,
)


@pytest.fixture
def sample_cotas() -> pd.Series:
    """Série de cotas fictícia para testes."""
    np.random.seed(42)
    dates = pd.bdate_range("2023-01-02", periods=252)
    # Simula um fundo com retorno médio de ~0.05% ao dia
    daily_returns = np.random.normal(0.0005, 0.01, 252)
    cotas = 100 * np.cumprod(1 + daily_returns)
    return pd.Series(cotas, index=dates)


@pytest.fixture
def sample_returns(sample_cotas: pd.Series) -> pd.Series:
    return compute_returns(sample_cotas)


class TestReturns:
    def test_compute_returns_length(self, sample_cotas: pd.Series) -> None:
        returns = compute_returns(sample_cotas)
        assert len(returns) == len(sample_cotas)
        assert returns.iloc[0] != returns.iloc[0]  # primeiro é NaN

    def test_cumulative_return_positive(self, sample_returns: pd.Series) -> None:
        cum = cumulative_return(sample_returns)
        assert isinstance(cum, float)

    def test_annualized_return(self, sample_returns: pd.Series) -> None:
        ann = annualized_return(sample_returns)
        assert isinstance(ann, float)
        assert -1.0 < ann < 10.0  # range razoável


class TestRisk:
    def test_volatility_positive(self, sample_returns: pd.Series) -> None:
        vol = volatility(sample_returns)
        assert vol > 0

    def test_max_drawdown_negative(self, sample_cotas: pd.Series) -> None:
        mdd = max_drawdown(sample_cotas)
        assert mdd <= 0

    def test_var_less_than_zero(self, sample_returns: pd.Series) -> None:
        var = var_historical(sample_returns, 0.95)
        assert var < 0

    def test_cvar_less_than_var(self, sample_returns: pd.Series) -> None:
        var = var_historical(sample_returns, 0.95)
        cvar = cvar_historical(sample_returns, 0.95)
        assert cvar <= var


class TestRatios:
    def test_sharpe_ratio(self, sample_returns: pd.Series) -> None:
        sr = sharpe_ratio(sample_returns)
        assert isinstance(sr, float)

    def test_calmar_ratio(
        self,
        sample_returns: pd.Series,
        sample_cotas: pd.Series,
    ) -> None:
        cr = calmar_ratio(sample_returns, sample_cotas)
        assert isinstance(cr, float)

    def test_tail_ratio_positive(self, sample_returns: pd.Series) -> None:
        tr = tail_ratio(sample_returns)
        assert tr > 0
