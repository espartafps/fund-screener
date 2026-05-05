# 🏦 Fund Screener — Análise Inteligente de Fundos de Investimento Brasileiros

Sistema end-to-end de análise, clusterização e seleção de fundos de investimento utilizando dados públicos da CVM. Vai além das métricas tradicionais para revelar o **comportamento real** dos fundos — independente da classificação ANBIMA.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Em%20Desenvolvimento-yellow)

---

## 🎯 O Problema

Investidores e alocadores enfrentam um universo de **30.000+ fundos** no Brasil. A classificação ANBIMA é útil, mas:
- Fundos na mesma categoria podem ter comportamentos radicalmente diferentes
- Style drift (mudança silenciosa de estratégia) é comum e difícil de detectar
- Métricas tradicionais (rentabilidade 12M) não capturam o perfil de risco real

## 💡 A Solução

Um pipeline que:
1. **Coleta** dados diários da CVM (cotas, cadastro, composição de carteira)
2. **Calcula** métricas avançadas de risco-retorno
3. **Clusteriza** fundos por comportamento real (não por rótulo)
4. **Classifica** e ranqueia fundos dentro de cada cluster
5. **Serve** os resultados via API REST e dashboard interativo

## 🏗️ Arquitetura

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  CVM Portal  │────▶│  Data Lake    │────▶│  Feature     │
│  (dados raw) │     │  (Parquet)   │     │  Engineering │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                     ┌──────────────┐     ┌───────▼───────┐
                     │  Dashboard   │◀────│  Clustering   │
                     │  (Streamlit) │     │  + Scoring    │
                     └──────────────┘     └───────┬───────┘
                                                  │
                     ┌──────────────┐     ┌───────▼───────┐
                     │  Consumers   │◀────│  FastAPI      │
                     │  (apps)      │     │  (REST API)   │
                     └──────────────┘     └───────────────┘
```

## 📊 Métricas Calculadas

| Categoria | Métricas |
|-----------|----------|
| Retorno | Acumulado, anualizado, janelas móveis (1M, 3M, 6M, 12M, 24M) |
| Risco | Volatilidade, VaR (95/99%), CVaR, máximo drawdown, tempo de recovery |
| Risco-Retorno | Sharpe, Sortino, Calmar, Information Ratio, Omega Ratio |
| Comportamento | Autocorrelação, skewness, kurtosis, tail ratio |
| Benchmark | Alpha, Beta, Tracking Error, R² (vs CDI, Ibovespa, IMA-B) |

## 📁 Estrutura do Projeto

```
fund-screener/
├── src/
│   ├── data/              # Coleta e processamento de dados da CVM
│   │   ├── __init__.py
│   │   ├── cvm_collector.py    # Download dos dados brutos
│   │   ├── cvm_parser.py       # Parsing e limpeza
│   │   └── data_store.py       # Persistência em Parquet
│   ├── features/          # Feature engineering
│   │   ├── __init__.py
│   │   ├── returns.py          # Cálculo de retornos
│   │   ├── risk_metrics.py     # Métricas de risco
│   │   └── benchmarks.py       # Comparação com benchmarks
│   ├── models/            # Modelos de clusterização e scoring
│   │   ├── __init__.py
│   │   ├── clustering.py       # HDBSCAN + análise de clusters
│   │   └── scoring.py          # Sistema de pontuação/ranking
│   ├── api/               # API REST
│   │   ├── __init__.py
│   │   ├── main.py             # FastAPI app
│   │   ├── routes.py           # Endpoints
│   │   └── schemas.py          # Pydantic models
│   └── dashboard/         # Interface visual
│       ├── __init__.py
│       └── app.py              # Streamlit dashboard
├── tests/                 # Testes unitários e de integração
├── notebooks/             # Análises exploratórias
│   └── 01_exploratory_analysis.ipynb
├── configs/
│   └── settings.yaml      # Configurações do projeto
├── scripts/
│   └── run_pipeline.py    # Orquestração do pipeline
├── docs/                  # Documentação adicional
├── .github/workflows/
│   └── ci.yml             # CI/CD
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── Makefile
└── README.md
```

## 🚀 Quick Start

### Pré-requisitos
- Python 3.11+
- Docker (opcional, para deploy)

### Instalação

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/fund-screener.git
cd fund-screener

# Crie o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Instale as dependências
pip install -e ".[dev]"
```

### Execução

```bash
# 1. Coletar dados da CVM
make collect

# 2. Processar features
make features

# 3. Rodar clusterização
make cluster

# 4. Subir API
make api

# 5. Subir dashboard
make dashboard
```

Ou tudo de uma vez com Docker:

```bash
docker-compose up
```

## 🔗 Fontes de Dados

| Fonte | Descrição | URL |
|-------|-----------|-----|
| CVM - Informe Diário | Cotas, PL e captação diária | [dados.cvm.gov.br](https://dados.cvm.gov.br/dataset/fi-doc-inf_diario) |
| CVM - Cadastro | Dados cadastrais dos fundos | [dados.cvm.gov.br](https://dados.cvm.gov.br/dataset/fi-cad) |
| CVM - Composição de Carteira | Ativos em carteira | [dados.cvm.gov.br](https://dados.cvm.gov.br/dataset/fi-doc-cda) |
| BCB - SGS | CDI, Selic, IPCA | [bcb.gov.br](https://www3.bcb.gov.br/sgspub/) |
| B3 | Ibovespa, IMA-B | [b3.com.br](https://www.b3.com.br) |

## 📝 Roadmap

- [x] Estrutura do projeto
- [x] Coletor de dados da CVM
- [ ] Pipeline de feature engineering
- [ ] Modelo de clusterização (HDBSCAN)
- [ ] Sistema de scoring
- [ ] API REST (FastAPI)
- [ ] Dashboard interativo (Streamlit)
- [ ] Deploy com Docker
- [ ] Documentação completa
- [ ] Testes automatizados

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
