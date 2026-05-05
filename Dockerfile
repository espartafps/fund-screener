FROM python:3.11-slim

WORKDIR /app

# Dependências de sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependências Python
COPY pyproject.toml .
RUN pip install --no-cache-dir -e "."

# Copiar código
COPY . .

# Diretórios de dados
RUN mkdir -p data/raw data/processed data/features

EXPOSE 8000 8501

# Default: rodar a API
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
