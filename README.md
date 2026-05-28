# Fintech MLOps — Pipeline de Predição de Churn

[![CI/CD](https://github.com/jvbelletati/fintech-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/jvbelletati/fintech-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Pipeline de MLOps de ponta a ponta para prever evasão (churn) de clientes em uma fintech fictícia, com foco em **governança, automação e resiliência**.

> ⚠️ Projeto em construção (portfólio). Cada fase é um commit semântico — veja o histórico do Git para acompanhar a evolução.

## Sobre o projeto

A "FIAP Fintech" validou um MVP de modelo de churn e quer industrializá-lo. A diretoria impôs três requisitos:

1. **Governança** — o modelo não pode discriminar por gênero ou localidade.
2. **Performance** — a API precisa responder rápido (consumida pelo app do banco).
3. **Excelência operacional** — o sistema precisa detectar drift e permitir retreino automático.

## Arquitetura (visão geral)

```
[CSV bruto] --DVC--> [Pré-processamento] --> [Treino + MLflow tracking]
                                                |
                                                v
                            [Avaliação + Fairlearn gate] --falha--> bloqueia
                                                |
                                                v sucesso
                                  [MLflow Registry (Staging)]
                                                |
                                                v
                             [Docker + FastAPI /predict]
                                                |
                                                v
                       [Logs estruturados --> Drift detection (KS test)]
                                                |
                                                v alerta
                                  [Retreino automático via CI]
```

## Fases do projeto

| Fase | Conteúdo | Status |
|------|----------|--------|
| 1 | Estruturação do código + DVC | em construção |
| 2 | Pipeline de treino + MLflow | pendente |
| 3 | Fairness + Model Card | pendente |
| 4 | CI/CD com GitHub Actions | pendente |
| 5 | Docker + FastAPI | pendente |
| 6 | Monitoramento + drift | pendente |

## Stack

- **Linguagem**: Python 3.11
- **ML**: scikit-learn, pandas, numpy
- **Tracking/Registry**: MLflow
- **Versionamento de dados**: DVC
- **Fairness**: Fairlearn
- **API**: FastAPI + Uvicorn
- **Containerização**: Docker
- **CI/CD**: GitHub Actions
- **Drift**: Evidently + Kolmogorov-Smirnov (scipy)

## Como rodar (placeholder — atualizado em cada fase)

```bash
# Clonar o repo
git clone <url>
cd Fintech_MLOps

# Criar ambiente virtual e instalar dependências
python -m venv venv
source venv/bin/activate  # Linux/Mac
# .\venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Baixar os dados (DVC)
dvc pull

# Rodar treino
python -m src.models.train
```

## Estrutura de diretórios

```
Fintech_MLOps/
├── data/
│   ├── raw/              # dados originais (DVC)
│   └── processed/        # dados após pré-processamento
├── src/
│   ├── data/             # ingestão e limpeza
│   ├── features/         # engenharia de features
│   ├── models/           # treino, avaliação, predição
│   ├── monitoring/       # drift detection
│   └── api/              # FastAPI
├── tests/                # testes unitários (pytest)
├── notebooks/            # exploração inicial
├── models/               # artefatos (MLflow)
├── reports/              # model cards, gráficos de fairness
└── .github/workflows/    # CI/CD
```

## Autor

João Belletati — Projeto de portfólio.
