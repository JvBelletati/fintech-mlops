# Fintech MLOps - Pipeline de Predicao de Churn

[![CI/CD](https://github.com/jvbelletati/fintech-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/jvbelletati/fintech-mlops/actions/workflows/ci.yml)
[![Drift Check](https://github.com/jvbelletati/fintech-mlops/actions/workflows/drift-check.yml/badge.svg)](https://github.com/jvbelletati/fintech-mlops/actions/workflows/drift-check.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-portfolio-orange)

Pipeline MLOps **end-to-end** para prever evasao (churn) de clientes de uma fintech ficticia, atendendo aos requisitos de **governanca, performance e excelencia operacional** impostos pela diretoria.

> **Projeto de portfolio.** Cada fase e um commit semantico no historico do Git, mostrando a evolucao do sistema.

---

## Visao Geral

A FIAP Fintech validou um MVP de modelo de churn e quer industrializa-lo. A diretoria impos tres requisitos:

1. **Governanca** - o modelo nao pode discriminar por genero ou localidade.
2. **Performance** - a API precisa responder rapido (consumida pelo app do banco).
3. **Excelencia operacional** - o sistema precisa detectar drift e permitir retreino automatico.

Este projeto entrega um sistema completo que cobre desde a estruturacao do codigo ate o monitoramento em producao, integrando 6 fases em um fluxo coeso.

## Arquitetura

```
                                       params.yaml
                                            |
                                            v
[CSV bruto] --DVC--> [Preprocess] --> [Pipeline sklearn]
                          |               |
                          |               v
                          |          [Treino + MLflow tracking]
                          |               |
                          |               v
                          |    [Audit Fairlearn -> Gate de governanca]
                          |       |                   |
                          |       v sucesso           v falha
                          |    [MLflow Registry        [BLOQUEIO]
                          |     alias 'staging']
                          |       |
                          |       v
                          |    [API FastAPI + Docker]
                          |       |
                          |       v POST /predict
                          |    [BackgroundTask: logs/predictions.jsonl]
                          |       |
                          v       v
                   [train.csv]  [predictions.jsonl]
                          |       |
                          +---+---+
                              |
                              v
                  [KS + chi2 (scipy)]
                              |
                              v drift detectado
                  [Flag + Webhook + dispatch CI/CD]
                              |
                              v
                       [Retreino automatico]
```

## Stack

| Camada | Ferramenta |
|---|---|
| Linguagem | Python 3.11 |
| ML | scikit-learn, pandas, numpy |
| Tracking + Registry | MLflow 2.16 |
| Versionamento de dados | DVC 3.58+ |
| Governanca / Fairness | Fairlearn 0.11 |
| API | FastAPI 0.115 + Uvicorn |
| Containerizacao | Docker (multi-stage) |
| CI/CD | GitHub Actions |
| Deteccao de drift | scipy (KS + chi2) + Evidently |
| Qualidade de codigo | ruff (lint) + pytest (43 testes) |

## Quick Start

### Pre-requisitos
- Python 3.11+
- Docker Desktop (para a Fase 5)
- Git

### Setup

```powershell
# Clonar
git clone https://github.com/jvbelletati/fintech-mlops.git
cd fintech-mlops

# Ambiente virtual
python -m venv venv
.\venv\Scripts\Activate.ps1     # Windows
source venv/bin/activate         # Linux/Mac

pip install -r requirements.txt
```

Veja [`SETUP.md`](SETUP.md) para instrucoes detalhadas (DVC, GitHub, troubleshooting).

### Pipeline em 3 comandos

```powershell
python -m src.data.preprocess     # Pre-processamento
python -m src.models.train        # Treino + fairness + gate + registry
uvicorn src.api.main:app --reload # API em http://localhost:8000/docs
```

### Validacao local antes de push

```powershell
python scripts/check.py
# Roda ruff + pytest (43 testes). Equivalente ao que o CI roda.
```

### Docker

```powershell
docker build -t fintech-churn-api:1.0 .
docker run --rm -p 8000:8000 -v ${PWD}/mlruns:/app/mlruns fintech-churn-api:1.0
```

### Simular drift

```powershell
# Subir API em outro terminal primeiro
python scripts/simulate_drift.py --n 200
python scripts/check_drift.py
# Veja reports/drift_report.json e reports/DRIFT_DETECTED.flag
```

## Fases do Projeto

| Fase | Conteudo | Status |
|------|----------|--------|
| 1 | Estruturacao do codigo + DVC | OK |
| 2 | Pipeline de treino + MLflow tracking | OK |
| 3 | Fairness (Fairlearn) + Model Card + gate | OK |
| 4 | CI/CD com GitHub Actions | OK |
| 5 | Docker + FastAPI | OK |
| 6 | Monitoramento + drift detection | OK |

## Como o projeto atende ao desafio

### Governanca
- Atributos sensiveis (`Sexo`, `UF`, etc.) **NAO entram no modelo** mas sao auditados pelo Fairlearn.
- Filtro `min_group_size=30` evita falsos positivos em alta cardinalidade (ex: UF com 27 estados).
- **Gate de bloqueio**: se Demographic Parity, Equalized Odds ou FNR disparity excederem o threshold, o modelo NAO e registrado no MLflow Registry.
- **Model Card** auto-gerado em Markdown documenta uso, limitacoes, metricas por grupo demografico (ver `reports/model_card_*.md`).

### Performance
- FastAPI com `lifespan`: modelo carregado uma vez no startup, nao em cada request.
- Pydantic valida input antes do codigo rodar (rejeita tipos errados com 422).
- Logging de predicoes via `BackgroundTask` (nao bloqueia a resposta).
- Docker multi-stage gera imagem de ~400MB (vs ~1.2GB monolitica).

### Excelencia operacional
- Detector de drift usa KS test (numericas) + chi-square (categoricas).
- Threshold de aceitacao no `params.yaml` parametriza tudo (seeds, hyperparams, gates).
- Workflow `drift-check.yml` roda diariamente; se drift, dispara `ci.yml` em cascata (retreino automatico).
- 43 testes unitarios cobrem preprocess, evaluate, gate, API e deteccao de drift.

## Estrutura

```
Fintech_MLOps/
├── data/
│   ├── raw/               # CSV original (versionado via DVC)
│   └── processed/         # train.csv, test.csv (gerado por preprocess)
├── src/
│   ├── data/              # Ingestao e limpeza
│   ├── features/          # ColumnTransformer (One-Hot + Scaler)
│   ├── models/            # Treino, avaliacao
│   ├── governance/        # Fairlearn audit + gate + Model Card
│   ├── api/               # FastAPI (main, schemas, model_loader)
│   ├── monitoring/        # PredictionLogger, drift, alert
│   └── utils/             # Config, logger
├── tests/                 # 43 testes unitarios
├── scripts/               # CLI: download_data, check, simulate_drift, check_drift, fix_mlruns_paths
├── reports/               # Model Cards, drift_report.json
├── .github/workflows/
│   ├── ci.yml             # lint + test + train + gate
│   └── drift-check.yml    # cron diario, dispara retreino se drift
├── Dockerfile             # multi-stage build, non-root, healthcheck
├── docker-entrypoint.sh   # normaliza paths do mlruns para o container
├── params.yaml            # Configuracao central
├── pyproject.toml         # Ruff + pytest configs
├── requirements.txt       # Dependencias com versoes fixas
└── README.md              # Voce esta aqui
```

## Resultados

### Modelos treinados (validacao test set)

| Modelo | AUC | F1 | Gate de governanca |
|--------|------|------|---------------------|
| LogisticRegression | 0.9607 | 0.9620 | APROVADO |
| RandomForestClassifier | 0.9615 | 0.9620 | APROVADO |

> Dataset educacional com target balanceado em ~53%. Em producao real, churn costuma ser 10-20% e exigiria oversampling/undersampling.

### Auditoria de fairness

| Atributo | DPD | EOD | FNR disp | Veredicto |
|----------|------|------|----------|-----------|
| Sexo | 0.0003 | 0.0217 | 0.0217 | Justo |
| UF (15 estados >=30 amostras) | 0.1502 | 0.0938 | 0.0938 | Variacao geografica esperada |

## Licao tecnica: portabilidade do MLflow

O backend `file://` do MLflow grava paths absolutos do host onde foi criado. Isso quebra portabilidade quando o `mlruns/` e montado num container Linux. Solucao implementada: `scripts/fix_mlruns_paths.py` normaliza os paths via entrypoint do Docker.

Em producao real, a recomendacao e usar MLflow tracking server com backend Postgres e artifact store em S3 - paths viram URIs (`s3://...`) que funcionam em qualquer lugar.

## Roadmap (proximos passos)

- [ ] MLflow tracking server (Postgres + S3)
- [ ] Mitigacao de bias com Fairlearn (`ExponentiatedGradient`)
- [ ] Hyperparameter tuning com Optuna
- [ ] Deploy em Kubernetes com Helm chart
- [ ] Observability com OpenTelemetry + Grafana
- [ ] Streaming de drift via Kafka + Faust

## Autor

**Joao Belletati** - [GitHub](https://github.com/jvbelletati) - Projeto de portfolio MLOps.

## Licenca

[MIT](LICENSE) - sinta-se livre para usar como referencia ou base de outros projetos.
