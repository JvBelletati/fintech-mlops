# Model Card — random_forest

*Gerado automaticamente em 2026-05-26 17:40 UTC*

## 1. Visão geral

- **Modelo**: `RandomForestClassifier`
- **Tarefa**: Classificação binária — predição de churn (`Churn`)
- **Pipeline**: ColumnTransformer (StandardScaler + OneHotEncoder) + `RandomForestClassifier`
- **Status do gate de governança**: ✅ Modelo APROVADO em todos os checks de governança.

## 2. Uso pretendido

Modelo desenhado para prever a probabilidade de **evasão (churn)** de clientes da FIAP Fintech, permitindo que a equipe de retenção atue preventivamente. Consumido via API REST (`/predict`) pelo app do banco.

**Usos fora do escopo (não recomendado):**

- Concessão ou negação de crédito.
- Cálculo de preço de produtos (precificação dinâmica baseada em churn pode ser interpretada como discriminação).
- Decisões automatizadas sem revisão humana em casos de alto valor.

## 3. Dados de treino

- **Fonte**: `data/raw/dados_clientes.csv` (versionado via DVC)
- **Tamanho de treino**: 7,969 amostras
- **Tamanho de teste**: 1,993 amostras
- **Split**: 80/20 estratificado por target

**Atributos sensíveis (NÃO usados no treino, apenas para auditoria):**

- `Sexo`
- `Cidade`
- `UF`
- `UFCompleto`
- `Pais`
- `PaisCompleto`

## 4. Hyperparâmetros

| Parâmetro | Valor |
|---|---|
| n_estimators | `200` |
| max_depth | `10` |
| min_samples_split | `10` |
| class_weight | `balanced` |
| n_jobs | `-1` |

## 5. Métricas globais (conjunto de teste)

| Métrica | Valor |
|---|---|
| accuracy | 0.9604 |
| precision | 0.9911 |
| recall | 0.9345 |
| f1 | 0.9620 |
| roc_auc | 0.9615 |

## 6. Análise de equidade (Fairlearn)

Embora os atributos sensíveis **não entrem no modelo**, eles podem ser aprendidos indiretamente via proxies (renda, CEP, padrão de uso). Por isso auditamos o desempenho do modelo desagregado por grupo:

### Atributo: `Sexo`

- Grupos: {'Masculino': 1016, 'Feminino': 977}
- Demographic Parity Difference: **0.0003**
- Equalized Odds Difference: **0.0217**
- FPR disparity: **0.0065**
- FNR disparity: **0.0217**

**Métricas por grupo:**

| Grupo | Accuracy | Precision | Recall | Selection rate | FPR | FNR |
|---|---|---|---|---|---|---|
| Feminino | 0.9652 | 0.9879 | 0.9457 | 0.5056 | 0.0130 | 0.0543 |
| Masculino | 0.9557 | 0.9942 | 0.9241 | 0.5059 | 0.0065 | 0.0759 |

### Atributo: `UF`

- Grupos: {'SP': 601, 'RJ': 194, 'MG': 192, 'PR': 134, 'PE': 111, 'GO': 92, 'BA': 78, 'SC': 69, 'RS': 68, 'ES': 63, 'DF': 62, 'CE': 57, 'PA': 42, 'MS': 33, 'RN': 31}
- Demographic Parity Difference: **0.1502**
- Equalized Odds Difference: **0.0938**
- FPR disparity: **0.0800**
- FNR disparity: **0.0938**

**Métricas por grupo:**

| Grupo | Accuracy | Precision | Recall | Selection rate | FPR | FNR |
|---|---|---|---|---|---|---|
| BA | 0.9615 | 0.9487 | 0.9737 | 0.5000 | 0.0500 | 0.0263 |
| CE | 0.9123 | 0.9355 | 0.9062 | 0.5439 | 0.0800 | 0.0938 |
| DF | 0.9516 | 1.0000 | 0.9091 | 0.4839 | 0.0000 | 0.0909 |
| ES | 0.9683 | 0.9655 | 0.9655 | 0.4603 | 0.0294 | 0.0345 |
| GO | 0.9565 | 0.9773 | 0.9348 | 0.4783 | 0.0217 | 0.0652 |
| MG | 0.9479 | 0.9891 | 0.9100 | 0.4792 | 0.0109 | 0.0900 |
| MS | 1.0000 | 1.0000 | 1.0000 | 0.6061 | 0.0000 | 0.0000 |
| PA | 1.0000 | 1.0000 | 1.0000 | 0.5952 | 0.0000 | 0.0000 |
| PE | 0.9730 | 1.0000 | 0.9464 | 0.4775 | 0.0000 | 0.0536 |
| PR | 0.9552 | 1.0000 | 0.9200 | 0.5149 | 0.0000 | 0.0800 |
| RJ | 0.9794 | 1.0000 | 0.9619 | 0.5206 | 0.0000 | 0.0381 |
| RN | 1.0000 | 1.0000 | 1.0000 | 0.5806 | 0.0000 | 0.0000 |
| RS | 0.9559 | 1.0000 | 0.9118 | 0.4559 | 0.0000 | 0.0882 |
| SC | 0.9420 | 0.9730 | 0.9231 | 0.5362 | 0.0333 | 0.0769 |
| SP | 0.9634 | 0.9969 | 0.9381 | 0.5308 | 0.0038 | 0.0619 |

## 7. Resultado do gate de governança

| Check | Valor | Threshold | Passou? |
|---|---|---|---|
| `performance.roc_auc` | 0.9615 | 0.7000 | ✅ |
| `fairness.Sexo.demographic_parity_difference` | 0.0003 | 0.2000 | ✅ |
| `fairness.Sexo.equalized_odds_difference` | 0.0217 | 0.1000 | ✅ |
| `fairness.Sexo.false_negative_rate_disparity` | 0.0217 | 0.1000 | ✅ |
| `fairness.UF.demographic_parity_difference` | 0.1502 | 0.2000 | ✅ |
| `fairness.UF.equalized_odds_difference` | 0.0938 | 0.1000 | ✅ |
| `fairness.UF.false_negative_rate_disparity` | 0.0938 | 0.1000 | ✅ |

**Veredicto**: ✅ Modelo APROVADO em todos os checks de governança.

## 8. Limitações conhecidas

- **Dataset educacional**: target balanceado em ~53% (churn real costuma ser 10-20%). Métricas podem não se sustentar em produção.
- **Distribuição geográfica**: dados majoritariamente do Brasil. Não generaliza para outros países.
- **Drift**: o perfil financeiro dos clientes muda ao longo do tempo. Monitoramento contínuo de drift é obrigatório (ver Fase 6).
- **Discriminação indireta**: remover `Sexo`, `UF`, etc. do treino não elimina totalmente o viés — features como `RendaMensal` correlacionam com atributos demográficos. A auditoria desta Model Card mede esse risco residual.

## 9. Considerações éticas

- A predição NUNCA deve ser comunicada ao cliente de forma direta ("você vai cancelar a conta") — apenas usada internamente pela equipe de retenção.
- Ofertas de retenção devem ser **proporcionais** ao risco e disponíveis a todos os grupos demográficos.
- A presença deste Model Card no repositório é parte do compromisso de **transparência algorítmica** da FIAP Fintech.

---

*Este Model Card segue o padrão proposto por Mitchell et al. (2019). Para revisão ou questões, abrir issue no repositório.*