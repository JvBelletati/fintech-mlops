"""Gerador de Model Card em Markdown.

Model Cards são documentos padronizados (Mitchell et al., Google 2019) que
acompanham modelos descrevendo: propósito, dados de treino, métricas globais e
por grupo, limitações conhecidas, considerações éticas.

Geramos em Markdown porque:
- Renderiza nativamente no GitHub.
- É legível como texto puro também (auditabilidade).
- É fácil de versionar (diff legível no Git).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _format_metric(name: str, value: float) -> str:
    return f"| {name} | {value:.4f} |"


def _format_fairness_section(attribute: str, audit: dict[str, Any]) -> str:
    """Formata uma sub-seção de fairness para um atributo específico."""
    lines: list[str] = []
    lines.append(f"### Atributo: `{attribute}`")
    lines.append("")
    lines.append(f"- Grupos: {audit['groups']}")
    lines.append(f"- Demographic Parity Difference: **{audit['demographic_parity_difference']:.4f}**")
    lines.append(f"- Equalized Odds Difference: **{audit['equalized_odds_difference']:.4f}**")
    lines.append(f"- FPR disparity: **{audit['false_positive_rate_disparity']:.4f}**")
    lines.append(f"- FNR disparity: **{audit['false_negative_rate_disparity']:.4f}**")
    lines.append("")
    lines.append("**Métricas por grupo:**")
    lines.append("")
    lines.append("| Grupo | Accuracy | Precision | Recall | Selection rate | FPR | FNR |")
    lines.append("|---|---|---|---|---|---|---|")
    by_group = audit["by_group"]
    groups = list(by_group["accuracy"].keys())
    for g in groups:
        lines.append(
            f"| {g} | {by_group['accuracy'][g]:.4f} | {by_group['precision'][g]:.4f} | "
            f"{by_group['recall'][g]:.4f} | {by_group['selection_rate'][g]:.4f} | "
            f"{by_group['false_positive_rate'][g]:.4f} | {by_group['false_negative_rate'][g]:.4f} |"
        )
    return "\n".join(lines)


def generate_model_card(
    model_name: str,
    model_type: str,
    model_params: dict[str, Any],
    metrics: dict[str, float],
    fairness_results: dict[str, dict[str, Any]],
    gate_result: dict[str, Any],
    train_size: int,
    test_size: int,
    output_path: Path,
    target_col: str,
    sensitive_attributes: list[str],
) -> Path:
    """Gera o Model Card e salva como Markdown.

    Returns:
        Path do arquivo gerado.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    md: list[str] = []
    md.append(f"# Model Card — {model_name}")
    md.append("")
    md.append(f"*Gerado automaticamente em {now}*")
    md.append("")

    # ----- Visão geral -----
    md.append("## 1. Visão geral")
    md.append("")
    md.append(f"- **Modelo**: `{model_type}`")
    md.append(f"- **Tarefa**: Classificação binária — predição de churn (`{target_col}`)")
    md.append(f"- **Pipeline**: ColumnTransformer (StandardScaler + OneHotEncoder) + `{model_type}`")
    md.append(f"- **Status do gate de governança**: {gate_result['summary']}")
    md.append("")

    # ----- Uso pretendido -----
    md.append("## 2. Uso pretendido")
    md.append("")
    md.append(
        "Modelo desenhado para prever a probabilidade de **evasão (churn)** de "
        "clientes da FIAP Fintech, permitindo que a equipe de retenção atue "
        "preventivamente. Consumido via API REST (`/predict`) pelo app do banco."
    )
    md.append("")
    md.append("**Usos fora do escopo (não recomendado):**")
    md.append("")
    md.append(
        "- Concessão ou negação de crédito.\n"
        "- Cálculo de preço de produtos (precificação dinâmica baseada em churn pode "
        "ser interpretada como discriminação).\n"
        "- Decisões automatizadas sem revisão humana em casos de alto valor."
    )
    md.append("")

    # ----- Dados de treino -----
    md.append("## 3. Dados de treino")
    md.append("")
    md.append(f"- **Fonte**: `data/raw/dados_clientes.csv` (versionado via DVC)")
    md.append(f"- **Tamanho de treino**: {train_size:,} amostras")
    md.append(f"- **Tamanho de teste**: {test_size:,} amostras")
    md.append("- **Split**: 80/20 estratificado por target")
    md.append("")
    md.append("**Atributos sensíveis (NÃO usados no treino, apenas para auditoria):**")
    md.append("")
    for s in sensitive_attributes:
        md.append(f"- `{s}`")
    md.append("")

    # ----- Hyperparâmetros -----
    md.append("## 4. Hyperparâmetros")
    md.append("")
    md.append("| Parâmetro | Valor |")
    md.append("|---|---|")
    for k, v in model_params.items():
        md.append(f"| {k} | `{v}` |")
    md.append("")

    # ----- Métricas globais -----
    md.append("## 5. Métricas globais (conjunto de teste)")
    md.append("")
    md.append("| Métrica | Valor |")
    md.append("|---|---|")
    for k, v in metrics.items():
        md.append(_format_metric(k, v))
    md.append("")

    # ----- Análise de fairness -----
    md.append("## 6. Análise de equidade (Fairlearn)")
    md.append("")
    md.append(
        "Embora os atributos sensíveis **não entrem no modelo**, eles podem ser "
        "aprendidos indiretamente via proxies (renda, CEP, padrão de uso). Por isso "
        "auditamos o desempenho do modelo desagregado por grupo:"
    )
    md.append("")
    for attr, audit in fairness_results.items():
        md.append(_format_fairness_section(attr, audit))
        md.append("")

    # ----- Resultado do gate -----
    md.append("## 7. Resultado do gate de governança")
    md.append("")
    md.append("| Check | Valor | Threshold | Passou? |")
    md.append("|---|---|---|---|")
    for c in gate_result["checks"]:
        status = "✅" if c["passed"] else "❌"
        md.append(f"| `{c['name']}` | {c['value']:.4f} | {c['threshold']:.4f} | {status} |")
    md.append("")
    md.append(f"**Veredicto**: {gate_result['summary']}")
    md.append("")

    # ----- Limitações -----
    md.append("## 8. Limitações conhecidas")
    md.append("")
    md.append(
        "- **Dataset educacional**: target balanceado em ~53% (churn real costuma ser "
        "10-20%). Métricas podem não se sustentar em produção.\n"
        "- **Distribuição geográfica**: dados majoritariamente do Brasil. Não generaliza "
        "para outros países.\n"
        "- **Drift**: o perfil financeiro dos clientes muda ao longo do tempo. Monitoramento "
        "contínuo de drift é obrigatório (ver Fase 6).\n"
        "- **Discriminação indireta**: remover `Sexo`, `UF`, etc. do treino não elimina "
        "totalmente o viés — features como `RendaMensal` correlacionam com atributos "
        "demográficos. A auditoria desta Model Card mede esse risco residual."
    )
    md.append("")

    # ----- Considerações éticas -----
    md.append("## 9. Considerações éticas")
    md.append("")
    md.append(
        "- A predição NUNCA deve ser comunicada ao cliente de forma direta (\"você vai "
        "cancelar a conta\") — apenas usada internamente pela equipe de retenção.\n"
        "- Ofertas de retenção devem ser **proporcionais** ao risco e disponíveis a "
        "todos os grupos demográficos.\n"
        "- A presença deste Model Card no repositório é parte do compromisso de "
        "**transparência algorítmica** da FIAP Fintech."
    )
    md.append("")

    md.append("---")
    md.append("")
    md.append(
        "*Este Model Card segue o padrão proposto por Mitchell et al. (2019). "
        "Para revisão ou questões, abrir issue no repositório.*"
    )

    content = "\n".join(md)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path
