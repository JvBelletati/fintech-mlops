"""Gerador de Model Card em Markdown.

Model Cards sao documentos padronizados (Mitchell et al., Google 2019) que
acompanham modelos descrevendo: proposito, dados de treino, metricas globais
e por grupo, limitacoes conhecidas, consideracoes eticas.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _format_metric(name: str, value: float) -> str:
    return f"| {name} | {value:.4f} |"


def _format_fairness_section(attribute: str, audit: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"### Atributo: `{attribute}`")
    lines.append("")
    lines.append(f"- Grupos: {audit['groups']}")
    lines.append(f"- Demographic Parity Difference: **{audit['demographic_parity_difference']:.4f}**")
    lines.append(f"- Equalized Odds Difference: **{audit['equalized_odds_difference']:.4f}**")
    lines.append(f"- FPR disparity: **{audit['false_positive_rate_disparity']:.4f}**")
    lines.append(f"- FNR disparity: **{audit['false_negative_rate_disparity']:.4f}**")
    lines.append("")
    lines.append("**Metricas por grupo:**")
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
    """Gera o Model Card e salva como Markdown."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    md: list[str] = []
    md.append(f"# Model Card - {model_name}")
    md.append("")
    md.append(f"*Gerado automaticamente em {now}*")
    md.append("")

    md.append("## 1. Visao geral")
    md.append("")
    md.append(f"- **Modelo**: `{model_type}`")
    md.append(f"- **Tarefa**: Classificacao binaria - predicao de churn (`{target_col}`)")
    md.append(f"- **Pipeline**: ColumnTransformer (StandardScaler + OneHotEncoder) + `{model_type}`")
    md.append(f"- **Status do gate de governanca**: {gate_result['summary']}")
    md.append("")

    md.append("## 2. Uso pretendido")
    md.append("")
    md.append(
        "Modelo desenhado para prever a probabilidade de **evasao (churn)** de "
        "clientes da FIAP Fintech, permitindo que a equipe de retencao atue "
        "preventivamente. Consumido via API REST (`/predict`) pelo app do banco."
    )
    md.append("")
    md.append("**Usos fora do escopo (nao recomendado):**")
    md.append("")
    md.append("- Concessao ou negacao de credito.")
    md.append("- Calculo de preco de produtos (precificacao dinamica baseada em churn pode ser interpretada como discriminacao).")
    md.append("- Decisoes automatizadas sem revisao humana em casos de alto valor.")
    md.append("")

    md.append("## 3. Dados de treino")
    md.append("")
    md.append("- **Fonte**: `data/raw/dados_clientes.csv` (versionado via DVC)")
    md.append(f"- **Tamanho de treino**: {train_size:,} amostras")
    md.append(f"- **Tamanho de teste**: {test_size:,} amostras")
    md.append("- **Split**: 80/20 estratificado por target")
    md.append("")
    md.append("**Atributos sensiveis (NAO usados no treino, apenas para auditoria):**")
    md.append("")
    for s in sensitive_attributes:
        md.append(f"- `{s}`")
    md.append("")

    md.append("## 4. Hyperparametros")
    md.append("")
    md.append("| Parametro | Valor |")
    md.append("|---|---|")
    for k, v in model_params.items():
        md.append(f"| {k} | `{v}` |")
    md.append("")

    md.append("## 5. Metricas globais (conjunto de teste)")
    md.append("")
    md.append("| Metrica | Valor |")
    md.append("|---|---|")
    for k, v in metrics.items():
        md.append(_format_metric(k, v))
    md.append("")

    md.append("## 6. Analise de equidade (Fairlearn)")
    md.append("")
    md.append(
        "Embora os atributos sensiveis **nao entrem no modelo**, eles podem ser "
        "aprendidos indiretamente via proxies (renda, CEP, padrao de uso). Por isso "
        "auditamos o desempenho do modelo desagregado por grupo:"
    )
    md.append("")
    for attr, audit in fairness_results.items():
        md.append(_format_fairness_section(attr, audit))
        md.append("")

    md.append("## 7. Resultado do gate de governanca")
    md.append("")
    md.append("| Check | Valor | Threshold | Passou? |")
    md.append("|---|---|---|---|")
    for c in gate_result["checks"]:
        status = "[OK]" if c["passed"] else "[FALHOU]"
        md.append(f"| `{c['name']}` | {c['value']:.4f} | {c['threshold']:.4f} | {status} |")
    md.append("")
    md.append(f"**Veredicto**: {gate_result['summary']}")
    md.append("")

    md.append("## 8. Limitacoes conhecidas")
    md.append("")
    md.append(
        "- **Dataset educacional**: target balanceado em ~53% (churn real costuma ser 10-20%). "
        "Metricas podem nao se sustentar em producao."
    )
    md.append(
        "- **Distribuicao geografica**: dados majoritariamente do Brasil. Nao generaliza "
        "para outros paises."
    )
    md.append(
        "- **Drift**: o perfil financeiro dos clientes muda ao longo do tempo. Monitoramento "
        "continuo de drift e obrigatorio (ver Fase 6)."
    )
    md.append(
        "- **Discriminacao indireta**: remover `Sexo`, `UF`, etc. do treino nao elimina "
        "totalmente o vies. A auditoria desta Model Card mede esse risco residual."
    )
    md.append("")

    md.append("## 9. Consideracoes eticas")
    md.append("")
    md.append(
        "- A predicao NUNCA deve ser comunicada ao cliente de forma direta (\"voce vai cancelar a conta\") "
        "- apenas usada internamente pela equipe de retencao."
    )
    md.append(
        "- Ofertas de retencao devem ser **proporcionais** ao risco e disponiveis a todos os grupos demograficos."
    )
    md.append(
        "- A presenca deste Model Card no repositorio e parte do compromisso de **transparencia algoritmica** da FIAP Fintech."
    )
    md.append("")

    md.append("---")
    md.append("")
    md.append("*Este Model Card segue o padrao proposto por Mitchell et al. (2019).*")

    content = "\n".join(md) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path
