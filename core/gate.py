"""Quality gate déclaratif : compare le rapport de l'Agent QA aux seuils de config/quality_gate.yaml.

Décision « promote » seulement si TOUS les critères sont respectés. Même dans ce cas,
l'approbation humaine reste requise avant la production (règle de sécurité du sujet).
"""
from __future__ import annotations

from pathlib import Path

import yaml

from core.contract import PRIMARY_METRIC, AgentError, GateSection, PipelineState, make_decision
from core.qa import relative_gain

DEFAULT_CONFIG = "config/quality_gate.yaml"
AGENT = "gate"


def load_gate_config(path: str = DEFAULT_CONFIG) -> dict:
    p = Path(path)
    if not p.exists():
        raise AgentError(f"Configuration du quality gate introuvable : {path}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def evaluate_gate(qa: dict, cfg: dict, task_type: str) -> GateSection:
    section = cfg.get("classification" if task_type != "regression" else "regression")
    if not section:
        raise AgentError(f"Pas de seuils pour le type de tâche {task_type!r} dans la configuration.")
    metric, higher = PRIMARY_METRIC[task_type]
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    def record(name: str, ok: bool, text: str) -> None:
        checks[name] = bool(ok)
        reasons.append(("OK : " if ok else "ÉCHEC : ") + text)

    # 1. Doit battre un modèle trivial
    model_v, dummy_v = qa["metrics"][metric], qa["dummy_metrics"][metric]
    gain = relative_gain(model_v, dummy_v, higher)
    need = section["min_gain_over_dummy"]
    record("beats_dummy", gain >= need,
           f"{metric} du modèle {model_v:.4f} contre {dummy_v:.4f} pour le modèle trivial : "
           f"gain relatif {gain:.1%} (minimum {need:.0%})")

    # 2. Ne doit pas régresser par rapport à la production
    status = qa.get("production_status", "none")
    if status == "none":
        record("no_regression_vs_production", True, "aucun modèle en production : comparaison sans objet")
    elif status != "compared":
        record("no_regression_vs_production", False,
               f"modèle en production non comparable ({status}) : vérification humaine requise")
    else:
        prod_v = qa["production_metrics"][metric]
        loss = -relative_gain(model_v, prod_v, higher)
        limit = section["max_regression_vs_production"]
        record("no_regression_vs_production", loss <= limit,
               f"{metric} du modèle {model_v:.4f} contre {prod_v:.4f} en production : "
               f"perte relative {loss:.1%} (maximum {limit:.0%})")

    # 3. Robustesse au bruit
    rob = qa.get("robustness")
    if rob is None:
        record("robust_to_noise", True, "aucune variable numérique : robustesse sans objet")
    else:
        limit = section["max_metric_drop_under_noise"]
        extra = ""
        if rob.get("multiplicative_features"):
            extra = (f" ; bruit multiplicatif pour {rob['multiplicative_features']}"
                     f" (protocole initial tout additif : {rob['relative_drop_additive']:.1%})")
        record("robust_to_noise", rob["relative_drop"] <= limit,
               f"perte relative sous bruit {rob['relative_drop']:.1%} (maximum {limit:.0%}){extra}")

    # 4. Cohérence train/test
    drift = qa["drift"]
    limit = section["max_drifted_share"]
    record("no_drift", drift["share_drifted"] <= limit,
           f"{drift['n_drifted']}/{drift['n_features_tested']} variables dont la distribution diffère "
           f"({drift['share_drifted']:.0%}, maximum {limit:.0%})")

    # 5. Équité (seulement si des colonnes sensibles sont déclarées)
    fair = qa.get("fairness")
    fcfg = section.get("fairness", {})
    if fair is None:
        record("fairness", True, "aucune colonne sensible déclarée : équité non évaluée")
    elif not fair:
        record("fairness", False, "colonnes sensibles déclarées mais inexploitables : vérification humaine requise")
    elif task_type == "binary":
        parts, ok = [], True
        if "max_demographic_parity_excess" in fcfg:
            # Critère révisé : le modèle ne doit pas AGGRAVER l'écart déjà présent dans les données
            if "max_demographic_parity_excess" not in fair:
                ok = False
                parts.append("rapport QA sans écart des données : relancer l'Agent QA")
            else:
                suffix = ".demographic_parity_excess"
                per_feature = {k[: -len(suffix)]: v for k, v in fair.items() if k.endswith(suffix)}
                worst = max(per_feature, key=per_feature.get) if per_feature else None
                excess, limit_x = fair["max_demographic_parity_excess"], fcfg["max_demographic_parity_excess"]
                ok &= excess <= limit_x
                if worst is not None:
                    parts.append(
                        f"parité démographique {fair[worst + '.demographic_parity_difference']:.3f} pour "
                        f"« {worst} » (écart des données {fair[worst + '.base_rate_gap']:.3f}, excès du "
                        f"modèle {excess:+.3f}, maximum {limit_x:.2f})")
                else:
                    parts.append(f"excès de parité démographique {excess:+.3f} (maximum {limit_x:.2f})")
        elif "max_demographic_parity_difference" in fcfg and "max_demographic_parity_difference" in fair:
            good = fair["max_demographic_parity_difference"] <= fcfg["max_demographic_parity_difference"]
            ok &= good  # ancien critère absolu, conservé pour les anciennes configurations
            parts.append(f"parité démographique {fair['max_demographic_parity_difference']:.3f} "
                         f"(maximum {fcfg['max_demographic_parity_difference']:.2f})")
        if "max_equalized_odds_difference" in fair and "max_equalized_odds_difference" in fcfg:
            good = fair["max_equalized_odds_difference"] <= fcfg["max_equalized_odds_difference"]
            ok &= good
            parts.append(f"chances égalisées {fair['max_equalized_odds_difference']:.3f} "
                         f"(maximum {fcfg['max_equalized_odds_difference']:.2f})")
        record("fairness", ok, "équité : " + " ; ".join(parts))
    else:
        limit = fcfg.get("max_relative_metric_gap", 0.25)
        value = fair.get("max_relative_metric_gap", 0.0)
        record("fairness", value <= limit,
               f"écart relatif de {metric} entre groupes {value:.1%} (maximum {limit:.0%})")

    decision = "promote" if all(checks.values()) else "reject"
    return {"decision": decision, "reasons": reasons, "checks": checks}


def run(state: PipelineState, config_path: str = DEFAULT_CONFIG) -> dict:
    """Interface identique à celle des agents : lit state['qa'], écrit state['gate']."""
    qa, data = state.get("qa"), state.get("data")
    if not qa or not data:
        raise AgentError("Sections « data » et « qa » absentes : exécutez d'abord l'Agent QA.")
    gate = evaluate_gate(qa, load_gate_config(config_path), data["task_type"])
    failed = [r for r in gate["reasons"] if r.startswith("ÉCHEC")]
    decision = make_decision(
        AGENT, "décision", gate["decision"],
        " | ".join(failed) if failed else "tous les critères sont respectés",
    )
    return {"gate": gate, "decisions": [decision]}