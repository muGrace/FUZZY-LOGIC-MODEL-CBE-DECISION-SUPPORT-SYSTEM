"""
track_rules.py
--------------------------------------------------
Tier 2 fuzzy rule base for recommending a track
within the pathway selected by Tier 1.

The rules use Mamdani minimum conjunction and include
High-High, High-Medium, and Medium-High combinations
to improve track recommendation coverage.
"""

from typing import Dict, List, Any


def _append_rule(
    activated_rules: List[Dict[str, Any]],
    rule_id: str,
    pathway: str,
    track: str,
    strength: float,
    reason: str,
) -> None:
    """Append a rule only when its firing strength is greater than zero."""
    if strength > 0:
        activated_rules.append({
            "id": rule_id,
            "pathway": pathway,
            "track": track,
            "strength": float(round(strength, 3)),
            "reason": reason,
        })


def evaluate_track_rules(
    fuzzy_profile: Dict[str, Dict[str, float]],
    recommended_pathway: str,
) -> List[Dict[str, Any]]:
    """Evaluate Tier 2 rules associated with the pathway selected by Tier 1."""

    activated_rules: List[Dict[str, Any]] = []

    if recommended_pathway == "STEM":
        investigative = fuzzy_profile["Investigative"]
        realistic = fuzzy_profile["Realistic"]
        conventional = fuzzy_profile["Conventional"]
        performance = fuzzy_profile["STEM_Performance"]

        _append_rule(activated_rules, "T1", "STEM", "Pure Sciences", min(investigative["High"], performance["High"]), "High Investigative interest AND High STEM performance")
        _append_rule(activated_rules, "T2", "STEM", "Pure Sciences", min(investigative["High"], performance["Medium"]), "High Investigative interest AND Medium STEM performance")
        _append_rule(activated_rules, "T3", "STEM", "Pure Sciences", min(investigative["Medium"], performance["High"]), "Medium Investigative interest AND High STEM performance")

        _append_rule(activated_rules, "T4", "STEM", "Engineering and Technology", min(realistic["High"], performance["High"]), "High Realistic interest AND High STEM performance")
        _append_rule(activated_rules, "T5", "STEM", "Engineering and Technology", min(realistic["High"], performance["Medium"]), "High Realistic interest AND Medium STEM performance")
        _append_rule(activated_rules, "T6", "STEM", "Engineering and Technology", min(realistic["Medium"], performance["High"]), "Medium Realistic interest AND High STEM performance")

        _append_rule(activated_rules, "T7", "STEM", "Applied Sciences", min(conventional["High"], performance["High"]), "High Conventional interest AND High STEM performance")
        _append_rule(activated_rules, "T8", "STEM", "Applied Sciences", min(conventional["High"], performance["Medium"]), "High Conventional interest AND Medium STEM performance")
        _append_rule(activated_rules, "T9", "STEM", "Applied Sciences", min(conventional["Medium"], performance["High"]), "Medium Conventional interest AND High STEM performance")

    elif recommended_pathway == "Social Sciences":
        enterprising = fuzzy_profile["Enterprising"]
        social = fuzzy_profile["Social"]
        conventional = fuzzy_profile["Conventional"]
        performance = fuzzy_profile["Social_Performance"]

        _append_rule(activated_rules, "T10", "Social Sciences", "Business Studies", min(enterprising["High"], performance["High"]), "High Enterprising interest AND High Social Sciences performance")
        _append_rule(activated_rules, "T11", "Social Sciences", "Business Studies", min(enterprising["High"], performance["Medium"]), "High Enterprising interest AND Medium Social Sciences performance")
        _append_rule(activated_rules, "T12", "Social Sciences", "Business Studies", min(enterprising["Medium"], performance["High"]), "Medium Enterprising interest AND High Social Sciences performance")

        _append_rule(activated_rules, "T13", "Social Sciences", "Humanities and Social Sciences", min(social["High"], performance["High"]), "High Social interest AND High Social Sciences performance")
        _append_rule(activated_rules, "T14", "Social Sciences", "Humanities and Social Sciences", min(social["High"], performance["Medium"]), "High Social interest AND Medium Social Sciences performance")
        _append_rule(activated_rules, "T15", "Social Sciences", "Humanities and Social Sciences", min(social["Medium"], performance["High"]), "Medium Social interest AND High Social Sciences performance")

        _append_rule(activated_rules, "T16", "Social Sciences", "Languages and Literature", min(conventional["High"], performance["High"]), "High Conventional interest AND High Social Sciences performance")
        _append_rule(activated_rules, "T17", "Social Sciences", "Languages and Literature", min(conventional["High"], performance["Medium"]), "High Conventional interest AND Medium Social Sciences performance")
        _append_rule(activated_rules, "T18", "Social Sciences", "Languages and Literature", min(conventional["Medium"], performance["High"]), "Medium Conventional interest AND High Social Sciences performance")

    elif recommended_pathway == "Arts & Sports Science":
        artistic = fuzzy_profile["Artistic"]
        realistic = fuzzy_profile["Realistic"]
        social = fuzzy_profile["Social"]
        performance = fuzzy_profile["Arts_Performance"]

        _append_rule(activated_rules, "T19", "Arts & Sports Science", "Performing and Creative Arts", min(artistic["High"], performance["High"]), "High Artistic interest AND High Arts and Sports performance")
        _append_rule(activated_rules, "T20", "Arts & Sports Science", "Performing and Creative Arts", min(artistic["High"], performance["Medium"]), "High Artistic interest AND Medium Arts and Sports performance")
        _append_rule(activated_rules, "T21", "Arts & Sports Science", "Performing and Creative Arts", min(artistic["Medium"], performance["High"]), "Medium Artistic interest AND High Arts and Sports performance")

        _append_rule(activated_rules, "T22", "Arts & Sports Science", "Sports Science", min(realistic["High"], performance["High"]), "High Realistic interest AND High Arts and Sports performance")
        _append_rule(activated_rules, "T23", "Arts & Sports Science", "Sports Science", min(social["High"], performance["High"]), "High Social interest AND High Arts and Sports performance")
        _append_rule(activated_rules, "T24", "Arts & Sports Science", "Sports Science", min(realistic["Medium"], performance["High"]), "Medium Realistic interest AND High Arts and Sports performance")

    else:
        raise ValueError(f"Unknown pathway supplied to track rules: {recommended_pathway}")

    return activated_rules